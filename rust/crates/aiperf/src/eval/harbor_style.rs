// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Harbor-style CLI admission and pure, deterministic eval document synthesis.
//! Acquisition, endpoint probes, images and execution belong to the pipeline;
//! this front end admits all flags and credentials before handing it any work.

#[cfg(unix)]
pub(super) mod terminal_request;
#[cfg(unix)]
pub(super) mod terminal_reuse;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use aiperf_eval::capture::provider_version;
use aiperf_eval::capture::run_config::{DatasetVisibility, EvalRunConfig, RAW_CAPTURE_DEFAULT};
use aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock;
use aiperf_eval::source::import::acquire_dataset_lock;

use aiperf_eval::model::wire::import::{HarborDatasetLockV1, HarborDatasetSourceLimits};
use anyhow::Context as _;
use clap::Args;
use serde_json::json;

use super::{dataset_command, read_bounded_eval_file};

pub(super) const E_NONE: &str = "eval run needs an aiperf.eval/1 document or -d/--dataset NAME[@VERSION] (see aiperf eval run --help)";
pub(super) const E_MODE: &str = "CONFIG cannot be combined with shortcut flags (-d/-m/--url/…); edit the document, or drop CONFIG (use --print-config to see the document the flags produce)";
const E_URL: &str = "-m needs --url: the aiperf-shell-v1 agent calls the OpenAI-compatible chat endpoint you name (streamed /v1/chat/completions with tool calling); provider prefixes such as hosted_vllm/ are sent verbatim";
const E_ORACLE_M: &str =
    "-a oracle runs each task's reference solution and calls no model; drop -m/--url";
const E_ARGV_KEY: &str = "--api-key is not accepted: export the key and pass --api-key-env VAR (credential values are not accepted as CLI options)";
const E_KEYNAME: &str = "credential option expects an environment variable name, not NAME=VALUE";
const E_TASK_SHAPE: &str =
    "-t/--task expects ORG/NAME[@REF] (alphanumeric segments with '.', '_' or '-'; no '..')";

/// Declare the Harbor `--ak`/`--agent-kwarg` keys admitted for the native
/// aiperf-shell presets once, and expand the accepted set, the refusal
/// messages and the `--help` listing from that one list. Each key maps onto
/// the same typed field as its dedicated flag; every other key — including
/// Harbor's provider/agent kwargs such as `reasoning_effort`, which has no
/// aiperf.eval field — is refused with this list, and no value ever passes
/// through to a container environment or argv.
macro_rules! agent_kwarg_keys {
    ($first:literal $(, $rest:literal)* $(,)?) => {
        const AGENT_KWARG_KEYS: &[&str] = &[$first $(, $rest)*];

        /// The `--agent-kwarg` help text. Its supported-key list is the same
        /// literal list as `AGENT_KWARG_KEYS`, so a key cannot reach the
        /// admission check and the refusal messages without also reaching
        /// `--help`: the hand-duplicated list that under-reported the
        /// accepted set cannot come back.
        const AGENT_KWARG_HELP: &str = concat!(
            "Native aiperf-shell agent option KEY=VALUE (Harbor --ak); repeatable, last definition wins. Supported keys: ",
            $first $(, ", ", $rest)*,
        );
    };
}

agent_kwarg_keys!(
    "temperature",
    "max_output_tokens",
    "model_calls",
    "command_timeout_seconds",
    "context_tokens",
    "enable_summarize",
    "proactive_summarization_threshold",
    "max_parallel_tool_calls",
);

/// The installed third-party CLI providers `--agent` selects.
const PROVIDERS: [&str; 3] = ["claude-code", "codex", "pi"];

/// A shortcut admission error, distinct from an execution failure.
///
/// The type is mixed: [`Refusal::usage`] refuses a command line that is itself
/// invalid (code 2), while the credential and boundary refusals built here
/// with `code: 1` report a runtime failure. Only the code-2 form is a usage
/// error, so it carries the shared [`aiperf_core::terminal::output::UsageError`] marker as
/// its `#[source]`: the canonical `aiperf_core::terminal::output::is_usage_error` predicate and
/// therefore `dispatch::error_exit_code` classify it by type, exactly as they
/// classify a bare `usage_error`, without either of them having to know about
/// this type. The code-1 forms carry no marker and stay runtime failures.
///
/// The optional `#[source]` doubles the message under a chain-walking renderer
/// (`{error:#}` prints `<message>: <message>`; `{:?}` appends `Caused by:
/// <message>`). That is inherent to the marker design and is not user-visible
/// on stderr: `eval::run` catches the outermost `Refusal` and prints plain
/// `{error}` (`eval/run.rs`), so the doubling is confined to the
/// file-only run log (`log_failure`'s `{error:#}`, `eval/run.rs`) and would
/// surface only if a refusal escaped that catch into `main.rs`'s `{error:#}`
/// (`main.rs`).
#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub(super) struct Refusal {
    pub(super) code: i32,
    message: String,
    /// Present exactly for a code-2 (usage) refusal; see the type comment.
    #[source]
    usage: Option<aiperf_core::terminal::output::UsageError>,
}

impl Refusal {
    pub(super) fn usage(message: impl Into<String>) -> anyhow::Error {
        let message = message.into();
        Self {
            code: 2,
            usage: Some(aiperf_core::terminal::output::usage_error_marker(
                message.clone(),
            )),
            message,
        }
        .into()
    }

    /// A code-1 (runtime-failure) refusal: the command line is valid but the
    /// run cannot proceed. Carries no usage marker, so `error_exit_code`
    /// classifies it as a runtime failure.
    ///
    /// [`Refusal::usage`] and this constructor are the only construction seams
    /// in use, so the documented `code == 2` ⟺ `usage.is_some()` invariant is
    /// kept by convention rather than made unrepresentable: the fields stay
    /// module-visible, so a bare struct literal is still constructible inside
    /// this module.
    pub(super) fn failure(message: impl Into<String>) -> anyhow::Error {
        Self {
            code: 1,
            message: message.into(),
            usage: None,
        }
        .into()
    }
}

fn usage(message: impl Into<String>) -> anyhow::Error {
    Refusal::usage(message)
}

/// All shortcut-only arguments have no clap defaults, so document mode can
/// distinguish an explicitly supplied option from a convenience default.
#[derive(Default, Clone, Args)]
#[group(id = "shortcut", multiple = true)]
pub(super) struct ShortcutFlags {
    /// Agent task environment override as KEY=VALUE; repeatable, last definition wins.
    #[arg(
        long = "agent-env",
        visible_alias = "ae",
        help_heading = "Task environment"
    )]
    agent_env: Vec<String>,
    /// Verifier task environment override as KEY=VALUE; repeatable.
    #[arg(
        long = "verifier-env",
        visible_alias = "ve",
        help_heading = "Task environment"
    )]
    verifier_env: Vec<String>,
    /// Private dotenv values for explicitly authored task-variable references.
    #[arg(long, help_heading = "Task environment")]
    env_file: Option<PathBuf>,
    /// Dataset NAME[@VERSION]; use --dataset-lock for an existing immutable lock.
    #[arg(
        short = 'd',
        long,
        conflicts_with = "dataset_lock",
        help_heading = "Task selection"
    )]
    dataset: Option<String>,
    /// Local task directory, or a directory of task directories (Harbor -p);
    /// invalid subdirectories are skipped with a named warning.
    #[arg(
        short = 'p',
        long,
        value_name = "PATH",
        conflicts_with_all = ["dataset", "dataset_lock", "registry_path", "task"],
        help_heading = "Task selection"
    )]
    path: Option<PathBuf>,
    /// One Harbor Hub task ORG/NAME[@REF] (Harbor -t); sugar for
    /// `-d ORG/NAME[@REF] -i ORG/NAME`.
    #[arg(
        short = 't',
        long,
        value_name = "ORG/NAME[@REF]",
        conflicts_with_all = [
            "dataset",
            "dataset_lock",
            "registry_path",
            "path",
            "include_task_name",
            "exclude_task_name"
        ],
        help_heading = "Task selection"
    )]
    task: Option<String>,
    /// Existing executable harbor-dataset-lock-v1 or harbor-dataset-lock-v2 lock.
    #[arg(
        long,
        conflicts_with = "registry_path",
        help_heading = "Task selection"
    )]
    dataset_lock: Option<PathBuf>,
    /// Local Harbor registry Git checkout (requires -d).
    #[arg(
        long,
        requires = "dataset",
        help_heading = "Preparation and acquisition"
    )]
    registry_path: Option<PathBuf>,
    /// Registry commit/ref, resolved to a full commit; default HEAD.
    #[arg(
        long,
        requires = "registry_path",
        help_heading = "Preparation and acquisition"
    )]
    registry_revision: Option<String>,
    /// Registry provenance HTTPS URL; default remote.origin.url.
    #[arg(long, help_heading = "Preparation and acquisition")]
    registry_url: Option<String>,
    /// Exact locked URL=local-Git-repository mapping; repeat as needed.
    #[arg(
        long,
        value_name = "URL=PATH",
        help_heading = "Preparation and acquisition"
    )]
    repository: Vec<String>,
    /// Include task-name fnmatch globs, in registry order.
    #[arg(short = 'i', long, help_heading = "Task selection")]
    include_task_name: Vec<String>,
    /// Exclude globs after includes.
    #[arg(short = 'x', long, help_heading = "Task selection")]
    exclude_task_name: Vec<String>,
    /// First N filtered tasks, not concurrent trials.
    #[arg(
        short = 'l',
        long,
        conflicts_with = "sample",
        help_heading = "Task selection"
    )]
    n_tasks: Option<usize>,
    /// Lock-seeded deterministic sample after filters.
    #[arg(long, help_heading = "Task selection")]
    sample: Option<usize>,
    /// aiperf-shell-v1, aiperf-shell-editor-v1, oracle, external, claude-code, codex or pi; -m alone selects aiperf-shell-v1, neither selects oracle.
    #[arg(short = 'a', long, help_heading = "Agent and endpoint")]
    agent: Option<String>,
    /// Keyless runtime binding for the explicitly selected package external Driver.
    #[arg(long, help_heading = "Agent and endpoint")]
    model_binding: Option<PathBuf>,
    /// Installed CLI version or channel (Harbor's version); providers only.
    #[arg(long, help_heading = "Agent and endpoint")]
    agent_version: Option<String>,
    // The help text — including the supported-key list — is `AGENT_KWARG_HELP`,
    // expanded by `agent_kwarg_keys!` from the same list the admission check
    // and the refusal messages use, so `--help` cannot under-report the
    // accepted set. A `///` doc comment here would be dead text: `clap_derive`
    // pushes both `.help(short)` and `.long_help(long)` from it
    // (`clap_derive-4.6.7/src/item.rs`, `push_doc_comment`),
    // and the explicit `help` attribute below overrides only the short half —
    // `parse_markdown` returns `long = None` only when the comment
    // has no blank line, so with a blank line the `long_help` half survives and
    // still reaches `--help`.
    #[arg(
        long = "agent-kwarg",
        visible_alias = "ak",
        value_name = "KEY=VALUE",
        help = AGENT_KWARG_HELP,
        help_heading = "Agent and endpoint"
    )]
    agent_kwarg: Vec<String>,
    /// One model. Native agents and claude-code send it verbatim; codex
    /// keeps only the last `/` segment and pi strips a recognized LiteLLM
    /// provider prefix (per Harbor's parsers).
    #[arg(short = 'm', long, help_heading = "Agent and endpoint")]
    model: Option<String>,
    /// Provider endpoint base URL (streaming and tool calling).
    #[arg(long, help_heading = "Agent and endpoint")]
    url: Option<String>,
    /// Provider dialect: chat (default), responses, or messages.
    #[arg(long, value_parser = ["chat", "responses", "messages"], help_heading = "Agent and endpoint")]
    endpoint_type: Option<String>,
    /// Override the provider request path, preserving the URL prefix.
    #[arg(long, help_heading = "Agent and endpoint")]
    endpoint_path: Option<String>,
    /// Environment-backed provider header HEADER=ENV; repeat as needed.
    #[arg(long, help_heading = "Agent and endpoint")]
    header_env: Vec<String>,
    /// Host-held credential variable NAME only; no implicit key discovery.
    #[arg(long, help_heading = "Agent and endpoint")]
    api_key_env: Option<String>,
    /// Explicit Messages bearer credential mode.
    #[arg(long, value_parser = ["bearer"], help_heading = "Agent and endpoint")]
    auth_type: Option<String>,
    /// Host-held bearer token variable NAME only (requires --auth-type bearer).
    #[arg(long, help_heading = "Agent and endpoint")]
    bearer_token_env: Option<String>,
    /// Run-local shareable profile label; default default, never a host/model.
    #[arg(long, help_heading = "Agent and endpoint")]
    endpoint_profile: Option<String>,
    /// Sampling override; an omitted field follows the server's default.
    #[arg(long, allow_hyphen_values = true, help_heading = "Agent and endpoint")]
    temperature: Option<f64>,
    /// Output-token override; omitted follows the server's default.
    #[arg(long, help_heading = "Agent and endpoint")]
    max_output_tokens: Option<u32>,
    /// Explicit native model-call ceiling; default Harbor's 1,000,000.
    #[arg(long, help_heading = "Evaluation policy")]
    model_calls: Option<u32>,
    /// Absolute agent wall override; otherwise task-authored.
    #[arg(long, help_heading = "Evaluation policy")]
    agent_wall_time_seconds: Option<f64>,
    /// Command observation window override; default 60 seconds. Bounds a
    /// `bash` call's model-authored duration and is the window for `bash_poll`
    /// and the editor.
    #[arg(long, help_heading = "Evaluation policy")]
    command_timeout_seconds: Option<f64>,
    /// Context-window size in tokens for the agent's summarization triggers
    /// (Harbor derives it from litellm model info; the native runner takes
    /// it explicitly).
    #[arg(long, help_heading = "Evaluation policy")]
    context_tokens: Option<u32>,
    /// Harbor terminus_2 enable_summarize; the aiperf-shell presets default
    /// on (context-overflow summarization recovery).
    #[arg(long, help_heading = "Evaluation policy", action = clap::ArgAction::Set)]
    enable_summarize: Option<bool>,
    /// Harbor terminus_2 proactive_summarization_threshold; 0 disables the
    /// proactive trigger, preset default 8000.
    #[arg(long, help_heading = "Evaluation policy")]
    proactive_summarization_threshold: Option<u32>,
    /// How many `Shared` tool calls one turn may run concurrently; the default
    /// of one is the reference harness's strictly-sequential semantics, and a
    /// higher value is a distinct comparability input.
    #[arg(long, help_heading = "Evaluation policy")]
    max_parallel_tool_calls: Option<u32>,
    /// Scale phase budgets unless a phase-specific multiplier overrides it.
    #[arg(allow_hyphen_values = true, long, help_heading = "Evaluation policy")]
    timeout_multiplier: Option<f64>,
    /// Scale agent execution after resolving the task budget or wall override.
    #[arg(allow_hyphen_values = true, long, help_heading = "Evaluation policy")]
    agent_timeout_multiplier: Option<f64>,
    /// Scale the task's verifier budget.
    #[arg(allow_hyphen_values = true, long, help_heading = "Evaluation policy")]
    verifier_timeout_multiplier: Option<f64>,
    /// Scale installed-agent setup independently of agent execution.
    #[arg(
        allow_hyphen_values = true,
        long,
        alias = "setup-timeout-multiplier",
        help_heading = "Evaluation policy"
    )]
    agent_setup_timeout_multiplier: Option<f64>,
    /// Scale the task's environment build budget.
    #[arg(
        allow_hyphen_values = true,
        long,
        alias = "build-timeout-multiplier",
        help_heading = "Evaluation policy"
    )]
    environment_build_timeout_multiplier: Option<f64>,
    /// Repetitions per task; default 1 (not infrastructure retries).
    #[arg(
        short = 'k',
        long,
        alias = "repetitions",
        help_heading = "Evaluation policy"
    )]
    n_repetitions: Option<u32>,
    /// Trials pool N|auto; default 4, not host-derived auto.
    #[arg(short = 'n', long, help_heading = "Evaluation policy")]
    n_concurrent: Option<String>,
    /// Verifier pool N|auto; default auto.
    #[arg(long, help_heading = "Evaluation policy")]
    verifier_concurrency: Option<String>,
    /// Docker operation pool; default 8.
    #[arg(long, help_heading = "Evaluation policy")]
    docker_ops: Option<u32>,
    /// Extra infrastructure retries R; default 0 (one execution), as Harbor.
    #[arg(short = 'r', long, help_heading = "Evaluation policy")]
    max_retries: Option<u32>,
    /// Deterministic eval run seed; default 0.
    #[arg(long, help_heading = "Evaluation policy")]
    seed: Option<u64>,
    /// Verification: defaults to the task's authored Harbor shared/separate mode.
    #[arg(long, value_parser = ["authored", "in_place", "fresh"], help_heading = "Evaluation policy")]
    verify: Option<String>,
    /// Verifier network: authored (default), none, offline_prewarmed.
    #[arg(long, value_parser = ["authored", "none", "offline_prewarmed"], help_heading = "Evaluation policy")]
    verifier_egress: Option<String>,
    /// Run the optional reference-solution eligibility sweep.
    #[arg(long, help_heading = "Preparation and acquisition")]
    eligibility: bool,
    /// Enable client raw capture; absent follows the product default.
    #[arg(
        long,
        conflicts_with = "no_capture_raw",
        help_heading = "Evaluation policy"
    )]
    capture_raw: bool,
    /// Explicitly disable client raw capture.
    #[arg(long, help_heading = "Evaluation policy")]
    no_capture_raw: bool,
    /// Prepare every selected image up front with ledger-pinned receipts,
    /// instead of building/pulling each task's image when its trial starts
    /// (Harbor-style). `--prepare-only` and `-a external` always prepare eagerly.
    #[arg(long, help_heading = "Preparation and acquisition")]
    eager_images: bool,
    /// Parallel image preparation workers; default 4.
    #[arg(long, help_heading = "Preparation and acquisition")]
    image_concurrency: Option<u32>,
    /// Daemon-side free-byte watermark; default 20 GiB.
    #[arg(long, help_heading = "Preparation and acquisition")]
    min_free_bytes: Option<u64>,
    /// Parent of jobs; default jobs (conflicts with -o).
    #[arg(long, conflicts_with = "output", help_heading = "Output and lifecycle")]
    jobs_dir: Option<PathBuf>,
    /// Safe single-segment job name; an identical named job resumes.
    #[arg(long, conflicts_with = "output", help_heading = "Output and lifecycle")]
    job_name: Option<String>,
    /// Eval cache root; otherwise AIPERF_CACHE_DIR/eval or XDG/HOME.
    #[arg(long, help_heading = "Preparation and acquisition")]
    cache_dir: Option<PathBuf>,
    /// Forbid network fetches (never silently falls back online).
    #[arg(long, help_heading = "Preparation and acquisition")]
    offline: bool,
    /// Explicitly permit labelled full-tree acquisition if sparse fetch is unsupported.
    #[arg(long = "allow-full-tree", help_heading = "Preparation and acquisition")]
    allow_full_tree_fetch: bool,
    /// Prepare sources/images only; do not probe the model or run scored trials.
    #[arg(long, help_heading = "Preparation and acquisition")]
    prepare_only: bool,
    /// Print deterministic strict YAML; no Docker or execution.
    #[arg(long, help_heading = "Preparation and acquisition")]
    print_config: bool,
    /// Export the public Harbor projection at completion.
    #[arg(long, value_parser = ["harbor"], help_heading = "Output and lifecycle")]
    export: Option<String>,
    /// Upload the Harbor projection to the Harbor Hub at completion (implies
    /// the projection export; reserves, streams, and publishes per profile).
    #[arg(long, help_heading = "Output and lifecycle")]
    upload: bool,
    /// Own the uploaded job with this organization (name or display name).
    #[arg(long, requires = "upload", help_heading = "Output and lifecycle")]
    upload_org: Option<String>,
    /// Make the uploaded job public.
    #[arg(
        long,
        requires = "upload",
        conflicts_with = "upload_private",
        help_heading = "Output and lifecycle"
    )]
    upload_public: bool,
    /// Make the uploaded job private (the default for new rows).
    #[arg(long, requires = "upload", help_heading = "Output and lifecycle")]
    upload_private: bool,
    /// Harbor environment type; only docker is implemented.
    #[arg(short = 'e', long = "env", help_heading = "Evaluation policy")]
    environment: Option<String>,
}

impl std::fmt::Debug for ShortcutFlags {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // These argv-derived assignments can contain literal credentials before
        // the private execution/configuration views have been constructed.
        formatter
            .debug_struct("ShortcutFlags")
            .field("agent_env_count", &self.agent_env.len())
            .field("verifier_env_count", &self.verifier_env.len())
            .field("agent_kwarg_count", &self.agent_kwarg.len())
            .finish_non_exhaustive()
    }
}

/// Refuse secret/injection spellings before clap can echo their values.
/// Includes equals forms; neither the argv nor the provided value is formatted.
pub(super) fn refuse_unsupported(args: &[String]) -> anyhow::Result<()> {
    for argument in args {
        let option = argument.split('=').next().unwrap_or("");
        if option == "--api-key" {
            return Err(usage(E_ARGV_KEY));
        }
    }
    Ok(())
}

/// Resolver output. No prepared/runtime state enters the document.
///
/// The lock identity and private resolution authority are immutable; `sources`
/// is consumed exactly once, by the binding stage that takes it.
pub(super) struct ResolvedDataset {
    pub(super) lock: ExecutableDatasetLock,
    /// Exact effective executable lock bytes retained through publication.
    pub(super) lock_json: Vec<u8>,
    /// Authored input before reselection; never inferred from persisted effective bytes.
    pub(super) original_lock_json: Option<Vec<u8>>,
    pub(super) limits: HarborDatasetSourceLimits,
    /// Invocation-private transport authority; never synthesized into an eval document.
    #[cfg(unix)]
    pub(super) credentials: aiperf_eval::source::import::HarborGitCredentials,
    /// Disclosure authority is not inferred from a lock's names or URLs.
    pub(super) visibility: DatasetVisibility,
    /// The owning catalog entry's reviewed known-issues annotations, kept for
    /// the eligibility stage; annotations are never selection filters. Custom
    /// locks/registries have no reviewed annotation source.
    // Read by the Unix-only shortcut pipeline.
    #[cfg_attr(not(unix), allow(dead_code))]
    pub(super) known_issues: Option<&'static str>,
    /// What resolution did about the selected sources; see
    /// [`aiperf_eval::source::ResolvedSources`].
    pub(super) sources: aiperf_eval::source::ResolvedSources,
}

impl ResolvedDataset {
    /// Refuses stale typed/byte pairs before source acquisition or publication.
    ///
    /// An acquired state must describe the same lock this dataset retains, so a
    /// resolution that acquired one lock and advertised another is refused here
    /// rather than bound from mismatched members. This re-establishes the
    /// identity check the fresh path's complete-lock reacquisition performed:
    /// every retained import's source and normalized package digests must equal
    /// the lock's own receipt for that member.
    pub(super) fn validate_lock_bytes(&self) -> anyhow::Result<()> {
        let decoded = ExecutableDatasetLock::from_json_bytes(&self.lock_json)?;
        anyhow::ensure!(
            decoded == self.lock,
            "retained effective dataset lock differs from resolved metadata"
        );
        if let Some(original) = self.original_lock_json.as_deref() {
            ExecutableDatasetLock::from_json_bytes(original)?;
        }
        match &self.sources {
            aiperf_eval::source::ResolvedSources::LockOnly => {}
            aiperf_eval::source::ResolvedSources::V1 { imported } => {
                let ExecutableDatasetLock::V1(lock) = &self.lock else {
                    anyhow::bail!(
                        "an acquired V1 source state cannot describe a non-V1 dataset lock"
                    );
                };
                anyhow::ensure!(
                    imported.len() == lock.members().len(),
                    "acquired V1 source state does not cover every locked member"
                );
                for (import, member) in imported.iter().zip(lock.members()) {
                    anyhow::ensure!(
                        import.report.source_digest == member.source_digest
                            && import.report.normalized_digest == member.normalized_package_digest,
                        "retained V1 import for member {} differs from the locked source or package digest",
                        member.ordinal
                    );
                }
            }
            aiperf_eval::source::ResolvedSources::V2 { imported, .. } => {
                let ExecutableDatasetLock::V2(lock) = &self.lock else {
                    anyhow::bail!(
                        "an acquired V2 source state cannot describe a non-V2 dataset lock"
                    );
                };
                anyhow::ensure!(
                    imported.len() == lock.acquired().len(),
                    "acquired V2 source state does not cover every acquired member"
                );
                for (import, receipt) in imported.iter().zip(lock.acquired()) {
                    anyhow::ensure!(
                        import.report.source_digest == receipt.source_digest
                            && import.report.normalized_digest == receipt.normalized_package_digest,
                        "retained V2 import for member {} differs from the acquired source or package digest",
                        receipt.ordinal
                    );
                }
            }
        }
        Ok(())
    }

    /// Take the acquired sources, leaving a lock-only resolution behind.
    ///
    /// Binding moves the payload rather than cloning it, so the retained imports
    /// do not stay resident beside the bound copies for the rest of the run.
    // Only the Unix-only shortcut pipeline consumes the acquired state; every
    // other platform binds nothing and would otherwise read this as dead code.
    #[cfg_attr(not(unix), allow(dead_code))]
    pub(super) fn take_sources(&mut self) -> aiperf_eval::source::ResolvedSources {
        std::mem::replace(
            &mut self.sources,
            aiperf_eval::source::ResolvedSources::LockOnly,
        )
    }
}

/// Resolver seam used by deterministic fake-stage tests and the catalog adapter.
/// `presentation` is the command's live presenter when one exists (never under
/// `--print-config`); acquisition phases and per-package progress report to it.
pub(super) trait Resolver {
    fn resolve(
        &self,
        flags: &ShortcutFlags,
        presentation: Option<&dyn super::presenter::EvalPresenter>,
    ) -> anyhow::Result<ResolvedDataset>;
}

pub(super) struct LocalResolver;

impl Resolver for LocalResolver {
    fn resolve(
        &self,
        flags: &ShortcutFlags,
        presentation: Option<&dyn super::presenter::EvalPresenter>,
    ) -> anyhow::Result<ResolvedDataset> {
        let limits = HarborDatasetSourceLimits {
            bytes: u64::MAX,
            entries: usize::MAX,
        };
        if let Some(path) = &flags.dataset_lock {
            // The same live acquisition presentation as the Hub arm below:
            // the lock read and the stage's V1 metadata/repositories
            // reacquisition run under the Sources step.
            if let Some(presenter) = presentation {
                presenter.phase(super::progress::ProgressPhase::Sources);
            }
            let bytes = aiperf_eval::source::read_bounded_lock(path, u64::MAX)?;
            let original = ExecutableDatasetLock::from_json_bytes(&bytes)?;
            let original_digest = original.digest_sha256().to_owned();
            let lock = match original {
                ExecutableDatasetLock::V1(lock) => ExecutableDatasetLock::V1(lock),
                ExecutableDatasetLock::V2(lock) => {
                    ExecutableDatasetLock::V2(reselect_v2(flags, lock)?)
                }
            };
            let lock_json = if lock.digest_sha256() == original_digest {
                bytes.clone()
            } else {
                lock.to_json_bytes()?
            };
            return Ok(ResolvedDataset {
                lock,
                lock_json,
                original_lock_json: Some(bytes),
                limits,
                #[cfg(unix)]
                credentials: Default::default(),
                visibility: DatasetVisibility::Private,
                known_issues: None,
                sources: aiperf_eval::source::ResolvedSources::LockOnly,
            });
        }
        if let Some(path) = &flags.registry_path {
            let reference = flags
                .dataset
                .as_deref()
                .context("registry lookup needs -d")?;
            let aiperf_eval::source::import::HarborRegistryResolution {
                metadata,
                credentials,
            } = dataset_command::resolve_shortcut_registry(
                reference,
                path,
                flags.registry_revision.as_deref(),
                flags.registry_url.as_deref(),
            )?;
            let names = metadata
                .members()
                .iter()
                .map(|member| member.name().to_owned())
                .collect::<Vec<_>>();
            filter_names(flags, metadata.name(), metadata.version(), &names)?;
            aiperf_eval::source::validate_limits(limits.bytes, limits.entries)?;
            let options = flags.pipeline_options()?;
            if let Some(presenter) = presentation {
                presenter.phase(super::progress::ProgressPhase::Sources);
            }
            let repositories = aiperf_eval::source::acquire_repositories_with_options(
                &metadata,
                &flags.repository,
                true,
                &aiperf_eval::source::cache::CacheOptions {
                    root: options.cache_dir,
                    offline: options.offline,
                    allow_full_tree: options.allow_full_tree_fetch,
                },
                Some(&credentials),
            )?;
            // The complete release is acquired and imported once here. Binding
            // applies the configured selection to these retained imports rather
            // than fetching and re-importing every member a second time.
            let (lock, imported) = acquire_dataset_lock(
                metadata,
                &repositories.mappings,
                &aiperf_eval::source::import::NativeSourceAcquirer,
                limits,
            )?;
            let lock = ExecutableDatasetLock::V1(lock);
            return Ok(ResolvedDataset {
                lock_json: lock.to_json_bytes()?,
                original_lock_json: None,
                lock,
                limits,
                #[cfg(unix)]
                credentials,
                visibility: DatasetVisibility::Private,
                known_issues: None,
                sources: aiperf_eval::source::ResolvedSources::V1 { imported },
            });
        }
        #[cfg(unix)]
        let reference = flags
            .dataset
            .as_deref()
            .context("dataset selector missing")?;
        #[cfg(unix)]
        {
            let options = flags.pipeline_options()?;
            let cache = aiperf_eval::source::cache::CacheOptions {
                root: options.cache_dir,
                offline: options.offline,
                allow_full_tree: true,
            };
            let resolved = match super::hub::resolve(reference, &cache) {
                Ok(resolved) => resolved,
                Err(error) => {
                    return Err(match &flags.task {
                        Some(task) => error.context(format!(
                            "-t {task} is sugar for -d {reference} -i {task}; when the task's org \
                             is not a dataset name, select it with -d DATASET -i NAME"
                        )),
                        None => error,
                    });
                }
            };
            for warning in &resolved.warnings {
                let _ = aiperf_core::terminal::output::emit_err(&format!("warning: {warning}\n"));
            }
            let ordinals = resolved
                .release
                .members()
                .iter()
                .map(|member| member.ordinal)
                .collect::<Vec<_>>();
            let selection = selection_v2(flags, &resolved.release, &ordinals)?;
            let mappings = aiperf_eval::source::repository_mappings(
                &flags.repository,
                resolved
                    .release
                    .members()
                    .iter()
                    .filter_map(|member| match &member.source {
                        aiperf_eval::model::wire::dataset::DatasetTaskSource::Git {
                            url, ..
                        } => Some(url.as_str()),
                        _ => None,
                    }),
            )?;
            let hub = super::hub::client_for(&resolved.release, cache.offline)?;
            if let Some(presenter) = presentation {
                presenter.phase(super::progress::ProgressPhase::Sources);
            }
            let sources = presentation.and_then(|presenter| presenter.sources());
            let prepared = aiperf_eval::source::selected::acquire(
                &hub,
                resolved.release,
                selection,
                &cache,
                limits,
                &mappings,
                sources.as_deref(),
            )?;
            aiperf_eval::source::selected::publish_lock(&prepared.lock, &cache)?;
            // The acquired selection is retained for binding: the imports and
            // dataset files are exactly what a second acquisition would
            // rebuild, and `sources` is the export-only raw artifact view,
            // which binding never reads.
            let aiperf_eval::source::selected::PreparedDataset {
                lock,
                tasks: imported,
                files,
                ..
            } = prepared;
            let lock = ExecutableDatasetLock::V2(lock);
            Ok(ResolvedDataset {
                lock_json: lock.to_json_bytes()?,
                original_lock_json: None,
                lock,
                limits,
                #[cfg(unix)]
                credentials: Default::default(),
                visibility: DatasetVisibility::Private,
                known_issues: None,
                sources: aiperf_eval::source::ResolvedSources::V2 { imported, files },
            })
        }
        #[cfg(not(unix))]
        anyhow::bail!("Harbor Hub source acquisition requires Unix no-follow custody")
    }
}

pub(super) fn root_filter_fallback_warning(
    release: &aiperf_eval::model::wire::dataset::DatasetRelease,
) -> Option<String> {
    let names = release
        .members()
        .iter()
        .filter(|member| member.uses_resolved_root_filter_name())
        .map(|member| format!("{}={}", member.ordinal, member.filter_name()))
        .collect::<Vec<_>>();
    (!names.is_empty()).then(|| {
        format!(
            "repository-root filter names use resolved-source identity because this snapshot lacks \
             authored naming context; these may differ from Harbor's original download-directory \
             names. Exact fallback filter names (ordinal=name): {}",
            names.join(", ")
        )
    })
}

pub(super) fn warn_root_filter_fallback(
    release: &aiperf_eval::model::wire::dataset::DatasetRelease,
) {
    if let Some(warning) = root_filter_fallback_warning(release) {
        let _ = aiperf_core::terminal::output::emit_err(&format!("warning: {warning}\n"));
    }
}

fn selection_v2(
    flags: &ShortcutFlags,
    release: &aiperf_eval::model::wire::dataset::DatasetRelease,
    available: &[u32],
) -> anyhow::Result<aiperf_eval::model::wire::dataset::DatasetSelection> {
    warn_root_filter_fallback(release);
    let names = available
        .iter()
        .map(|ordinal| {
            release.members()[*ordinal as usize]
                .filter_name()
                .into_owned()
        })
        .collect::<Vec<_>>();
    let names = filter_names(flags, release.name(), release.version(), &names)?;
    let names = names
        .iter()
        .map(String::as_str)
        .collect::<std::collections::HashSet<_>>();
    let mut ordinals = available
        .iter()
        .copied()
        .filter(|ordinal| {
            names.contains(release.members()[*ordinal as usize].filter_name().as_ref())
        })
        .collect::<Vec<_>>();
    if let Some(count) = flags.n_tasks {
        ordinals.truncate(count);
    }
    Ok(release.select_ordinals(&ordinals, flags.sample)?)
}

fn reselect_v2(
    flags: &ShortcutFlags,
    lock: aiperf_eval::model::wire::dataset::DatasetLockV2,
) -> anyhow::Result<aiperf_eval::model::wire::dataset::DatasetLockV2> {
    let selection = selection_v2(flags, lock.release(), lock.selection().ordinals())?;
    let acquired = selection
        .ordinals()
        .iter()
        .map(|ordinal| {
            lock.member(*ordinal)
                .cloned()
                .context("selected member has no acquired receipt")
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok(aiperf_eval::model::wire::dataset::DatasetLockV2::new(
        lock.release().clone(),
        selection,
        acquired,
    )?)
}

/// Validated pipeline-only controls; none may be silently ignored by a runner.
// Read by the Unix-only shortcut pipeline.
#[cfg_attr(not(unix), allow(dead_code))]
pub(super) struct PipelineOptions {
    pub(super) cache_dir: PathBuf,
    pub(super) offline: bool,
    pub(super) allow_full_tree_fetch: bool,
    pub(super) prepare_only: bool,
    pub(super) eligibility: bool,
    /// Up-front bulk image preparation with ledger-pinned receipts; otherwise
    /// each trial builds/pulls its task's image when the trial starts.
    pub(super) eager_images: bool,
    pub(super) image_concurrency: u32,
    pub(super) min_free_bytes: u64,
    pub(super) export_harbor: bool,
    /// The `eval run --upload` end-of-run composition (the oracle's
    /// documented batch fallback); implies `export_harbor`.
    pub(super) upload: Option<UploadRequest>,
}

/// The `eval run --upload` request: the sweep's visibility tri-state and
/// owner selection, shared by the pre-run preflight and the end-of-run
/// per-profile uploads.
#[derive(Debug, Clone)]
pub(super) struct UploadRequest {
    /// Requested owner org (name or display name).
    pub(super) org: Option<String>,
    /// Requested visibility; `None` keeps the server value on re-upload.
    pub(super) visibility: Option<aiperf_eval::runs::export::upload::Visibility>,
}

/// Builds the upload request from the admitted flags (`None` when
/// `--upload` is absent). Shared by the shortcut's pipeline options and the
/// document path's preflight, so both compose identically.
pub(super) fn upload_request(flags: &ShortcutFlags) -> Option<UploadRequest> {
    flags.upload.then(|| UploadRequest {
        org: flags.upload_org.clone(),
        visibility: if flags.upload_public {
            Some(aiperf_eval::runs::export::upload::Visibility::Public)
        } else if flags.upload_private {
            Some(aiperf_eval::runs::export::upload::Visibility::Private)
        } else {
            None
        },
    })
}

/// Native suite or model-free reference-eligibility inputs.
// Read by the Unix-only shortcut pipeline.
#[cfg_attr(not(unix), allow(dead_code))]
pub(super) enum ResolvedShortcut {
    Native {
        config: Box<EvalRunConfig>,
        yaml: String,
    },
    Oracle {
        tasks: Vec<String>,
        selected_ordinals: Option<Vec<u32>>,
        repositories: BTreeMap<String, PathBuf>,
        sandbox: Box<aiperf_eval::capture::run_config::SandboxConfig>,
        wall_time_seconds: Option<f64>,
        timeout_multipliers: Option<aiperf_eval::capture::run_config::TimeoutMultipliers>,
        environment: Box<super::task_environment::OracleEnvironment>,
    },
}

/// Immutable execution inputs after pure CLI admission.
// Read by the Unix-only shortcut pipeline.
#[cfg_attr(not(unix), allow(dead_code))]
pub(super) struct PreparedShortcut {
    #[cfg(unix)]
    pub(super) request_source_json: Option<Vec<u8>>,
    pub(super) dataset: ResolvedDataset,
    pub(super) document: ResolvedShortcut,
    pub(super) job: JobDirectory,
    pub(super) options: PipelineOptions,
    pub(super) resume: bool,
    pub(super) endpoint: Option<aiperf_eval::model::wire::package::KeylessExternalDriverEndpoint>,
}

/// Refuse the end-of-run and live-observation outputs that `--prepare-only`
/// and `--print-config` cannot honor.
///
/// `--export` and `--upload` are the report's Harbor projection and its Hub
/// upload; `--web` is the live viewer. `--prepare-only` stops after
/// preparation and `--print-config` stops after synthesis, so neither reaches
/// the report or attaches a viewer. Silently skipping them is exactly what
/// [`PipelineOptions`] forbids ("none may be silently ignored by a runner"),
/// and the `--upload` pre-run auth/ownership preflight must never fail a run
/// that would upload nothing, so the combination is a usage error before any
/// resolution or acquisition effect.
fn refuse_outputs_without_execution(flags: &ShortcutFlags, web: bool) -> anyhow::Result<()> {
    // `--print-config` returns before the pipeline stage and `--prepare-only`
    // is consumed inside it, so `--print-config` is the effective mode when
    // both are supplied: naming that one keeps the message true, because
    // "run without --print-config" is what actually changes the outcome.
    let (mode, reason) = if flags.print_config {
        (
            "--print-config",
            "prints the synthesized document only and runs nothing",
        )
    } else if flags.prepare_only {
        (
            "--prepare-only",
            "prepares sources and images only and runs no scored suite",
        )
    } else {
        return Ok(());
    };
    let mut refused = Vec::new();
    if flags.export.is_some() {
        refused.push("--export");
    }
    if flags.upload {
        refused.push("--upload");
    }
    if web {
        refused.push("--web");
    }
    if refused.is_empty() {
        return Ok(());
    }
    Err(usage(format!(
        "{mode} {reason}; {} cannot be honored: drop {} or run without {mode}",
        refused.join(", "),
        if refused.len() == 1 { "it" } else { "them" },
    )))
}

/// Decide before touching a stage. A fake hook proves refusals precede effects.
///
/// `web` is the `--web` presentation request, carried beside (never inside)
/// [`super::presenter::Presentation`]: the suite stage attaches the web
/// observation surface; the single-trial local route refuses it.
pub(super) fn dispatch(
    flags: &ShortcutFlags,
    presentation: super::presenter::Presentation,
    web: Option<crate::common::web_bind::WebBind>,
    output: Option<&Path>,
    resolver: &impl Resolver,
    stage: impl FnOnce(
        PreparedShortcut,
        Box<dyn super::presenter::EvalPresenter>,
    ) -> anyhow::Result<i32>,
) -> anyhow::Result<i32> {
    // Fold Harbor sugar (-t) and --ak assignments into the typed fields before
    // admission, so validation, resolution, synthesis and the retained original
    // request source all see the effective request.
    let mut admitted = flags.clone();
    admitted.admit_task_sugar()?;
    admitted.admit_agent_kwargs()?;
    let flags = &admitted;
    flags.validate()?;
    // `--export`, `--upload` and `--web` are end-of-run or live-observation
    // outputs; `--prepare-only` and `--print-config` reach neither, so the
    // combination is a usage error rather than a silent skip (and the
    // `--upload` pre-run auth/ownership preflight never fails a run that
    // would upload nothing).
    refuse_outputs_without_execution(flags, web.is_some())?;
    if flags.path.is_some() {
        return dispatch_local(flags, presentation, web, output, stage);
    }
    #[cfg(unix)]
    if flags.job_name.is_some() && !flags.print_config {
        let job = JobDirectory::resolve(flags, output, "unused-named-timestamp")?;
        match std::fs::symlink_metadata(&job.path) {
            Ok(_) => {
                // A named TERMINAL job re-emits the original single-trial
                // result below without executing a run: --web has nothing
                // live to observe, so it is refused with the retained-route
                // explanation BEFORE any re-emission work, exactly as the
                // retained-terminal resume/regrade fast paths do. The
                // classification read grants no authority: a plan that
                // cannot be classified is not terminal here and falls
                // through to `try_reemit`'s own validated read.
                super::run::refuse_web_on_retained_terminal(
                    web.is_some() && super::run::is_retained_terminal_plan(&job.path),
                )?;
                if let Some(exit) = terminal_reuse::try_reemit(&job.path, Some(flags))? {
                    return Ok(exit);
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    let endpoint = flags
        .model_binding
        .as_ref()
        .map(|path| {
            let url = flags
                .url
                .as_ref()
                .context("admitted external endpoint missing")?;
            super::run::read_external_endpoint(path, std::slice::from_ref(url))
        })
        .transpose()?;
    let mut options = flags.pipeline_options()?;
    let mut saved_fetch = None;
    let mut saved_offline_images = None;
    let job = if flags.print_config {
        None
    } else {
        Some(JobDirectory::resolve(
            flags,
            output,
            &chrono::Local::now()
                .format("%Y-%m-%d__%H-%M-%S")
                .to_string(),
        )?)
    };
    // The presenter is created once the job location is resolved and before
    // any dataset resolution or acquisition, so a minutes-long source download
    // is presented live instead of running silently. `--print-config` keeps
    // its no-presenter behavior; it returns before the stage runs.
    let presenter = match &job {
        Some(job) => Some(super::presenter::select(presentation, || {
            super::presenter::DashboardInputs {
                subtitle: super::run::dashboard_subtitle(&job.path, std::iter::empty()),
                screenshot_dir: super::run::screenshot_dir(&job.path),
                eval_run_id: super::run::eval_run_id(&job.path),
            }
        })?),
        None => None,
    };
    if let Some(presenter) = presenter.as_deref() {
        presenter.phase(super::progress::ProgressPhase::Resolve);
    }
    let persisted = if let Some(job) = &job {
        match std::fs::symlink_metadata(&job.path) {
            Ok(metadata) => {
                anyhow::ensure!(
                    metadata.is_dir() && !metadata.file_type().is_symlink(),
                    "job directory must be a real directory"
                );
                anyhow::ensure!(
                    job.is_named,
                    "output already exists; use a new output path or eval resume"
                );
                let config: EvalRunConfig = serde_yaml::from_slice(&read_bounded_eval_file(
                    &job.path.join("eval.yaml"),
                    "stored eval configuration",
                )?)?;
                config.validate()?;
                let aiperf_eval::capture::run_config::DatasetConfig::Harbor { fetch, .. } =
                    &config.dataset
                else {
                    anyhow::bail!("stored job is not a Harbor dataset run");
                };
                saved_fetch = Some(*fetch);
                options.offline |= !*fetch;
                // The recorded offline image posture is explicit and must be
                // reproduced verbatim in the re-synthesized document: the
                // byte-equal eval.yaml guard admits only the original record.
                saved_offline_images = config
                    .sandbox
                    .as_ref()
                    .and_then(|sandbox| sandbox.offline_images);
                #[cfg(unix)]
                let has_recorded_source =
                    match std::fs::symlink_metadata(job.path.join("request-source.json")) {
                        Ok(_) => true,
                        Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
                        Err(error) => return Err(error.into()),
                    };
                #[cfg(not(unix))]
                let has_recorded_source = false;
                if flags.dataset_lock.is_none() || has_recorded_source {
                    load_persisted_dataset(flags, job, &config)?
                } else {
                    None
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => return Err(error.into()),
        }
    } else {
        None
    };
    let dataset = match persisted {
        Some(dataset) => dataset,
        None => resolver.resolve(flags, presenter.as_deref())?,
    };
    dataset.validate_lock_bytes()?;
    let document = synthesize(
        flags,
        &dataset,
        &options.cache_dir,
        saved_fetch,
        saved_offline_images,
    )?;
    if flags.print_config {
        let ResolvedShortcut::Native { yaml, .. } = document else {
            return Err(usage(
                "--print-config is not available for -a oracle; the oracle job runs each task's reference solution and has no eval.yaml",
            ));
        };
        aiperf_core::terminal::output::emit(&yaml)?;
        return Ok(0);
    }
    if !cfg!(unix) {
        return Err(anyhow::anyhow!(
            "Harbor datasets (-d) need Unix (Linux or macOS) no-follow admission; this host is {}",
            std::env::consts::OS
        ));
    }
    let job = job.context("admitted shortcut job location missing")?;
    let resume = if let ResolvedShortcut::Native { yaml, .. } = &document {
        job.admit(yaml.as_bytes(), dataset.lock.digest_sha256())?
    } else {
        if std::fs::symlink_metadata(&job.path).is_ok() {
            anyhow::bail!(
                "oracle job directory already exists; eligibility-only resume belongs to the oracle pipeline"
            );
        }
        false
    };
    stage(
        PreparedShortcut {
            #[cfg(unix)]
            request_source_json: (!resume)
                .then(|| terminal_request::shortcut(flags, dataset.original_lock_json.as_deref()))
                .transpose()?,
            dataset,
            document,
            job,
            options,
            resume,
            endpoint,
        },
        // The stage only runs when a job exists, which is exactly when the
        // presenter was created above.
        presenter.context("admitted shortcut presentation missing")?,
    )
}

/// One expanded `-p` local task directory.
#[derive(Debug)]
struct LocalTask {
    /// The task directory name (Harbor's LocalTaskId name).
    name: String,
    /// Absolute task directory.
    path: PathBuf,
}

/// The `-p` expansion: the selected task plus every skipped directory entry
/// with its reason (Harbor drops invalid entries silently; we label them).
#[derive(Debug)]
struct LocalExpansion {
    task: LocalTask,
    skipped: Vec<(String, String)>,
}

/// The `-p` local shortcut: expand the task directory, synthesize the
/// `dataset.kind: local` document and print or run it. Execution rides the
/// single-task document pipeline (`run.rs::run_local_shortcut`), which the
/// shortcut stage cannot reach; the stage never sees a local document.
/// Named-job resume and the lock-bound preparation phases stay with locked
/// Harbor datasets: a `-p` run always creates a fresh job directory.
fn dispatch_local(
    flags: &ShortcutFlags,
    presentation: super::presenter::Presentation,
    web: Option<crate::common::web_bind::WebBind>,
    output: Option<&Path>,
    _stage: impl FnOnce(
        PreparedShortcut,
        Box<dyn super::presenter::EvalPresenter>,
    ) -> anyhow::Result<i32>,
) -> anyhow::Result<i32> {
    let path = flags.path.as_deref().context("admitted -p path missing")?;
    let expansion = expand_local_tasks(path, flags)?;
    for (name, reason) in &expansion.skipped {
        // Harbor skips invalid entries silently; label every one.
        tracing::info!(entry = %name, reason = %reason, "-p skips an invalid task directory");
        let _ = aiperf_core::terminal::output::emit_err(&format!(
            "warning: -p skips {name}: {reason}\n"
        ));
    }
    let ResolvedShortcut::Native { config, yaml } = synthesize_local(flags, &expansion.task)?
    else {
        return Err(usage("admitted -p shortcut is a native document"));
    };
    if flags.print_config {
        aiperf_core::terminal::output::emit(&yaml)?;
        return Ok(0);
    }
    let job = JobDirectory::resolve(
        flags,
        output,
        &chrono::Local::now()
            .format("%Y-%m-%d__%H-%M-%S")
            .to_string(),
    )?;
    super::run::run_local_shortcut(&config, &yaml, &job.path, presentation, web, flags)
}

/// Expand `-p PATH`: PATH itself as one task directory, or every valid task
/// subdirectory of PATH (Harbor's `DatasetConfig(path=...)`), applying
/// -i/-x/-l over directory names. Invalid entries are returned as named skips.
fn expand_local_tasks(path: &Path, flags: &ShortcutFlags) -> anyhow::Result<LocalExpansion> {
    let original = path;
    let path = std::path::absolute(path)?;
    match std::fs::symlink_metadata(&path) {
        Ok(metadata) if metadata.is_dir() => {}
        Ok(_) => {
            return Err(usage(format!(
                "-p expects a task directory or a directory of task directories: {}",
                original.display()
            )));
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(usage(format!(
                "-p path does not exist: {}",
                original.display()
            )));
        }
        Err(error) => {
            return Err(error)
                .with_context(|| format!("unable to inspect -p path {}", original.display()));
        }
    }
    if local_task_dir_problem(&path).is_none() {
        // PATH itself is one task directory; Harbor ignores dataset filters
        // there, and a filter that cannot apply is refused, never dropped.
        if !flags.include_task_name.is_empty()
            || !flags.exclude_task_name.is_empty()
            || flags.n_tasks.is_some()
        {
            return Err(usage(
                "-i/-x/-l filter a directory of task directories; the -p path is itself a task directory",
            ));
        }
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .context("-p path has no directory name")?;
        return Ok(LocalExpansion {
            task: LocalTask { name, path },
            skipped: Vec::new(),
        });
    }
    let mut entries = std::fs::read_dir(&path)
        .with_context(|| format!("unable to list -p directory {}", original.display()))?
        .collect::<Result<Vec<_>, _>>()
        .with_context(|| format!("unable to list -p directory {}", original.display()))?;
    entries.sort_by_key(|entry| entry.file_name());
    let mut tasks = Vec::new();
    let mut skipped = Vec::new();
    for entry in entries {
        let name = entry.file_name().to_string_lossy().into_owned();
        match local_task_dir_problem(&entry.path()) {
            None => tasks.push(LocalTask {
                name,
                path: entry.path(),
            }),
            Some(reason) => skipped.push((name, reason)),
        }
    }
    if tasks.is_empty() {
        return Err(usage(format!(
            "-p {} is not a task directory and holds no valid task directories",
            original.display()
        )));
    }
    let includes = flags
        .include_task_name
        .iter()
        .map(|pattern| fnmatch(pattern))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let excludes = flags
        .exclude_task_name
        .iter()
        .map(|pattern| fnmatch(pattern))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let mut selected = tasks
        .into_iter()
        .filter(|task| includes.is_empty() || includes.iter().any(|p| p.is_match(&task.name)))
        .filter(|task| !excludes.iter().any(|p| p.is_match(&task.name)))
        .collect::<Vec<_>>();
    if let Some(count) = flags.n_tasks {
        selected.truncate(count);
    }
    if selected.is_empty() {
        return Err(usage(format!(
            "no task directory under {} matched the -i/-x/-l selection",
            original.display()
        )));
    }
    if selected.len() > 1 {
        let names = selected
            .iter()
            .map(|task| task.name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(usage(format!(
            "-p {} holds {} task directories ({names}); dataset.kind: local runs one task — \
             narrow the selection with -i NAME",
            original.display(),
            selected.len()
        )));
    }
    let task = selected
        .into_iter()
        .next()
        .context("selected local task missing")?;
    Ok(LocalExpansion { task, skipped })
}

/// Why `path` is not a runnable local task directory, mirroring the oracle's
/// `TaskModel.is_valid_dir` structural checks (`task.toml` + `environment/` +
/// parseable manifest + instruction layout); `None` means it is one. Deeper
/// manifest/verifier semantics are enforced by the importer at binding.
fn local_task_dir_problem(path: &Path) -> Option<String> {
    if !path.is_dir() {
        return Some("not a directory".to_owned());
    }
    let manifest = path.join("task.toml");
    if !manifest.is_file() {
        return Some("no task.toml".to_owned());
    }
    if !path.join("environment").is_dir() {
        return Some("no environment/ directory".to_owned());
    }
    let bytes = match super::read_bounded_eval_file(&manifest, "task manifest") {
        Ok(bytes) => bytes,
        Err(error) => return Some(format!("unreadable task.toml: {error:#}")),
    };
    let Ok(manifest) = std::str::from_utf8(&bytes)
        .map_err(|error| error.to_string())
        .and_then(|text| {
            text.parse::<toml::Value>()
                .map_err(|error| error.to_string())
        })
    else {
        return Some("task.toml does not parse".to_owned());
    };
    let steps = manifest.get("steps").and_then(toml::Value::as_array);
    if let Some(steps) = steps.filter(|steps| !steps.is_empty()) {
        for step in steps {
            let Some(name) = step.get("name").and_then(toml::Value::as_str) else {
                return Some("a [steps] entry has no name".to_owned());
            };
            if !path
                .join("steps")
                .join(name)
                .join("instruction.md")
                .is_file()
            {
                return Some(format!("step {name} has no steps/{name}/instruction.md"));
            }
        }
    } else if !path.join("instruction.md").is_file() {
        return Some("missing instruction.md".to_owned());
    }
    None
}

/// Synthesize the `dataset.kind: local` document for one expanded `-p` task:
/// one trial, no `run:` section and no image ledger (both are locked-Harbor
/// surfaces), raw capture off unless an explicit `--capture-raw` fails
/// validation.
fn synthesize_local(flags: &ShortcutFlags, task: &LocalTask) -> anyhow::Result<ResolvedShortcut> {
    let verify = flags.verify.as_deref().unwrap_or(if flags.is_provider() {
        "fresh"
    } else {
        "authored"
    });
    let sandbox = json!({
        "verify": verify,
        "verifier_egress": flags.verifier_egress.as_deref().unwrap_or("authored"),
    });
    let agent = if let Some(provider) = flags
        .agent
        .as_deref()
        .filter(|agent| PROVIDERS.contains(agent))
    {
        json!({
            "kind": "external",
            "provider": provider,
            "version": flags.agent_version,
            "limits": { "wall_time_seconds": flags.agent_wall_time_seconds },
        })
    } else if flags.is_package_external() {
        json!({
            "kind": "external",
            "model_binding": std::path::absolute(flags.model_binding.as_ref().context("admitted external binding missing")?)?,
            "limits": { "wall_time_seconds": flags.agent_wall_time_seconds },
        })
    } else {
        json!({
            "kind": "native", "preset": flags.agent.as_deref().unwrap_or("aiperf-shell-v1"),
            "limits": { "model_calls": flags.model_calls, "wall_time_seconds": flags.agent_wall_time_seconds,
                "command_timeout_seconds": flags.command_timeout_seconds,
                "context_tokens": flags.context_tokens, "enable_summarize": flags.enable_summarize,
                "proactive_summarization_threshold": flags.proactive_summarization_threshold,
                "max_parallel_tool_calls": flags.max_parallel_tool_calls },
            "sampling": { "temperature": flags.temperature, "max_output_tokens": flags.max_output_tokens },
        })
    };
    let profile_id = flags.endpoint_profile.as_deref().unwrap_or("default");
    let mut value = json!({
        "schema": "aiperf.eval/1",
        // The absolute expanded task directory: a printed document runs from
        // any working directory.
        "dataset": { "kind": "local", "path": task.path },
        "endpoint_profiles": { (profile_id): { "type": flags.endpoint_type.as_deref().unwrap_or("chat"), "urls": [flags.url], "model": flags.model,
            "streaming": true, "api_key_env": flags.api_key_env, "auth_type": flags.auth_type,
            "bearer_token_env": flags.bearer_token_env, "path": flags.endpoint_path,
            "headers_env": header_env_map(&flags.header_env)? } },
        "agent": agent,
        "sandbox": sandbox,
    });
    // A provider agent's model client runs inside the task container, off the
    // native client raw-capture plane, so no capture section is authored.
    if !flags.is_provider() && !flags.is_package_external() {
        value["capture"] = json!({ "raw": flags.capture_raw });
    }
    let mut config: EvalRunConfig = serde_json::from_value(value)
        .context("synthesized document does not decode as a strict aiperf.eval/1 configuration")?;
    flags.apply_environment(&mut config)?;
    if flags.is_package_external() {
        config
            .validate()
            .or_else(|_| config.validate_terminal_product())
    } else {
        config.validate()
    }
    .map_err(|error| usage(error.to_string()))?;
    let evidence = if flags.is_package_external() {
        "Package external Driver scores use the recorded task policy; absent model observations stay absent and provider qualification is separate."
    } else if flags.is_provider() {
        "Installed CLI provider scores are relative evidence, not Harbor/leaderboard-comparable; installed versions are trial-local provenance."
    } else {
        "Native agent scores are relative evidence, not Harbor/leaderboard-comparable."
    };
    let yaml = format!(
        "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n# SPDX-License-Identifier: Apache-2.0\n# Synthesized by aiperf eval run from local task directory {}; no dataset lock.\n# {evidence}\n{}",
        task.path.display(),
        serde_yaml::to_string(&config)?
    );
    Ok(ResolvedShortcut::Native {
        config: Box::new(config),
        yaml,
    })
}

fn load_persisted_dataset(
    flags: &ShortcutFlags,
    job: &JobDirectory,
    config: &EvalRunConfig,
) -> anyhow::Result<Option<ResolvedDataset>> {
    let bytes =
        aiperf_eval::source::read_bounded_lock(&job.path.join("dataset.lock.json"), u64::MAX)?;
    let lock = ExecutableDatasetLock::from_json_bytes(&bytes)?;
    let has_recorded_selection = {
        #[cfg(unix)]
        {
            if flags.dataset_lock.is_some() {
                let bytes = aiperf_eval::source::read_bounded_lock(
                    &job.path.join("request-source.json"),
                    u64::MAX,
                )?;
                let source = terminal_request::TerminalRequestSource::from_slice(&bytes)?;
                if !source.matches_shortcut(flags)? {
                    return Ok(None);
                }
                anyhow::ensure!(
                    source.matches_lock_selection(flags)?,
                    "named job original request or task selection changed; choose a new job name or use eval resume without selection overrides"
                );
                true
            } else {
                false
            }
        }
        #[cfg(not(unix))]
        {
            false
        }
    };
    if !has_recorded_selection {
        validate_persisted_v2_selection(flags, &lock)?;
    } else if let ExecutableDatasetLock::V2(lock) = &lock {
        // The request already binds the original filter arguments; only disclose
        // fallback provenance, without reselecting the narrowed effective lock.
        warn_root_filter_fallback(lock.release());
    }
    let dataset = persisted_dataset_from_lock(flags, lock, bytes, config)?;
    let _ = aiperf_core::terminal::output::emit_err(&format!(
        "Resuming persisted dataset lock {}; mutable Hub membership is not resolved\n",
        dataset.lock.digest_sha256()
    ));
    Ok(Some(dataset))
}

fn validate_persisted_v2_selection(
    flags: &ShortcutFlags,
    lock: &ExecutableDatasetLock,
) -> anyhow::Result<()> {
    if let ExecutableDatasetLock::V2(lock) = lock {
        let available = lock
            .release()
            .members()
            .iter()
            .map(|member| member.ordinal)
            .collect::<Vec<_>>();
        let selection = selection_v2(flags, lock.release(), &available)?;
        anyhow::ensure!(
            &selection == lock.selection(),
            "named job task selection changed; choose a new job name or use eval resume without selection overrides"
        );
    }
    Ok(())
}

fn persisted_dataset_from_lock(
    flags: &ShortcutFlags,
    lock: ExecutableDatasetLock,
    lock_json: Vec<u8>,
    config: &EvalRunConfig,
) -> anyhow::Result<ResolvedDataset> {
    if let Some(reference) = &flags.dataset {
        let (name, version) = reference
            .split_once('@')
            .map_or((reference.as_str(), None), |(name, version)| {
                (name, Some(version))
            });
        anyhow::ensure!(
            name == lock.name(),
            "named job is bound to a different dataset"
        );
        if let Some(version) = version {
            let immutable_version =
                matches!(&lock, ExecutableDatasetLock::V1(_)) || version.starts_with("sha256:");
            anyhow::ensure!(
                !immutable_version || version == lock.version(),
                "named job is bound to a different dataset version"
            );
        }
    }
    let aiperf_eval::capture::run_config::DatasetConfig::Harbor {
        visibility,
        max_source_bytes,
        max_source_entries,
        ..
    } = &config.dataset
    else {
        anyhow::bail!("stored job is not a Harbor dataset run");
    };

    Ok(ResolvedDataset {
        lock,
        lock_json,
        original_lock_json: None,
        limits: HarborDatasetSourceLimits {
            bytes: *max_source_bytes,
            entries: *max_source_entries,
        },
        visibility: *visibility,
        #[cfg(unix)]
        credentials: Default::default(),
        known_issues: None,
        sources: aiperf_eval::source::ResolvedSources::LockOnly,
    })
}

impl ShortcutFlags {
    fn timeout_multipliers(&self) -> Option<aiperf_eval::capture::run_config::TimeoutMultipliers> {
        let values = aiperf_eval::capture::run_config::TimeoutMultipliers {
            general: self.timeout_multiplier,
            agent: self.agent_timeout_multiplier,
            verifier: self.verifier_timeout_multiplier,
            agent_setup: self.agent_setup_timeout_multiplier,
            environment_build: self.environment_build_timeout_multiplier,
        };
        [
            values.general,
            values.agent,
            values.verifier,
            values.agent_setup,
            values.environment_build,
        ]
        .iter()
        .any(Option::is_some)
        .then_some(values)
    }

    /// Apply task-phase overrides without mutating the host's process environment.
    pub(super) fn apply_authored_environment(
        &self,
        config: &mut EvalRunConfig,
    ) -> anyhow::Result<()> {
        config
            .agent
            .env
            .extend(super::task_environment::overrides(&self.agent_env)?);
        config
            .verifier
            .env
            .extend(super::task_environment::overrides(&self.verifier_env)?);
        Ok(())
    }

    /// Resolve private dotenv inputs only for new execution.
    pub(super) fn apply_environment(&self, config: &mut EvalRunConfig) -> anyhow::Result<()> {
        self.apply_authored_environment(config)?;
        config.task_environment = super::task_environment::load(self.env_file.as_deref())?;
        Ok(())
    }

    /// Harbor `-t`/`--task ORG/NAME[@REF]` sugar: the single Hub task runs as
    /// the dataset of the same coordinate with an exact task-name filter
    /// (`-d ORG/NAME[@REF] -i ORG/NAME`). When the task's org is not a dataset
    /// name the mapping does not resolve; the resolution/selection errors say
    /// so and name the explicit `-d DATASET -i NAME` form.
    fn admit_task_sugar(&mut self) -> anyhow::Result<()> {
        let Some(reference) = self.task.clone() else {
            return Ok(());
        };
        let (name, pinned) = match reference.rsplit_once('@') {
            Some((_, "")) => return Err(usage(E_TASK_SHAPE)),
            Some((name, pinned)) => (name, Some(pinned)),
            None => (reference.as_str(), None),
        };
        // Harbor's package-reference name shape (ORG_NAME_PATTERN).
        fn segment(segment: &str) -> bool {
            segment
                .bytes()
                .next()
                .is_some_and(|byte| byte.is_ascii_alphanumeric())
                && segment
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
        }
        let valid = !name.contains("..")
            && name
                .split_once('/')
                .is_some_and(|(org, short)| !short.contains('/') && segment(org) && segment(short));
        if !valid {
            return Err(usage(E_TASK_SHAPE));
        }
        self.dataset = Some(match pinned {
            Some(pinned) => format!("{name}@{pinned}"),
            None => name.to_owned(),
        });
        // Package members filter on their exact qualified task name.
        self.include_task_name = vec![name.to_owned()];
        Ok(())
    }

    /// Fold Harbor `--ak`/`--agent-kwarg KEY=VALUE` assignments into the typed
    /// native-preset fields they name. Known keys behave exactly like their
    /// dedicated flags (a supplied pair conflicts rather than silently
    /// winning); unknown keys are refused with the supported list, and no
    /// value reaches a container environment or argv.
    fn admit_agent_kwargs(&mut self) -> anyhow::Result<()> {
        if self.agent_kwarg.is_empty() {
            return Ok(());
        }
        if self.is_oracle() || self.is_provider() || self.is_package_external() {
            return Err(usage(format!(
                "--ak/--agent-kwarg maps native aiperf-shell preset fields ({}); -a oracle calls no model and claude-code/codex/pi/external agents own their requests",
                AGENT_KWARG_KEYS.join(", ")
            )));
        }
        let unsupported = |key: &str| {
            usage(format!(
                "unsupported --ak key {key:?}; supported keys: {}",
                AGENT_KWARG_KEYS.join(", ")
            ))
        };
        let mut seen = std::collections::BTreeSet::new();
        for assignment in &self.agent_kwarg {
            let Some((key, value)) = assignment.split_once('=') else {
                return Err(usage("--ak expects KEY=VALUE"));
            };
            if !AGENT_KWARG_KEYS.contains(&key) {
                return Err(unsupported(key));
            }
            // A repeated --ak key redefines it (last definition wins, as
            // Harbor's parse_kwargs); pairing --ak with its dedicated flag
            // conflicts instead of silently picking one.
            let repeated = !seen.insert(key);
            let flag = format!("--{}", key.replace('_', "-"));
            let set = |slot: &mut Option<f64>, parsed: f64| {
                if !repeated && slot.is_some() {
                    return Err(usage(format!(
                        "--ak {key} conflicts with {flag}; supply one"
                    )));
                }
                *slot = Some(parsed);
                Ok(())
            };
            match key {
                "temperature" => {
                    let parsed = value
                        .parse::<f64>()
                        .ok()
                        .filter(|v| v.is_finite() && *v >= 0.0)
                        .ok_or_else(|| {
                            usage(format!("--ak {key} expects a finite nonnegative number"))
                        })?;
                    set(&mut self.temperature, parsed)?;
                }
                "command_timeout_seconds" => {
                    let parsed = value
                        .parse::<f64>()
                        .ok()
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .ok_or_else(|| {
                            usage(format!("--ak {key} expects a finite positive number"))
                        })?;
                    set(&mut self.command_timeout_seconds, parsed)?;
                }
                "max_output_tokens" | "model_calls" => {
                    let parsed = value
                        .parse::<u32>()
                        .ok()
                        .filter(|v| *v > 0)
                        .ok_or_else(|| usage(format!("--ak {key} expects a positive integer")))?;
                    let slot = if key == "model_calls" {
                        &mut self.model_calls
                    } else {
                        &mut self.max_output_tokens
                    };
                    if !repeated && slot.is_some() {
                        return Err(usage(format!(
                            "--ak {key} conflicts with {flag}; supply one"
                        )));
                    }
                    *slot = Some(parsed);
                }
                "context_tokens" => {
                    let parsed = value
                        .parse::<u32>()
                        .ok()
                        .filter(|v| *v > 0)
                        .ok_or_else(|| usage(format!("--ak {key} expects a positive integer")))?;
                    if !repeated && self.context_tokens.is_some() {
                        return Err(usage(format!(
                            "--ak {key} conflicts with {flag}; supply one"
                        )));
                    }
                    self.context_tokens = Some(parsed);
                }
                "proactive_summarization_threshold" => {
                    // Harbor's documented semantic: 0 disables the proactive
                    // trigger, so zero is accepted here (unlike the other
                    // integer knobs).
                    let parsed = value.parse::<u32>().ok().ok_or_else(|| {
                        usage(format!("--ak {key} expects a nonnegative integer"))
                    })?;
                    if !repeated && self.proactive_summarization_threshold.is_some() {
                        return Err(usage(format!(
                            "--ak {key} conflicts with {flag}; supply one"
                        )));
                    }
                    self.proactive_summarization_threshold = Some(parsed);
                }
                "max_parallel_tool_calls" => {
                    // One is the reference-comparable serial default, so zero is
                    // refused rather than treated as "off".
                    let parsed = value
                        .parse::<u32>()
                        .ok()
                        .filter(|v| *v > 0)
                        .ok_or_else(|| usage(format!("--ak {key} expects a positive integer")))?;
                    if !repeated && self.max_parallel_tool_calls.is_some() {
                        return Err(usage(format!(
                            "--ak {key} conflicts with {flag}; supply one"
                        )));
                    }
                    self.max_parallel_tool_calls = Some(parsed);
                }
                "enable_summarize" => {
                    let parsed = match value.to_ascii_lowercase().as_str() {
                        "true" | "1" => true,
                        "false" | "0" => false,
                        _ => {
                            return Err(usage(format!("--ak {key} expects true or false")));
                        }
                    };
                    if !repeated && self.enable_summarize.is_some() {
                        return Err(usage(format!(
                            "--ak {key} conflicts with {flag}; supply one"
                        )));
                    }
                    self.enable_summarize = Some(parsed);
                }
                // `AGENT_KWARG_KEYS` gates the loop above; a listed key with
                // no arm here is refused rather than silently ignored.
                _ => return Err(unsupported(key)),
            }
        }
        Ok(())
    }

    fn is_oracle(&self) -> bool {
        self.agent.as_deref().unwrap_or(if self.model.is_some() {
            "aiperf-shell-v1"
        } else {
            "oracle"
        }) == "oracle"
    }

    /// Whether `--agent` names an installed third-party CLI provider.
    fn is_provider(&self) -> bool {
        self.agent
            .as_deref()
            .is_some_and(|agent| PROVIDERS.contains(&agent))
    }

    fn is_package_external(&self) -> bool {
        self.agent.as_deref() == Some("external")
    }

    /// Effective image posture: up-front preparation runs for `--eager-images`,
    /// for `--prepare-only` (its purpose is preparing sources and images), and
    /// for package external direct execution (its executors bind recorded
    /// prepared-image identity). Otherwise each trial builds/pulls its
    /// task's image when the trial starts, as Harbor does.
    fn is_eager_image_run(&self) -> bool {
        self.eager_images || self.prepare_only || self.is_package_external()
    }

    fn validate(&self) -> anyhow::Result<()> {
        if self.is_package_external() != self.model_binding.is_some() {
            return Err(usage(
                "-a external requires --model-binding PATH; --model-binding requires explicit -a external",
            ));
        }
        if self.is_package_external() {
            if self.api_key_env.is_some()
                || self.bearer_token_env.is_some()
                || self.auth_type.is_some()
                || !self.header_env.is_empty()
            {
                return Err(usage(
                    "package external Drivers require a keyless binding; credential and header carriers do not apply",
                ));
            }
            if !self.prepare_only {
                let overrides = super::task_environment::overrides(&self.agent_env)?;
                aiperf_eval::execution::task::binding::validate_keyless_environment(
                    overrides.keys().map(String::as_str),
                )
                .map_err(|error| usage(error.to_string()))?;
            }
            if self.temperature.is_some()
                || self.max_output_tokens.is_some()
                || self.model_calls.is_some()
                || self.command_timeout_seconds.is_some()
                || self.endpoint_path.is_some()
                || self.capture_raw
                || self.no_capture_raw
            {
                return Err(usage(
                    "package external Drivers own their model requests; native sampling, model-call, command-observation, endpoint-path and raw-capture controls do not apply",
                ));
            }
            if self.n_repetitions.is_some()
                || self.n_concurrent.is_some()
                || self.verifier_concurrency.is_some()
                || self.docker_ops.is_some()
                || self.max_retries.is_some()
                || self.export.is_some()
                || self.upload
            {
                return Err(usage(
                    "package external eval run scheduling and export are not implemented yet; supplied repetition, pool, retry and export controls cannot be silently ignored",
                ));
            }
        }
        if let Some(multipliers) = self.timeout_multipliers() {
            multipliers
                .validate()
                .map_err(|error| usage(error.to_string()))?;
        }
        if self.agent_version.is_some() && !self.is_provider() {
            return Err(usage("--agent-version requires -a claude-code|codex|pi"));
        }
        if self
            .agent_version
            .as_deref()
            .is_some_and(|version| !provider_version::is_valid(version))
        {
            return Err(usage(provider_version::validation_message(
                "--agent-version",
            )));
        }
        if self
            .agent_wall_time_seconds
            .is_some_and(|seconds| !seconds.is_finite() || seconds <= 0.0)
        {
            return Err(usage(
                "--agent-wall-time-seconds must be finite and positive",
            ));
        }
        if self.dataset.is_none()
            && self.dataset_lock.is_none()
            && self.path.is_none()
            && self.task.is_none()
        {
            return Err(usage(E_NONE));
        }
        if self.path.is_some() {
            if self.is_oracle() {
                return Err(usage(
                    "-a oracle runs locked Harbor members' reference solutions; -p names a local task directory",
                ));
            }
            if !self.repository.is_empty() {
                return Err(usage(
                    "--repository maps locked Harbor Git URLs; -p names local task directories",
                ));
            }
            if self.sample.is_some() {
                return Err(usage("--sample is lock-seeded; -p has no dataset lock"));
            }
            if self.job_name.is_some() {
                return Err(usage(
                    "named-job resume belongs to locked Harbor suites; -p writes a fresh -o directory",
                ));
            }
            // A local task directory has no Hub acquisition to take offline
            // and no eval cache to relocate; never accept these silently.
            if self.offline || self.cache_dir.is_some() || self.allow_full_tree_fetch {
                return Err(usage(
                    "-p runs a local task directory: there is no Hub acquisition to take offline and no eval cache to relocate, so --offline, --cache-dir and --allow-full-tree do not apply",
                ));
            }
            // dataset.kind: local runs one trial: suite scheduling,
            // preparation phases and Harbor export belong to locked datasets.
            if self.n_repetitions.is_some()
                || self.n_concurrent.is_some()
                || self.verifier_concurrency.is_some()
                || self.docker_ops.is_some()
                || self.max_retries.is_some()
                || self.seed.is_some()
                || self.timeout_multipliers().is_some()
                || self.export.is_some()
                || self.upload
                || self.eligibility
                || self.prepare_only
                || self.eager_images
                || self.image_concurrency.is_some()
                || self.min_free_bytes.is_some()
            {
                return Err(usage(
                    "-p runs one local task; suite repetitions, pools, retries, seed, timeout multipliers, export and preparation phases belong to locked Harbor datasets",
                ));
            }
        }
        if self.task.is_some() && (self.n_tasks.is_some() || self.sample.is_some()) {
            return Err(usage(
                "-t runs one exact Hub task; -l/--sample filter dataset selections",
            ));
        }
        if self.registry_url.is_some() && self.registry_path.is_none() {
            return Err(usage(
                "custom Git registry URLs require --registry-path; omit --registry-url to use Harbor Hub",
            ));
        }
        if let Some(agent) = self.agent.as_deref()
            && ![
                "aiperf-shell-v1",
                "aiperf-shell-editor-v1",
                "oracle",
                "external",
                "claude-code",
                "codex",
                "pi",
            ]
            .contains(&agent)
        {
            return Err(usage(format!(
                "agent {agent:?} is a Harbor installed agent, which aiperf does not run yet; available: aiperf-shell-v1, aiperf-shell-editor-v1, oracle, external, claude-code, codex, pi"
            )));
        }
        if self
            .environment
            .as_deref()
            .is_some_and(|environment| environment != "docker")
        {
            return Err(usage("only Docker is implemented"));
        }
        if self.is_oracle() {
            if self.model.is_some() || self.url.is_some() {
                return Err(usage(E_ORACLE_M));
            }
            if self.print_config {
                return Err(usage(
                    "--print-config is not available for -a oracle; the oracle job runs each task's reference solution and has no eval.yaml",
                ));
            }
            if self.api_key_env.is_some()
                || self.auth_type.is_some()
                || self.bearer_token_env.is_some()
                || self.endpoint_type.is_some()
                || self.endpoint_path.is_some()
                || !self.header_env.is_empty()
                || self.endpoint_profile.is_some()
                || self.temperature.is_some()
                || self.max_output_tokens.is_some()
                || self.model_calls.is_some()
                || self.command_timeout_seconds.is_some()
                || self.capture_raw
                || self.no_capture_raw
            {
                return Err(usage(
                    "oracle calls no model; endpoint, native-agent and capture flags do not apply",
                ));
            }
            if self.n_repetitions.is_some()
                || self.n_concurrent.is_some()
                || self.verifier_concurrency.is_some()
                || self.docker_ops.is_some()
                || self.max_retries.is_some()
                || self.seed.is_some()
                || self.export.is_some()
                || self.upload
            {
                return Err(usage(
                    "oracle is a serial eligibility-only sweep; suite repetitions, pools, retries, seed and export flags do not apply",
                ));
            }
        } else {
            if self.url.is_none() {
                return Err(usage(if self.is_provider() {
                    "-a claude-code/codex/pi needs --url: the installed CLI calls the Anthropic/OpenAI-compatible endpoint you name"
                } else {
                    E_URL
                }));
            }
            if self.model.is_none() {
                return Err(usage("an agent needs -m/--model MODEL"));
            }
            validate_endpoint(self.url.as_deref().unwrap_or(""))?;
            // A provider agent runs the installed CLI, whose request fields
            // it builds itself: native sampling and model-call caps never
            // reach it.
            if self.is_provider()
                && (self.temperature.is_some()
                    || self.max_output_tokens.is_some()
                    || self.model_calls.is_some()
                    || self.command_timeout_seconds.is_some()
                    || self.endpoint_path.is_some()
                    || self.capture_raw
                    || self.no_capture_raw)
            {
                return Err(usage(
                    "agent claude-code/codex/pi builds its own requests; --temperature, \
                     --max-output-tokens, --model-calls, --command-timeout-seconds, \
                     --endpoint-path, --capture-raw and --no-capture-raw do not apply",
                ));
            }
        }
        if self.api_key_env.is_some() && self.bearer_token_env.is_some() {
            return Err(usage(
                "--api-key-env and --bearer-token-env are both set; choose one credential mode",
            ));
        }
        // A provider agent (claude-code/codex/pi) owns its credential carrier:
        // --bearer-token-env names the host variable holding the OAuth/bearer
        // credential (ANTHROPIC_AUTH_TOKEN, or the ChatGPT auth.json contents;
        // pi has no bearer carrier and is refused at document validation), so
        // the Messages-envelope requirement never applies there.
        if (self.auth_type.is_some() || self.bearer_token_env.is_some())
            && (self.endpoint_type.as_deref() != Some("messages")
                || self.auth_type.as_deref() != Some("bearer")
                || self.bearer_token_env.is_none()
                || self.api_key_env.is_some())
            && !self.is_provider()
        {
            return Err(usage(
                "bearer auth requires --endpoint-type messages --auth-type bearer --bearer-token-env ENV without --api-key-env",
            ));
        }
        if self.is_provider()
            && self.bearer_token_env.is_some()
            && (self.auth_type.is_some() || self.endpoint_type.is_some())
        {
            return Err(usage(
                "agent claude-code/codex takes --bearer-token-env alone (pi has no bearer carrier; use --api-key-env); --auth-type and --endpoint-type are the native Messages envelope and do not apply",
            ));
        }
        if let Some(name) = self
            .bearer_token_env
            .as_deref()
            .or(self.api_key_env.as_deref())
        {
            if !is_env_name(name) {
                return Err(usage(E_KEYNAME));
            }
            if std::env::var(name)
                .ok()
                .is_none_or(|value| value.is_empty())
            {
                return Err(Refusal::failure(format!(
                    "credential environment variable {name} is not set or is empty; export it and retry"
                )));
            }
        }
        for variable in header_env_map(&self.header_env)?.values() {
            aiperf_eval::capture::endpoint_profile::check_api_key_env(Some(variable))
                .map_err(|error| Refusal::failure(error.to_string()))?;
        }
        for pattern in self.include_task_name.iter().chain(&self.exclude_task_name) {
            fnmatch(pattern)?;
        }
        if self.image_concurrency == Some(0) {
            return Err(usage("--image-concurrency must be positive"));
        }
        if self.n_tasks == Some(0) || self.sample == Some(0) {
            return Err(usage("-l/--sample must be positive"));
        }
        if self.max_retries == Some(u32::MAX) {
            return Err(usage(
                "--max-retries plus its initial execution must fit u32",
            ));
        }
        if self.n_repetitions == Some(0) {
            return Err(usage("--n-repetitions must be positive"));
        }
        for (flag, value) in [
            ("--n-concurrent", self.n_concurrent.as_deref()),
            (
                "--verifier-concurrency",
                self.verifier_concurrency.as_deref(),
            ),
        ] {
            if let Some(value) = value {
                pool_size(flag, value)?;
            }
        }
        if self.docker_ops == Some(0) {
            return Err(usage("--docker-ops must be positive"));
        }
        if self.model_calls == Some(0) || self.max_output_tokens == Some(0) {
            return Err(usage(
                "model calls and maximum output tokens must be positive",
            ));
        }
        if self.temperature.is_some_and(|t| !t.is_finite() || t < 0.0) {
            return Err(usage("--temperature must be finite and nonnegative"));
        }
        for value in [self.agent_wall_time_seconds, self.command_timeout_seconds]
            .into_iter()
            .flatten()
        {
            if !value.is_finite() || value <= 0.0 {
                return Err(usage(
                    "wall and command timeouts must be finite and positive",
                ));
            }
        }
        if let Some(name) = &self.job_name {
            validate_segment(name)?;
        }
        if let Some(profile) = &self.endpoint_profile {
            validate_segment(profile)?;
        }
        Ok(())
    }

    fn pipeline_options(&self) -> anyhow::Result<PipelineOptions> {
        let cache_dir = if let Some(path) = &self.cache_dir {
            path.clone()
        } else {
            aiperf_eval::source::cache::CacheOptions::from_env()?.root
        };
        Ok(PipelineOptions {
            cache_dir: std::path::absolute(cache_dir)?,
            offline: self.offline,
            allow_full_tree_fetch: self.allow_full_tree_fetch,
            prepare_only: self.prepare_only,
            eligibility: self.eligibility || (self.is_oracle() && !self.prepare_only),
            eager_images: self.is_eager_image_run(),
            image_concurrency: self.image_concurrency.unwrap_or(4),
            min_free_bytes: self.min_free_bytes.unwrap_or(20 * 1024 * 1024 * 1024),
            export_harbor: self.export.is_some() || self.upload,
            upload: upload_request(self),
        })
    }
}

fn is_env_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    bytes
        .next()
        .is_some_and(|byte| byte.is_ascii_alphabetic() || byte == b'_')
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

fn header_env_map(values: &[String]) -> anyhow::Result<BTreeMap<String, String>> {
    let mut headers = BTreeMap::new();
    for value in values {
        let (header, variable) = value
            .split_once('=')
            .ok_or_else(|| usage("--header-env expects HEADER=ENV names, never a value"))?;
        if header.is_empty()
            || !header
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
            || !is_env_name(variable)
        {
            return Err(usage(
                "--header-env expects valid header and environment names",
            ));
        }
        if headers
            .insert(header.to_ascii_lowercase(), variable.to_owned())
            .is_some()
        {
            return Err(usage("--header-env repeats a header name"));
        }
    }
    Ok(headers)
}

fn validate_endpoint(value: &str) -> anyhow::Result<()> {
    let url = url::Url::parse(value).map_err(|_| {
        usage("--url must be an HTTP(S) endpoint without credentials, query or fragment")
    })?;
    if !matches!(url.scheme(), "http" | "https")
        || url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(usage(
            "--url must be an HTTP(S) endpoint without credentials, query or fragment",
        ));
    }
    Ok(())
}

fn validate_segment(value: &str) -> anyhow::Result<()> {
    if value.is_empty()
        || value == "."
        || value == ".."
        || !value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        return Err(usage(
            "job names and endpoint profile ids must be safe single segments",
        ));
    }
    Ok(())
}

fn pool_size(flag: &str, value: &str) -> anyhow::Result<serde_json::Value> {
    if value == "auto" {
        return Ok(json!("auto"));
    }
    let n = value
        .parse::<u32>()
        .ok()
        .filter(|n| *n > 0)
        .ok_or_else(|| usage(format!("{flag} must be auto or a positive u32")))?;
    Ok(json!(n))
}

/// Stable new-execution authoring, with private environment resolution kept explicit.
fn synthesize(
    flags: &ShortcutFlags,
    dataset: &ResolvedDataset,
    cache: &Path,
    saved_fetch: Option<bool>,
    saved_offline_images: Option<bool>,
) -> anyhow::Result<ResolvedShortcut> {
    synthesize_with_environment(
        flags,
        dataset,
        cache,
        saved_fetch,
        saved_offline_images,
        ShortcutFlags::apply_environment,
    )
}

fn synthesize_with_environment(
    flags: &ShortcutFlags,
    dataset: &ResolvedDataset,
    cache: &Path,
    saved_fetch: Option<bool>,
    saved_offline_images: Option<bool>,
    environment: fn(&ShortcutFlags, &mut EvalRunConfig) -> anyhow::Result<()>,
) -> anyhow::Result<ResolvedShortcut> {
    let (tasks, selected_ordinals) = match &dataset.lock {
        ExecutableDatasetLock::V1(lock) => {
            let selection = select_tasks(flags, lock)?;
            let tasks = selection
                .ordinals()
                .iter()
                .map(|ordinal| lock.members()[*ordinal as usize].name.clone())
                .collect::<Vec<_>>();
            // Names remain the display/filter contract; retain exact ordinals
            // when a positional limit/sample cannot be represented by names.
            let ordinals =
                (lock.select(&tasks, None)? != selection).then(|| selection.ordinals().to_vec());
            (tasks, ordinals)
        }
        ExecutableDatasetLock::V2(lock) => (
            lock.acquired()
                .iter()
                .map(|member| member.name.clone())
                .collect(),
            None,
        ),
    };
    // A provider's verifier never runs in a container third-party CLI code controlled.
    let verify = flags.verify.as_deref().unwrap_or(if flags.is_provider() {
        "fresh"
    } else {
        "authored"
    });
    let sandbox = json!({
        "verify": verify,
        "verifier_egress": flags.verifier_egress.as_deref().unwrap_or("authored"),
        // The lock-bound ledger path is authored only when this run prepares
        // images up front. A per-trial (Harbor-style) run never writes one,
        // and an authored-but-missing ledger would fail resume's ledger read.
        "image_ledger": flags.is_eager_image_run().then(|| {
            cache.join("images").join(dataset.lock.digest_sha256())
                .join("as-published-v1.jsonl")
        }),
        // A lazy run authors no ledger, so the ledger layout cannot record the
        // source cache for resume's rebind; record the effective cache root
        // directly. An eager run's ledger path already encodes it.
        "source_cache": (!flags.is_eager_image_run()).then_some(cache),
        // The offline image posture is recorded explicitly, never inferred:
        // `dataset.fetch` governs source acquisition and defaults to false,
        // so it cannot stand in for the image policy. A fresh run records
        // `--offline`; a resume reproduces the stored field exactly (absence
        // included), or the byte-equal eval.yaml guard would refuse it.
        "offline_images": if saved_fetch.is_some() {
            saved_offline_images
        } else {
            flags.offline.then_some(true)
        },
    });
    let repositories = match &dataset.lock {
        ExecutableDatasetLock::V1(lock) => {
            aiperf_eval::source::mappings(&flags.repository, lock.metadata())?
        }
        ExecutableDatasetLock::V2(lock) => aiperf_eval::source::repository_mappings(
            &flags.repository,
            lock.release()
                .members()
                .iter()
                .filter_map(|member| match &member.source {
                    aiperf_eval::model::wire::dataset::DatasetTaskSource::Git { url, .. } => {
                        Some(url.as_str())
                    }
                    _ => None,
                }),
        )?,
    };
    let repositories: BTreeMap<_, _> = repositories
        .into_iter()
        .map(|(url, path)| Ok((url, std::path::absolute(path)?)))
        .collect::<anyhow::Result<_>>()?;
    if flags.is_oracle() {
        return Ok(ResolvedShortcut::Oracle {
            tasks,
            selected_ordinals,
            repositories,
            sandbox: Box::new(serde_json::from_value(sandbox)?),
            wall_time_seconds: flags.agent_wall_time_seconds,
            timeout_multipliers: flags.timeout_multipliers(),
            environment: Box::new(super::task_environment::OracleEnvironment::parse(
                &flags.agent_env,
                &flags.verifier_env,
                flags.env_file.as_deref(),
            )?),
        });
    }
    let mut run = if flags.is_package_external() {
        if flags.seed.is_some() || flags.timeout_multipliers().is_some() {
            json!({"seed": flags.seed.unwrap_or(0)})
        } else {
            serde_json::Value::Null
        }
    } else {
        json!({
            "repetitions": flags.n_repetitions.unwrap_or(1), "order": "interleaved", "seed": flags.seed.unwrap_or(0),
            "retry": { "max_trials": flags.max_retries.map_or(1, |r| r + 1) },
            "concurrency": { "trials": pool_size("--n-concurrent", flags.n_concurrent.as_deref().unwrap_or("4"))?,
                "verifiers": pool_size("--verifier-concurrency", flags.verifier_concurrency.as_deref().unwrap_or("auto"))?,
                "docker_ops": flags.docker_ops.unwrap_or(8) },
        })
    };
    if let Some(multipliers) = flags.timeout_multipliers() {
        run["timeout_multipliers"] = serde_json::to_value(multipliers)?;
    }
    let profile_id = flags.endpoint_profile.as_deref().unwrap_or("default");
    // A provider agent runs the installed CLI: `agent.kind: external` with
    // `agent.provider`, the endpoint profile carrying its credential (the CLI
    // reads one base URL), and the suite scheduler driving the sweep.
    let agent = if let Some(provider) = flags
        .agent
        .as_deref()
        .filter(|agent| PROVIDERS.contains(agent))
    {
        json!({
            "kind": "external",
            "provider": provider,
            "version": flags.agent_version,
            "limits": { "wall_time_seconds": flags.agent_wall_time_seconds },
        })
    } else if flags.is_package_external() {
        json!({
            "kind": "external",
            "model_binding": std::path::absolute(flags.model_binding.as_ref().context("admitted external binding missing")?)?,
            "limits": { "wall_time_seconds": flags.agent_wall_time_seconds },
        })
    } else {
        json!({
            "kind": "native", "preset": flags.agent.as_deref().unwrap_or("aiperf-shell-v1"),
            "limits": { "model_calls": flags.model_calls, "wall_time_seconds": flags.agent_wall_time_seconds,
                "command_timeout_seconds": flags.command_timeout_seconds,
                "context_tokens": flags.context_tokens, "enable_summarize": flags.enable_summarize,
                "proactive_summarization_threshold": flags.proactive_summarization_threshold,
                "max_parallel_tool_calls": flags.max_parallel_tool_calls },
            "sampling": { "temperature": flags.temperature, "max_output_tokens": flags.max_output_tokens },
        })
    };
    let mut value = json!({
        "schema": "aiperf.eval/1",
        "dataset": { "kind": "harbor", "lock": "dataset.lock.json", "repositories": repositories,
            "fetch": saved_fetch.unwrap_or(!flags.offline), "max_source_bytes": dataset.limits.bytes, "max_source_entries": dataset.limits.entries,
            "visibility": dataset.visibility, "tasks": tasks },
        "endpoint_profiles": { (profile_id): { "type": flags.endpoint_type.as_deref().unwrap_or("chat"), "urls": [flags.url], "model": flags.model,
            "streaming": true, "api_key_env": flags.api_key_env, "auth_type": flags.auth_type,
            "bearer_token_env": flags.bearer_token_env, "path":flags.endpoint_path,
            "headers_env":header_env_map(&flags.header_env)? } },
        "agent": agent,
        "sandbox": sandbox, "run": run,
    });
    if let Some(ordinals) = selected_ordinals {
        value["dataset"]["selected_ordinals"] = serde_json::to_value(ordinals)?;
    }
    // A provider agent's model client runs inside the task container, off the
    // native client raw-capture plane, so no capture section is authored.
    if !flags.is_provider() && !flags.is_package_external() {
        value["capture"] = json!({ "raw": if flags.capture_raw { true } else if flags.no_capture_raw { false } else { RAW_CAPTURE_DEFAULT } });
    }
    let mut config: EvalRunConfig = serde_json::from_value(value)
        .context("synthesized document does not decode as a strict aiperf.eval/1 configuration")?;
    environment(flags, &mut config)?;
    if flags.is_package_external() {
        config
            .validate()
            .or_else(|_| config.validate_terminal_product())
    } else {
        config.validate()
    }
    .map_err(|error| usage(error.to_string()))?;
    let evidence = if flags.is_package_external() {
        "Package external Driver scores use the recorded task policy; absent model observations stay absent and provider qualification is separate."
    } else if flags.is_provider() {
        "Installed CLI provider scores are relative evidence, not Harbor/leaderboard-comparable; installed versions are trial-local provenance."
    } else {
        "Native agent scores are relative evidence, not Harbor/leaderboard-comparable."
    };
    let yaml = format!(
        "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n# SPDX-License-Identifier: Apache-2.0\n# Synthesized by aiperf eval run; immutable dataset lock.\n# {evidence}\n# Executable dataset lock SHA-256: {}\n{}",
        dataset.lock.digest_sha256(),
        serde_yaml::to_string(&config)?
    );
    Ok(ResolvedShortcut::Native {
        config: Box::new(config),
        yaml,
    })
}

fn filter_names(
    flags: &ShortcutFlags,
    dataset_name: &str,
    version: &str,
    all_names: &[String],
) -> anyhow::Result<Vec<String>> {
    let includes = flags
        .include_task_name
        .iter()
        .map(|pattern| fnmatch(pattern))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let excludes = flags
        .exclude_task_name
        .iter()
        .map(|pattern| fnmatch(pattern))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let mut names = all_names
        .iter()
        .filter(|name| includes.is_empty() || includes.iter().any(|pattern| pattern.is_match(name)))
        .cloned()
        .collect::<Vec<_>>();
    if names.is_empty() {
        if let Some(task) = &flags.task {
            return Err(usage(format!(
                "-t {task} runs the Hub task {task} from the dataset of the same coordinate: \
                 {dataset_name}@{version} has no member named exactly {task}; when the task's org \
                 is not a dataset name, select it with -d DATASET -i NAME"
            )));
        }
        let examples = all_names
            .iter()
            .take(2)
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join(", ");
        return Err(usage(format!(
            "no {}@{} task matched -i {} ({} tasks; e.g. {examples}, …)",
            dataset_name,
            version,
            flags.include_task_name.join(","),
            all_names.len()
        )));
    }
    names.retain(|name| !excludes.iter().any(|pattern| pattern.is_match(name)));
    if let Some(count) = flags.n_tasks {
        names.truncate(count);
    }
    if names.is_empty() {
        return Err(usage("no task remains after excludes and limit"));
    }
    if flags
        .sample
        .is_some_and(|count| count == 0 || count > names.len())
    {
        return Err(usage(
            "--sample must be positive and not exceed the filtered task count",
        ));
    }
    Ok(names)
}

fn select_tasks(
    flags: &ShortcutFlags,
    lock: &HarborDatasetLockV1,
) -> anyhow::Result<aiperf_eval::model::wire::import::HarborDatasetSelection> {
    let all_names = lock
        .members()
        .iter()
        .map(|member| member.name.clone())
        .collect::<Vec<_>>();
    let names = filter_names(
        flags,
        lock.metadata().name(),
        lock.metadata().version(),
        &all_names,
    )?;
    // Filtering keeps lock order and name multiplicity. Recover its exact
    // ordinal subsequence before sampling, without a lossy names round trip.
    let mut remaining = names.iter();
    let mut next = remaining.next();
    let mut ordinals = Vec::with_capacity(names.len());
    for member in lock.members() {
        if next.is_some_and(|name| name == &member.name) {
            ordinals.push(member.ordinal);
            next = remaining.next();
        }
    }
    if next.is_some() {
        return Err(usage("filtered tasks are not an ordered lock subset"));
    }
    lock.select_ordinals(&names, &ordinals, flags.sample)
        .map_err(|error| usage(error.to_string()))
}

/// fnmatch name semantics: slash is ordinary, * and ? include it; [!...] is negated.
pub(super) fn fnmatch(pattern: &str) -> anyhow::Result<regex::Regex> {
    let mut expression = String::from("\\A(?:");
    let chars = pattern.chars().collect::<Vec<_>>();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        i += 1;
        match ch {
            '*' => expression.push_str(".*"),
            '?' => expression.push('.'),
            '[' => {
                let mut end = i;
                if chars.get(end) == Some(&'!') {
                    end += 1;
                }
                if chars.get(end) == Some(&']') {
                    end += 1;
                }
                while end < chars.len() && chars[end] != ']' {
                    end += 1;
                }
                if end == chars.len() {
                    // An unmatched opener is literal; the remaining characters
                    // are still processed normally, including a leading '!'.
                    expression.push_str("\\[");
                } else {
                    expression.push_str(&fnmatch_class(&chars[i..end]));
                    i = end + 1;
                }
            }
            _ => expression.push_str(&regex::escape(&ch.to_string())),
        }
    }
    expression.push_str(")\\z");
    regex::RegexBuilder::new(&expression)
        .dot_matches_new_line(true)
        .build()
        .map_err(|_| usage("invalid task-name glob"))
}

fn fnmatch_class(chars: &[char]) -> String {
    let negated = chars.first() == Some(&'!');
    let mut chunks = Vec::<Vec<char>>::new();
    let mut start = 0;
    let mut search = if negated { 2 } else { 1 };
    while let Some(offset) = chars
        .get(search..)
        .and_then(|tail| tail.iter().position(|ch| *ch == '-'))
    {
        let hyphen = search + offset;
        chunks.push(chars[start..hyphen].to_vec());
        start = hyphen + 1;
        search = hyphen + 3;
    }
    if start < chars.len() {
        chunks.push(chars[start..].to_vec());
    } else if let Some(last) = chunks.last_mut() {
        last.push('-');
    }
    // Python fnmatch removes reversed ranges, rather than rejecting the
    // entire pattern: '[z-af]' still includes 'f'.
    for index in (1..chunks.len()).rev() {
        if chunks[index - 1].last() > chunks[index].first() {
            chunks[index - 1].pop();
            let remainder = chunks[index][1..].to_vec();
            chunks[index - 1].extend(remainder);
            chunks.remove(index);
        }
    }
    if negated && let Some(first) = chunks.first_mut() {
        first.remove(0);
    }
    let body = chunks
        .iter()
        .map(|chunk| regex::escape(&chunk.iter().collect::<String>()))
        .collect::<Vec<_>>()
        .join("-");
    if body.is_empty() {
        return if negated {
            ".".to_owned()
        } else {
            "\\b\\B".to_owned()
        };
    }
    format!("[{}{body}]", if negated { "^" } else { "" })
}

/// A pure job location and reuse policy; create-new publication is enforced by the job admission below.
pub(super) struct JobDirectory {
    pub(super) path: PathBuf,
    is_named: bool,
}

impl JobDirectory {
    fn resolve(
        flags: &ShortcutFlags,
        output: Option<&Path>,
        timestamp: &str,
    ) -> anyhow::Result<Self> {
        let path = std::path::absolute(output.map(Path::to_owned).unwrap_or_else(|| {
            flags
                .jobs_dir
                .clone()
                .unwrap_or_else(|| PathBuf::from("jobs"))
                .join(flags.job_name.as_deref().unwrap_or(timestamp))
        }))?;
        if aiperf_core::fsio::path::first_symlink_component(&path).is_some() {
            anyhow::bail!("job output ancestors must not be symlinks");
        }
        Ok(Self {
            path,
            is_named: flags.job_name.is_some(),
        })
    }

    /// A byte-equal explicit name may resume, never -o or implicit timestamps.
    /// The suite's resume still checks the bound plan digest and reacquired inputs.
    pub(super) fn admit(&self, yaml: &[u8], lock_sha256: &str) -> anyhow::Result<bool> {
        let metadata = match std::fs::symlink_metadata(&self.path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(error) => return Err(error.into()),
        };
        if !metadata.is_dir() || metadata.file_type().is_symlink() {
            anyhow::bail!("job directory must be a real directory, never a symlink");
        }
        if !self.is_named {
            anyhow::bail!(
                "output {} already exists; use a new -o path or aiperf eval resume {}",
                self.path.display(),
                self.path.display()
            );
        }
        let stored =
            read_bounded_eval_file(&self.path.join("eval.yaml"), "stored eval configuration")?;
        if stored != yaml {
            let fields = differing_fields(&stored, yaml);
            anyhow::bail!(
                "job directory {} already exists and was created with a different configuration (differs: {}); choose another --job-name, or resume it with aiperf eval resume {}",
                self.path.display(),
                fields.join(", "),
                self.path.display()
            );
        }
        // Bind the *requested* configuration and executable lock to the plan:
        // an edited eval.yaml is not authority to resume a different old plan.
        // The suite runner still applies the journal/plan digest guard.
        let plan = aiperf_eval::runs::scheduler::read_plan(&self.path)?;
        let mut requested: EvalRunConfig = serde_yaml::from_slice(yaml)?;
        requested.validate()?;
        super::run::absolutize_dataset_paths(&mut requested, &self.path)?;
        if plan.lock_sha256 != lock_sha256
            || serde_json::to_value(&requested)? != serde_json::to_value(&plan.config)?
        {
            anyhow::bail!(
                "job directory {} configuration/lock does not match plan.json; use a new --job-name or aiperf eval resume {} without shortcut overrides",
                self.path.display(),
                self.path.display()
            );
        }
        Ok(true)
    }
}

fn differing_fields(stored: &[u8], generated: &[u8]) -> Vec<String> {
    let parse = |bytes| serde_yaml::from_slice::<BTreeMap<String, serde_yaml::Value>>(bytes).ok();
    let (Some(old), Some(new)) = (parse(stored), parse(generated)) else {
        return vec!["eval.yaml".to_owned()];
    };
    let keys: std::collections::BTreeSet<_> = old.keys().chain(new.keys()).collect();
    let fields = keys
        .into_iter()
        .filter(|key| old.get(*key) != new.get(*key))
        .cloned()
        .collect::<Vec<_>>();
    if fields.is_empty() {
        vec!["eval.yaml bytes".to_owned()]
    } else {
        fields
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_eval::model::wire::dataset::{
        DatasetProvenance, DatasetRelease, DatasetReleaseMember, DatasetTaskSource,
    };

    fn root_member(ordinal: u32, url: &str) -> DatasetReleaseMember {
        DatasetReleaseMember {
            ordinal,
            name: format!("root-task-{ordinal}"),
            source: DatasetTaskSource::Git {
                url: url.to_owned(),
                commit: "a".repeat(40),
                path: ".".to_owned(),
            },
            root_filter_name: Some(
                aiperf_eval::model::wire::import::source_name::git_task_cache_name(
                    url,
                    Some(&"a".repeat(40)),
                    ".",
                ),
            ),
        }
    }

    fn two_repository_root_tasks() -> DatasetRelease {
        DatasetRelease::new(
            "root-tasks".to_owned(),
            "1".to_owned(),
            DatasetProvenance::Hub {
                service: "https://example.invalid".to_owned(),
            },
            vec![
                root_member(0, "https://example.invalid/one.git"),
                root_member(1, "https://example.invalid/two.git"),
            ],
            Vec::new(),
            Vec::new(),
        )
        .expect("two root members seal")
    }

    #[test]
    fn root_task_name_filters_select_one_repository() {
        let release = two_repository_root_tasks();
        let first = release.members()[0].filter_name().into_owned();
        let second = release.members()[1].filter_name().into_owned();
        assert_ne!(
            first, second,
            "root tasks in different repositories must not share a filter name"
        );

        let includes = ShortcutFlags {
            include_task_name: vec![first.clone()],
            ..Default::default()
        };
        assert_eq!(
            selection_v2(&includes, &release, &[0, 1])
                .expect("include selects a present root task")
                .ordinals(),
            [0]
        );

        let excludes = ShortcutFlags {
            exclude_task_name: vec![first],
            ..Default::default()
        };
        assert_eq!(
            selection_v2(&excludes, &release, &[0, 1])
                .expect("exclude leaves the other root task")
                .ordinals(),
            [1]
        );
    }
}
