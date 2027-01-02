// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval run <eval.yaml> [-o DIR]`, `aiperf eval resume <DIR>` and
//! `aiperf eval regrade <DIR>`.
//!
//! A single trial — the environment-free instruction dataset or one
//! Harbor lock member under a native aiperf-shell preset with one endpoint profile
//! and no `run:` section — runs on the single-worker driver, unchanged.
//! Everything else with `dataset.kind: harbor` (several members, several
//! endpoint profiles, or a `run:` section) is a suite on the suite scheduler
//! ([`aiperf_eval::runs::scheduler`]): an append-only journal, resume, regrade,
//! retries and pooled admission. One Harbor member under an external agent
//! (`agent.kind: external`) runs on its own single-trial driver
//! ([`aiperf_eval::runs::external_agent::run`]) with its keyless model binding.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Context as _;
use clap::Parser;
use tokio::task::LocalSet;

use aiperf_eval::capture::execution_projection::{
    EvalRunFieldValue, EvalRunPrivateValue, RUN_DIR_TOKEN,
};
use aiperf_eval::capture::run_config::{AgentKind, DatasetConfig, EvalRunConfig};
use aiperf_eval::source::import::HarborAdvisoryEnvironment;
#[cfg(unix)]
use aiperf_eval::source::import::reacquire_dataset_lock;

use aiperf_eval::execution::task::binding::{admit_task, read_keyless_binding};
use aiperf_eval::execution::task::harbor::BoundHarborTask;
use aiperf_eval::execution::task::image::{ImageEmulation, TaskImage};
use aiperf_eval::model::observe::capability::{
    Capability, CapabilityMap, CapabilityStatus, ReasonCode, TypedReason,
};
use aiperf_eval::model::observe::identity::{ObservationEpoch, RunIdentity};
use aiperf_eval::model::observe::reducer::Projector;
use aiperf_eval::model::observe::sink::BoundedObservationQueue;
use aiperf_eval::model::wire::eval_run::request::{
    EVAL_RUN_REQUEST_PROTOCOL_VERSION, EvalRunAuthoredSourceV2, EvalRunFreshIntentV2,
    EvalRunIntentV2, EvalRunOperationV2, EvalRunPresentationV2, EvalRunPrivateFieldV2,
    EvalRunPrivateInputRefV2, EvalRunRequestV2, EvalRunRetainedIntentV2, EvalRunTokenV2,
    EvalRunUiV2,
};
use aiperf_eval::model::wire::eval_run::terminal::{
    EvalRunCompletionKindV2, EvalRunFailureClassV2, EvalRunTerminalCompletedV2,
    EvalRunTerminalFailureV2, EvalRunTerminalV2,
};
use aiperf_eval::model::wire::journal::EvalJournalEvent;
use aiperf_eval::model::wire::package::KeylessExternalDriverEndpoint;
use aiperf_eval::model::wire::policy::PhaseNetwork;
use aiperf_eval::model::wire::trial::identity::RepetitionKey;
use aiperf_eval::model::wire::trial::identity::TrialKey;
use aiperf_eval::runs::journal::EvalJournalRecord;
use aiperf_eval::runs::scheduler::live::{
    EvalRunLive, ModelCallObservation, TrialBudgetObservation,
};
use aiperf_eval::runs::scheduler::progress::EvalRunProgress;
use aiperf_eval::runs::scheduler::{EvalRunOutcome, EvalRunServices};
use aiperf_eval::runs::trial::LocalProvider;

use aiperf_core::config::model::runtime::UiType;

use super::presenter::Presentation;
use super::{harbor_style, read_bounded_eval_file};
use crate::common::web_bind::WebBind;

/// Run one strict `aiperf.eval/1` or `aiperf.eval/2` document.
#[derive(Debug, Parser)]
#[command(
    name = "run",
    about = "Run an evaluation from a configuration document or shortcut flags",
    long_about = "Run an aiperf.eval/1 or aiperf.eval/2 evaluation: an instruction task, a local/Git package or Harbor lock member, or a journaled native Harbor eval run. Task sandboxes use Docker by default; v2 documents may explicitly select native Kubernetes pods.\n\nEndpoint profile ids are user-chosen labels printed in shareable report and comparison output: do not put secrets or hostnames in a profile id.",
    disable_help_subcommand = true,
    after_help = "Examples:\n  Run SWE-bench Verified with an OpenAI-compatible model (Linux + Docker):\n    aiperf eval run -d swebench-verified -m MODEL --url URL --api-key-env OPENAI_API_KEY\n  Export OPENAI_API_KEY in your shell first; replace MODEL and URL with your model id and endpoint.\n  To select tasks, append --include-task-name 'TASK_GLOB' (repeat for more patterns).\n\n  Run a YAML configuration instead:\n    aiperf eval run eval.yaml -o eval-run\n  CONFIG and shortcut flags cannot be combined.\n\n  Explicit reference-solution evaluation (also the default without -a or -m):\n    aiperf eval run -d swebench-verified -a oracle\n  Prepare sources and Docker images without running trials:\n    aiperf eval run -d swebench-verified --prepare-only\n\n  -o/--output creates a fresh directory. An identical --job-name may resume its existing job.\n  Shortcuts and documents default to authored Harbor shared/separate verification; --verify in_place|fresh overrides.\n  --print-config emits YAML, not a self-contained prepared dataset bundle."
)]
pub(super) struct EvalRunFlags {
    /// The strict v1 or v2 run configuration. Relative `dataset.lock` and
    /// `dataset.repositories` paths resolve against this file's directory.
    #[arg(help_heading = "Input mode")]
    config: Option<PathBuf>,
    /// Alias of positional CONFIG; never merged with shortcut flags.
    #[arg(
        short = 'c',
        long = "config",
        conflicts_with = "config",
        help_heading = "Input mode"
    )]
    config_option: Option<PathBuf>,
    /// Exact output directory, created fresh; document default eval-run.
    #[arg(short = 'o', long, help_heading = "Output and lifecycle")]
    output: Option<PathBuf>,
    #[command(flatten)]
    presentation: PresentationFlags,
    #[command(flatten)]
    pub(super) shortcut: harbor_style::ShortcutFlags,
}

/// Live presentation, shared by `eval run` (CONFIG and shortcut modes),
/// `eval resume`, and `eval regrade`; the same `--ui` modes as `aiperf
/// profile`.
#[derive(Debug, clap::Args)]
pub(super) struct PresentationFlags {
    /// Show only the final summary (the same as `--ui none`).
    #[arg(
        short = 'q',
        long,
        conflicts_with = "ui",
        help_heading = "Presentation"
    )]
    quiet: bool,
    /// UI mode: dashboard (a full-screen eval run dashboard on a TTY, falling
    /// back to simple otherwise), simple (progress lines), or none; default
    /// dashboard on a TTY, simple otherwise.
    #[arg(long = "ui", visible_alias = "ui-type", value_name = "UI", value_parser = parse_ui, help_heading = "Presentation")]
    ui: Option<UiType>,
    /// Serve a read-only local web view of an eval run, logging its URL on
    /// stderr (a console log line, so the log level can filter it). Composes with --ui: the viewer never affects execution,
    /// and closing the tab never cancels the run. Multi-trial eval runs and
    /// single-trial terminal (externally driven) runs attach live; every
    /// other single-trial route refuses --web (the ordinary external and
    /// native direct routes have no live adapter, and the retained
    /// re-emission/regrade fast paths execute no run). The viewer serves
    /// until the run completes; reopen a finished run with
    /// `aiperf eval view RUN_DIR`.
    #[arg(long, help_heading = "Presentation")]
    web: bool,
    /// Host the `--web` viewer binds; loopback by default. Any other host
    /// exposes the run's evidence on that interface — the viewer has no TLS,
    /// authentication, or tenant isolation. A wildcard address (0.0.0.0)
    /// answers on every interface: the viewer then admits any literal address
    /// as its Host, never a name.
    #[arg(
        long = "web-host",
        value_name = "HOST",
        default_value = crate::common::web_bind::DEFAULT_HOST,
        requires = "web",
        help_heading = "Presentation"
    )]
    web_host: String,
    /// Port the `--web` viewer binds; 0 (the default) asks the OS for an
    /// ephemeral port. A port already in use refuses the run.
    #[arg(
        long = "web-port",
        value_name = "PORT",
        default_value_t = 0,
        requires = "web",
        help_heading = "Presentation"
    )]
    web_port: u16,
}

/// `--ui` values, spelled as for `aiperf profile`.
fn parse_ui(value: &str) -> Result<UiType, String> {
    match value {
        "dashboard" => Ok(UiType::Dashboard),
        "simple" => Ok(UiType::Simple),
        "none" => Ok(UiType::None),
        _ => Err("must be one of: dashboard, simple, none".to_owned()),
    }
}

impl PresentationFlags {
    /// The resolved presentation (`-q` selects none).
    pub(super) fn presentation(&self) -> Presentation {
        if self.quiet {
            Presentation {
                ui: UiType::None,
                is_explicit: true,
            }
        } else {
            Presentation::resolve(self.ui)
        }
    }

    /// Where the `--web` viewer binds, or `None` when `--web` was not asked
    /// for. The bind travels with the request so a later stage cannot attach a
    /// viewer somewhere the operator did not choose.
    pub(super) fn web(&self) -> Option<WebBind> {
        self.web.then(|| WebBind {
            host: self.web_host.clone(),
            port: self.web_port,
        })
    }
}

/// The dashboard inputs for an existing eval run directory.
fn eval_run_dashboard(run_dir: &Path, config: &EvalRunConfig) -> super::presenter::DashboardInputs {
    super::presenter::DashboardInputs {
        subtitle: dashboard_subtitle(run_dir, config.endpoint_profiles.keys()),
        screenshot_dir: screenshot_dir(run_dir),
        eval_run_id: eval_run_id(run_dir),
    }
}

/// Continue an interrupted eval run.
#[derive(Debug, Parser)]
#[command(
    name = "resume",
    about = "Resume an interrupted eval run from its journal",
    long_about = "Resume an interrupted eval run from its journal: finished trials are kept, fresh-verification trials with frozen patches rerun Verify only, and the rest rerun as new trials",
    after_help = "Example: aiperf eval resume jobs/my-run\nThis resumes the eval run journal, not an agent conversation. Source acquisition uses the recorded configuration; shortcut-only --offline/--cache-dir acquisition controls are not accepted here.",
    disable_help_subcommand = true
)]
struct EvalResumeFlags {
    /// The eval run directory (`plan.json` + `journal.jsonl`).
    run_dir: PathBuf,
    #[command(flatten)]
    presentation: PresentationFlags,
}

/// Re-verify a closed eval run's sealed grading inputs.
#[derive(Debug, Parser)]
#[command(
    name = "regrade",
    about = "Regrade retained inputs without rerunning agents",
    long_about = "Verify an eval run's retained artifacts or explicit Fresh patches, or a terminal Separate run's authenticated captures, in new task environments. Terminal passes use fresh verifier private inputs and separate verification generations; original results stay unchanged",
    after_help = "Example: aiperf eval regrade jobs/my-run\nShared/in_place eval runs replay declared artifacts, not their old live environment; their grade can differ. Continue an interrupted eval regrade with this command, not resume. Unclosed terminal passes require provider-custody reconciliation before another pass; automatic reconciliation is not yet implemented. The agent never reruns.",
    disable_help_subcommand = true
)]
struct EvalRegradeFlags {
    /// The eval run directory (`plan.json` + `journal.jsonl`).
    run_dir: PathBuf,
    #[command(flatten)]
    presentation: PresentationFlags,
}

/// Clean up retained direct-run task custody without rerunning or grading a task.
#[derive(Debug, Parser)]
#[command(
    name = "cleanup",
    about = "Reconcile retained native Kubernetes task custody after a direct-run crash",
    long_about = "Reconcile retained custody after a direct native Kubernetes eval crash, using the original config and existing output; never reruns the task or model and never force-removes a finalizer",
    after_help = "Example: aiperf eval cleanup eval.yaml -o jobs/my-direct-run\nRuns recover through aiperf eval resume. Unresolved exact custody is retained and reported as an error; retry cleanup after restoring the original context/namespace.",
    disable_help_subcommand = true
)]
struct EvalCleanupFlags {
    /// Original run config, unchanged; relative paths resolve against its directory.
    config: PathBuf,
    /// Original existing output directory; never created by cleanup.
    #[arg(short = 'o', long, required = true)]
    output: PathBuf,
}

/// The `eval cleanup` clap command for shell-completion generation.
pub(super) fn cleanup_command() -> clap::Command {
    <EvalCleanupFlags as clap::CommandFactory>::command()
}

/// Reconcile retained single-task custody using the source's existing recovery owner.
pub(super) fn cleanup(args: &[String]) -> anyhow::Result<i32> {
    let flags = match EvalCleanupFlags::try_parse_from(crate::common::clap_output::invocation_argv(
        "aiperf eval cleanup",
        args,
    )) {
        Ok(flags) => flags,
        Err(error) => return Ok(crate::common::clap_output::clap_outcome(error)),
    };
    let bytes = read_bounded_eval_file(&flags.config, "eval cleanup original configuration")?;
    let mut config: EvalRunConfig = serde_yaml::from_slice(&bytes)?;
    config.validate()?;
    let base = flags
        .config
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    absolutize_dataset_paths(&mut config, base)?;
    // Provider construction reads only explicit cluster configuration, never
    // endpoint/model credentials. Recovery validates the protected plan before
    // initialize_run can perform any cluster effect.
    let provider = task_provider(&config)?;
    let _owner = super::shutdown::own_shutdown();
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    block_on_local(super::shutdown::drain_on_shutdown(
        aiperf_eval::runs::run::cleanup::cleanup_task_custody(&config, &flags.output, &provider),
        &cancellation,
    ))??;
    aiperf_core::terminal::output::emit(
        "{\"schema_version\":\"aiperf.eval.cleanup/1\",\"custody\":\"resolved\"}\n",
    )?;
    Ok(0)
}

/// The exit code for a trial whose stage failed on infrastructure, or a
/// suite with a trial that did not reach a non-infrastructure terminal (the
/// run directory still holds every trial's evidence).
pub(super) const EXIT_INFRASTRUCTURE: i32 = 3;
/// The exit code for a harness fault (the harness, not the trial, broke).
pub(super) const EXIT_HARNESS_FAULT: i32 = 2;

/// The CLI fake e2e's fault script (a JSON `FakeScript` document path):
/// selects the in-memory container provider instead of the Docker daemon.
/// Present only in builds with the `fake-container-runtime` feature.
#[cfg(feature = "fake-container-runtime")]
const FAKE_RUNTIME_ENV: &str = "AIPERF_EVAL_FAKE_CONTAINER_RUNTIME";

/// The `eval run` clap command for shell-completion generation.
pub(super) fn cli_command() -> clap::Command {
    <EvalRunFlags as clap::CommandFactory>::command()
}

/// The `eval resume` clap command for shell-completion generation.
pub(super) fn resume_command() -> clap::Command {
    <EvalResumeFlags as clap::CommandFactory>::command()
}

/// The `eval regrade` clap command for shell-completion generation.
pub(super) fn regrade_command() -> clap::Command {
    <EvalRegradeFlags as clap::CommandFactory>::command()
}

/// Dispatch the `eval run` subcommand.
pub fn run(args: &[String]) -> anyhow::Result<i32> {
    let result = log_failure("eval run", run_admitted(args));
    match result {
        Err(error) if error.downcast_ref::<harbor_style::Refusal>().is_some() => {
            let code = error
                .downcast_ref::<harbor_style::Refusal>()
                .map_or(2, |error| error.code);
            // The code is the refusal's own classified code, decided before
            // this report: a stderr write that cannot be delivered must not
            // replace it with the runtime-failure 1.
            let _ = aiperf_core::terminal::output::emit_err(&format!("aiperf: {error}\n"));
            Ok(code)
        }
        result => result,
    }
}

/// Records why a run stopped in the run log, file-only (`main` prints the
/// error). Before the run directory exists the line waits in the pending
/// buffer and is discarded with it, so a run that never created one leaves no
/// log.
fn log_failure(command: &str, result: anyhow::Result<i32>) -> anyhow::Result<i32> {
    if let Err(error) = &result {
        tracing::error!(
            target: aiperf_core::config::logging::FILE_ONLY_TARGET,
            error = %format_args!("{error:#}"),
            "{command} failed"
        );
    }
    result
}

fn run_admitted(args: &[String]) -> anyhow::Result<i32> {
    use clap::{CommandFactory, FromArgMatches};
    harbor_style::refuse_unsupported(args)?;
    let matches = match EvalRunFlags::command().try_get_matches_from(
        crate::common::clap_output::invocation_argv("aiperf eval run", args),
    ) {
        Ok(matches) => matches,
        Err(error) => return Ok(crate::common::clap_output::clap_outcome(error)),
    };
    let flags = EvalRunFlags::from_arg_matches(&matches)?;
    let config_path = flags.config.as_ref().or(flags.config_option.as_ref());
    if let Some(config_path) = config_path {
        if matches.get_many::<clap::Id>("shortcut").is_some_and(|ids| {
            ids.into_iter().any(|id| {
                !matches!(
                    id.as_str(),
                    "agent_env"
                        | "verifier_env"
                        | "env_file"
                        | "upload"
                        | "upload_org"
                        | "upload_public"
                        | "upload_private"
                )
            })
        }) {
            return Err(harbor_style::Refusal::usage(harbor_style::E_MODE));
        }
        // The document path composes `--upload` exactly like the shortcut:
        // same pre-run preflight, same end-of-run per-profile sweep.
        let upload = harbor_style::upload_request(&flags.shortcut);
        if let Some(request) = &upload {
            super::summary::upload_preflight(request)?;
        }
        return run_document(
            config_path,
            flags.output.as_deref().unwrap_or(Path::new("eval-run")),
            flags.presentation.presentation(),
            flags.presentation.web(),
            &flags.shortcut,
            upload,
            |config, _, _| task_provider(config),
        );
    }
    let web = flags.presentation.web();
    harbor_style::dispatch(
        &flags.shortcut,
        flags.presentation.presentation(),
        // The stage closure below attaches the same bind, so the request is
        // cloned rather than moved into the dispatcher.
        web.clone(),
        flags.output.as_deref(),
        &harbor_style::LocalResolver,
        |prepared, presenter| {
            #[cfg(unix)]
            return super::shortcut_pipeline::run(prepared, presenter, web);
            #[cfg(not(unix))]
            {
                let _ = (prepared, presenter, web);
                anyhow::bail!("Harbor shortcut execution requires a Unix host (Linux or macOS)")
            }
        },
    )
}

/// The expanded member count of one authored Harbor selection, from the
/// bounded lock read.
///
/// This is a **non-authoritative classification**: it reads the lock only to
/// choose which route a document is handed to, grants no source admission, no
/// member binding and no lease, and the engine child repeats the membership
/// resolution under its own acquisition before relying on it. It exists because
/// the parent must not acquire merely to choose the route — acquiring here and
/// then handing the same work to the child would duplicate exactly the effects
/// the split keeps in one owner.
fn selected_harbor_membership_count(
    path: &Path,
    tasks: &[String],
    selected_ordinals: Option<&[u32]>,
) -> anyhow::Result<usize> {
    use aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock;
    let bytes = aiperf_eval::source::read_bounded_lock(path, u64::MAX)?;
    Ok(match ExecutableDatasetLock::from_json_bytes(&bytes)? {
        ExecutableDatasetLock::V1(lock) => match selected_ordinals {
            Some(ordinals) => lock.select_ordinals(tasks, ordinals, None)?,
            None => lock.select(tasks, None)?,
        }
        .ordinals()
        .len(),
        // V2 selection is pinned at acquisition; the binder validates the
        // authored name/ordinal binding before constructing execution state.
        ExecutableDatasetLock::V2(lock) => lock.selection().ordinals().len(),
    })
}

/// Whether one authored document's selection expands past a single pinned
/// member, from the bounded lock read.
///
/// Only a Harbor dataset can expand: a local, Git or instruction document
/// acquires exactly one task by construction, and an Open Lab dataset is
/// already a suite by its authored shape. A dataset whose classification cannot
/// be made is **not** treated as expanding, so the caller keeps the existing
/// in-process route rather than inventing a new refusal from a failed
/// classification.
///
/// A **terminal product** document is excluded too, and for a different reason:
/// its route is the single-trial Driver, which refuses a selection past one
/// member with its own named refusal ("terminal Driver requires exactly one
/// acquired member"). It never becomes a suite, so classifying it as expanding
/// would replace that refusal with a suite route the author never selected.
fn harbor_selection_expands(config: &EvalRunConfig, base: &Path) -> bool {
    if config.validate_terminal_product().is_ok() {
        return false;
    }
    let DatasetConfig::Harbor {
        lock,
        tasks,
        selected_ordinals,
        ..
    } = &config.dataset
    else {
        return false;
    };
    selected_harbor_membership_count(&base.join(lock), tasks, selected_ordinals.as_deref())
        .is_ok_and(|count| count > 1)
}

pub(super) enum AcquiredDocumentInput {
    Local(Box<aiperf_eval::source::import::ImportedTask>),
    #[cfg(unix)]
    Harbor(Box<super::shortcut_sources::AcquiredHarborMembers>),
}
impl AcquiredDocumentInput {
    pub(super) fn has_terminal(&self) -> bool {
        match self {
            Self::Local(imported) => imported.package.native_graph().is_some_and(|package| {
                package.profile()
                    == aiperf_eval::model::wire::package::NativeGraphProfile::ExternallyDriven
            }),
            #[cfg(unix)]
            Self::Harbor(acquired) => acquired.has_terminal(),
        }
    }
    /// The expanded member count of this acquired selection.
    ///
    /// The engine child resolves the route from this too: one authored name can
    /// select several pinned members, which turns an authored single-trial
    /// document into a suite.
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Local(_) => 1,
            #[cfg(unix)]
            Self::Harbor(acquired) => acquired.len(),
        }
    }
    fn into_local(self) -> anyhow::Result<aiperf_eval::source::import::ImportedTask> {
        match self {
            Self::Local(imported) => Ok(*imported),
            #[cfg(unix)]
            Self::Harbor(_) => anyhow::bail!("retained source is not a local/Git import"),
        }
    }
    #[cfg(unix)]
    pub(super) fn into_harbor(
        self,
    ) -> anyhow::Result<super::shortcut_sources::AcquiredHarborMembers> {
        match self {
            Self::Harbor(members) => Ok(*members),
            _ => anyhow::bail!("retained source is not a Harbor selection"),
        }
    }
    #[cfg(unix)]
    fn into_terminal(self) -> anyhow::Result<super::shortcut_sources::AcquiredTerminalInput> {
        if self.len() != 1 {
            anyhow::bail!("terminal Driver requires exactly one acquired member");
        }
        match self {
            Self::Local(imported) => {
                let source =
                    aiperf_eval::execution::task::source_identity::TaskSourceIdentity::from_package(
                        &imported,
                        imported.task.id.as_str(),
                    );
                Ok(super::shortcut_sources::AcquiredTerminalInput {
                    imported: *imported,
                    source,
                    files: std::collections::BTreeMap::new(),
                    dataset_lock_json: None,
                })
            }
            Self::Harbor(acquired) => acquired.into_terminal(),
        }
    }
}

pub(super) fn acquire_document_input(
    config: &EvalRunConfig,
    base: &Path,
) -> anyhow::Result<Option<AcquiredDocumentInput>> {
    match &config.dataset {
        DatasetConfig::Local { .. } | DatasetConfig::Git { .. } => Ok(Some(
            AcquiredDocumentInput::Local(Box::new(acquire_local_task(config, base)?)),
        )),
        #[cfg(unix)]
        DatasetConfig::Harbor { .. } => Ok(Some(AcquiredDocumentInput::Harbor(Box::new(
            acquire_harbor_members(config, base, None)?,
        )))),
        #[cfg(not(unix))]
        DatasetConfig::Harbor { .. } => {
            anyhow::bail!("Harbor source acquisition requires Unix no-follow admission")
        }
        _ => Ok(None),
    }
}

#[cfg(unix)]
struct TerminalDocumentAuthoring {
    configuration: Vec<u8>,
    request_source: Vec<u8>,
}

#[cfg(unix)]
// The terminal execution route's inputs stay separate parameters (the
// document/shortcut/package call sites each assemble them differently); the
// --web presentation request rides along as the eighth.
#[allow(clippy::too_many_arguments)]
fn run_terminal_document(
    authoring: TerminalDocumentAuthoring,
    config: &EvalRunConfig,
    base: &Path,
    output: &Path,
    acquired: AcquiredDocumentInput,
    endpoint: Option<KeylessExternalDriverEndpoint>,
    create_terminal_provider: impl FnOnce(
        &EvalRunConfig,
        &aiperf_eval::runs::external_agent::product::TerminalTaskInputs,
        aiperf_eval::execution::contracts::resolved_trial::EvalRunId,
    ) -> anyhow::Result<LocalProvider>,
    web: Option<WebBind>,
) -> anyhow::Result<i32> {
    config.validate_terminal_product()?;
    let input = acquired.into_terminal()?;
    let files = aiperf_eval::runs::run_plan::terminal_inputs::TerminalInputFiles::new(
        authoring.configuration,
        input.dataset_lock_json,
        None,
    )
    .with_request_source(authoring.request_source)
    .with_source(&input.imported)?;
    let files = if files.identity().dataset_lock_json.is_some() {
        files.with_dataset_files(&input.files)?
    } else {
        anyhow::ensure!(
            input.files.is_empty(),
            "shared context has no original dataset lock"
        );
        files
    };
    let endpoint = endpoint.context("terminal Driver requires a keyless binding")?;
    let prepared_images = config
        .sandbox
        .as_ref()
        .and_then(|sandbox| sandbox.image_ledger.as_ref())
        .map(|path| {
            let ledger = aiperf_eval::runs::trial::images::ledger::ImageLedger::read(
                &base.join(path),
                false,
            )?;
            let verifier = aiperf_eval::execution::task::selection::separate_verifier_metadata(
                &input.imported.package,
            )?;
            aiperf_eval::runs::trial::images::select_prepared_images(
                input.source.clone(),
                verifier,
                &ledger,
                None,
            )
            .map_err(anyhow::Error::from)
        })
        .transpose()?;
    let inputs = aiperf_eval::runs::external_agent::product::TerminalTaskInputs {
        imported: input.imported,
        source: input.source,
        prepared_images,
    };
    run_terminal_inputs(
        config,
        output,
        inputs,
        endpoint,
        Some(files),
        |name| std::env::var(name).ok(),
        create_terminal_provider,
        web,
    )
}

#[cfg(all(test, unix))]
type TerminalPublicationTestHook =
    Box<dyn FnOnce(&aiperf_core::clock::cancellation::RunCancellation)>;
#[cfg(all(test, unix))]
std::thread_local! {
    static TERMINAL_PUBLICATION_TEST_HOOK: std::cell::RefCell<Option<TerminalPublicationTestHook>> = const { std::cell::RefCell::new(None) };
}

/// Executes original loaded terminal inputs without reopening source, binding or ledger paths.
///
/// `web` is the `--web` presentation request: the single-trial live
/// observation arm ([`super::web::TerminalLiveAttachment`]) attaches after
/// the protected publication and before any execution effect, the terminal
/// driver reports its actual lifecycle through it, and the run's committed
/// terminal projects from the validated closure at run end. Observation is a
/// passive side-channel: it never changes scheduling, scoring, stdout
/// artifacts, or exit codes, and closing the tab never cancels the run.
#[cfg(unix)]
// The terminal execution inputs stay separate parameters (see
// run_terminal_document); the --web presentation request is the eighth.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_terminal_inputs(
    config: &EvalRunConfig,
    output: &Path,
    inputs: aiperf_eval::runs::external_agent::product::TerminalTaskInputs,
    endpoint: KeylessExternalDriverEndpoint,
    input_files: Option<aiperf_eval::runs::run_plan::terminal_inputs::TerminalInputFiles>,
    lookup: impl FnMut(&str) -> Option<String>,
    create_terminal_provider: impl FnOnce(
        &EvalRunConfig,
        &aiperf_eval::runs::external_agent::product::TerminalTaskInputs,
        aiperf_eval::execution::contracts::resolved_trial::EvalRunId,
    ) -> anyhow::Result<LocalProvider>,
    web: Option<WebBind>,
) -> anyhow::Result<i32> {
    let nonce = aiperf_eval::runs::run_plan::mint_terminal_run_nonce()?;
    let provider = create_terminal_provider(config, &inputs, nonce.namespace())?;
    let prepared = aiperf_eval::runs::external_agent::product::prepare_terminal_run(
        config,
        inputs,
        provider.ordinary_runtime_facts()?,
        endpoint,
        nonce.namespace(),
        lookup,
    )?;
    let (environment, runtime_disclosure, image_observations) = terminal_summary_inputs(&prepared)?;
    let public = matches!(
        &config.dataset,
        DatasetConfig::Harbor {
            visibility: aiperf_eval::capture::run_config::DatasetVisibility::Public,
            ..
        }
    );
    let owner = publish_terminal_document(
        &prepared,
        output,
        public,
        input_files.as_ref().map(|files| files.identity().clone()),
    )?;
    let associated = prepared.publish_terminal_association(nonce, &owner)?;
    if let Some(files) = input_files {
        files.publish(&owner)?;
    }
    // The live single-trial observation arm attaches AFTER the protected
    // publication (the run root and its plan exist; the owner's custody backs
    // the run-end closure read-back) and BEFORE any execution effect; an
    // attach failure refuses the run here rather than executing viewer-less.
    let web = match web {
        Some(bind) => Some(super::web::TerminalLiveAttachment::attach(
            bind,
            &owner,
            &associated.association().trial_key,
        )?),
        None => None,
    };
    let observer = web
        .as_ref()
        .map(super::web::TerminalLiveAttachment::observer);
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    let _shutdown = super::shutdown::own_shutdown();
    let result = block_on_terminal(&provider, |clock| async {
        super::shutdown::drain_on_shutdown(
            associated.execute(&provider, clock, &cancellation, observer.as_deref()),
            &cancellation,
        )
        .await
    })??;
    // The run's committed terminal facts project from the validated closure
    // AFTER execution and BEFORE the viewer's shutdown at this scope's end
    // (the server's final drain delivers them); the summary and exit
    // composition below are unchanged by observation.
    if let Some(attachment) = &web {
        attachment.finish(&owner);
    }
    #[cfg(test)]
    TERMINAL_PUBLICATION_TEST_HOOK.with(|slot| {
        let after_publication = slot.borrow_mut().take();
        if let Some(after_publication) = after_publication {
            after_publication(&cancellation);
        }
    });
    let summary = &result.summary;
    let mut document = external_summary_document(summary, environment)?;
    document["terminal_runtime"] = runtime_disclosure;
    document["prepared_image_observations"] = image_observations;
    if let Some(wall_time_ns) = summary.external_wall_time_ns {
        document["external_wall_time_ns"] = wall_time_ns.into();
    }
    finish_terminal_summary(result, document)
}

/// Drive terminal execution and retained verification on the matching reactor.
/// Fake unit tests use Tokio's paused timeline: idle advancement keeps sleeps
/// and deadline enforcement live without waiting for elapsed host time. Real
/// providers and every non-test build keep the ordinary reactor and RealClock.
#[cfg(unix)]
pub(in crate::eval) fn block_on_terminal<F: std::future::Future>(
    _provider: &LocalProvider,
    run: impl FnOnce(std::rc::Rc<dyn aiperf_core::clock::Clock>) -> F,
) -> anyhow::Result<F::Output> {
    let mut builder = tokio::runtime::Builder::new_current_thread();
    builder.enable_all();
    #[cfg(test)]
    if matches!(_provider, LocalProvider::Fake(_)) {
        builder.start_paused(true);
    }
    let runtime = builder.build()?;
    Ok(LocalSet::new().block_on(&runtime, async {
        let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
            aiperf_core::clock::RealClock::new();
        #[cfg(test)]
        let clock = if matches!(_provider, LocalProvider::Fake(_)) {
            crate::paused_clock::PausedClock::new() as std::rc::Rc<dyn aiperf_core::clock::Clock>
        } else {
            clock
        };
        // Keep the large terminal orchestration future out of the wrapper's
        // test future; isolated libtest children use the stock harness stack.
        #[cfg(test)]
        {
            Box::pin(run(clock)).await
        }
        #[cfg(not(test))]
        {
            run(clock).await
        }
    }))
}

#[cfg(unix)]
fn publish_terminal_document(
    prepared: &aiperf_eval::runs::external_agent::product::PreparedTerminalRun,
    output: &Path,
    public: bool,
    input_archive: Option<aiperf_eval::runs::run_plan::terminal_inputs::TerminalInputIdentity>,
) -> anyhow::Result<aiperf_eval::runs::run_plan::ownership::DirectRunOwner> {
    aiperf_eval::runs::run_plan::create_run_root(output)?;
    prepared.write_terminal_plan(output, public, input_archive)?;
    aiperf_eval::runs::run_plan::ownership::DirectRunOwner::acquire(output)
}

/// Original recorded image facts are not fresh inspection or provider qualification.
#[cfg(unix)]
fn terminal_summary_inputs(
    prepared: &aiperf_eval::runs::external_agent::product::PreparedTerminalRun,
) -> anyhow::Result<(
    Option<serde_json::Value>,
    serde_json::Value,
    serde_json::Value,
)> {
    terminal_summary_fields(
        prepared.trial().package(),
        prepared.policy(),
        prepared.runtime(),
        prepared.prepared_images().map(|images| images.entry()),
    )
}

#[cfg(unix)]
pub(super) fn terminal_summary_fields(
    package: &aiperf_eval::source::import::HarborTaskPackage,
    policy: &aiperf_eval::execution::contracts::terminal_identity::policy::TerminalPolicyV1,
    runtime: &aiperf_eval::execution::contracts::terminal_identity::TerminalRuntimeV1,
    entry: Option<&aiperf_eval::runs::trial::images::ledger::ImageLedgerEntry>,
) -> anyhow::Result<(
    Option<serde_json::Value>,
    serde_json::Value,
    serde_json::Value,
)> {
    use aiperf_eval::model::wire::policy::DisclosedNetwork;
    let network = |value| match value {
        DisclosedNetwork::Public => PhaseNetwork::Public,
        DisclosedNetwork::NoNetwork => PhaseNetwork::NoNetwork,
    };
    let agent_network = network(policy.fields().agent_network);
    let verifier_network = network(policy.fields().verifier_network);
    let advisory = package
        .provenance()
        .map(|source| source.advisory_environment)
        .unwrap_or_default();
    let verifier_storage_mb = package.execution_plan().verifier().storage_mb();
    let mut label = environment_label(
        &advisory,
        agent_network,
        verifier_network,
        entry.and_then(|image| image.emulation.clone()),
    );
    augment_verifier_environment(
        &mut label,
        agent_network,
        verifier_network,
        verifier_storage_mb,
        entry
            .and_then(|image| image.verifier.as_ref())
            .and_then(|image| image.emulation.clone()),
    )?;
    warn_environment_requests(
        &advisory,
        verifier_storage_mb,
        agent_network,
        verifier_network,
    );
    let observations = match entry {
        Some(image) => serde_json::json!({
            "status": "recorded_prepared_images",
            "agent": { "os": image.os, "architecture": image.architecture, "uv": image.uv, "emulation": image.emulation },
            "verifier": image.verifier.as_ref().map(|image| serde_json::json!({ "os": image.os, "architecture": image.architecture, "uv": image.uv, "emulation": image.emulation })),
        }),
        None => serde_json::json!({ "status": "unrecorded" }),
    };
    Ok((label, serde_json::to_value(runtime)?, observations))
}

fn run_document(
    config_path: &Path,
    output: &Path,
    presentation: Presentation,
    web: Option<WebBind>,
    flags: &harbor_style::ShortcutFlags,
    upload: Option<harbor_style::UploadRequest>,
    create_terminal_provider: impl FnOnce(
        &EvalRunConfig,
        &aiperf_eval::runs::external_agent::product::TerminalTaskInputs,
        aiperf_eval::execution::contracts::resolved_trial::EvalRunId,
    ) -> anyhow::Result<LocalProvider>,
) -> anyhow::Result<i32> {
    #[cfg(not(unix))]
    let _ = create_terminal_provider;
    let bytes = read_bounded_eval_file(config_path, "eval run configuration")?;
    let mut config: EvalRunConfig = serde_yaml::from_slice(&bytes).context(
        "expected a strict aiperf.eval/1 or aiperf.eval/2 document (Harbor JobConfig YAML is not accepted)",
    )?;
    flags.apply_environment(&mut config)?;
    if let Err(ordinary) = config.validate() {
        config.validate_terminal_product().map_err(|_| ordinary)?;
    }
    // A disabled provider is refused before suite routing or source acquisition
    // can report a provider-specific admission error instead.
    #[cfg(not(feature = "eval-kubernetes"))]
    if super::runtime_selection::is_kubernetes(&config) {
        anyhow::bail!(super::runtime_selection::KUBERNETES_FEATURE_DISABLED);
    }
    crate::logging::set_log_file_when_run_dir_created();
    tracing::info!(config = %config_path.display(), output = %output.display(), "eval run starting");
    let base = config_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_owned();
    absolutize_dataset_paths(&mut config, &base)?;
    let endpoint = if config.agent.kind == AgentKind::External {
        external_endpoint(&config, &base)?
    } else {
        None
    };
    // An authored suite selection already determines the suite route, so the
    // parent must not acquire to confirm it: acquisition, member binding and
    // planning are the engine child's, and a parent that acquired here would
    // duplicate exactly the effects the split exists to keep in one owner.
    //
    // A fresh terminal-product document is excluded: it keeps the
    // single-trial Driver route below, whose engine composition is not
    // behind the eval process boundary, and its terminal timing/seed `run:`
    // section is not scheduler admission. `is_suite` is shape-based, so the
    // terminal-product exclusion `harbor_selection_expands` applies to the
    // expanding-selection classification below is stated here first.
    //
    // This guard is a shape-based approximation, not an exact partition.
    // `validate_terminal_product` counts authored task names when no explicit
    // ordinals are given and does not resolve lock expansion, so a name filter
    // that a lock expands to several members can satisfy both predicates and
    // fall through to the terminal route. That case is refused rather than
    // truncated — acquisition requires exactly one member — so the outcome is
    // fail-closed and matches the acquisition-first routing.
    if config.is_suite() && config.validate_terminal_product().is_err() {
        // The suite route hands acquisition, member binding and planning to the
        // engine child, so the parent must not acquire to confirm the route.
        // The `--web` arm is the one named exception: it binds the listener and
        // composes the plan in this process before the child would be spawned,
        // so it needs the same acquired imports the child would have owned.
        // Acquiring only under `web` keeps the child route's single-owner
        // acquisition intact.
        #[cfg(unix)]
        let acquired = if web.is_some() {
            acquire_document_input(&config, &base)?
                .map(AcquiredDocumentInput::into_harbor)
                .transpose()?
        } else {
            None
        };
        return run_eval_run(
            config,
            &base,
            output,
            presentation,
            web,
            upload.as_ref(),
            #[cfg(unix)]
            acquired,
        );
    }
    // A non-suite Harbor document is a single trial **unless one authored
    // name selects several pinned members**, which is only knowable from the
    // lock. The parent must not acquire to learn it, so the bounded lock read
    // decides only which route the document is handed to: an expanding document
    // goes to the child, which acquires exactly once and resolves the same
    // membership under its own custody. A classification that cannot be made is
    // not a refusal — the document keeps the in-process route below, whose own
    // acquisition reports the failure with its existing text.
    //
    // `--web` still needs the in-process listener split, so it keeps acquiring
    // here and resolves the expansion itself.
    if web.is_none() && harbor_selection_expands(&config, &base) {
        return run_eval_run(
            config,
            &base,
            output,
            presentation,
            web,
            upload.as_ref(),
            #[cfg(unix)]
            None,
        );
    }
    let mut acquired = acquire_document_input(&config, &base)?;
    if acquired
        .as_ref()
        .is_some_and(AcquiredDocumentInput::has_terminal)
    {
        // A terminal Driver execution is a single-trial route; its live
        // --web arm attaches in `run_terminal_inputs` (the retained fast
        // paths keep their refusal).
        #[cfg(not(unix))]
        anyhow::bail!("terminal Driver execution requires a Unix host (Linux or macOS)");
        #[cfg(unix)]
        return run_terminal_document(
            TerminalDocumentAuthoring {
                configuration: bytes,
                request_source: harbor_style::terminal_request::document(config_path, flags)?,
            },
            &config,
            &base,
            output,
            acquired
                .take()
                .context("missing original terminal inputs")?,
            endpoint,
            create_terminal_provider,
            web,
        );
    }
    // A nonterminal package receives the unchanged ordinary validator; a terminal
    // refusal above never falls back to ordinary execution.
    config.validate()?;
    // A single authored name may select several pinned members. Determine the
    // actual membership before choosing the single-trial execution route.
    if !config.is_suite()
        && matches!(&config.dataset, DatasetConfig::Harbor { .. })
        && acquired.as_ref().is_some_and(|input| input.len() > 1)
    {
        config.run.get_or_insert_with(Default::default);
    }
    if config.is_suite() {
        return run_eval_run(
            config,
            &base,
            output,
            presentation,
            web,
            upload.as_ref(),
            #[cfg(unix)]
            acquired
                .take()
                .map(AcquiredDocumentInput::into_harbor)
                .transpose()?,
        );
    }
    // The non-terminal single-trial routes (the ordinary external and
    // native direct executions) have no live observation adapter — the
    // terminal arm above attaches its own: refuse --web next to the --ui
    // dashboard warning rather than silently running without the viewer.
    refuse_web_on_single_trial(web.is_some())?;
    if upload.is_some() {
        return Err(harbor_style::Refusal::usage(
            "--upload composes the end-of-run Harbor projection of a multi-trial eval run; a single-trial document has no scheduled composition",
        ));
    }
    if presentation.ui == UiType::Dashboard && presentation.is_explicit {
        tracing::warn!(
            "--ui dashboard presents multi-trial eval runs; this single-task run prints its summary only"
        );
    }
    if config.agent.kind == AgentKind::External {
        return run_external(&config, &base, output, acquired.take(), endpoint);
    }

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let local = LocalSet::new();
    let output_dir = output.to_owned();
    let mut environment_label = None;
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    let _owner = super::shutdown::own_shutdown();
    let summary = match &config.dataset {
        DatasetConfig::Instruction { .. } => local.block_on(&runtime, async {
            super::shutdown::drain_on_shutdown(
                aiperf_eval::runs::run::run(&config, &output_dir, &cancellation),
                &cancellation,
            )
            .await
        })?,
        DatasetConfig::Local { .. } | DatasetConfig::Git { .. } => {
            let task = bind_local_acquired(
                &config,
                &base,
                acquired
                    .take()
                    .context("missing original local import")?
                    .into_local()?,
                None,
                true,
            )?;
            warn_unenforced_requests(&task, &config)?;
            environment_label = summary_environment_label(&task, &config)?;
            let provider = task_provider(&config)?;
            local.block_on(&runtime, async {
                super::shutdown::drain_on_shutdown(
                    aiperf_eval::runs::run::run_task(
                        &config,
                        &task,
                        &output_dir,
                        &provider,
                        &cancellation,
                    ),
                    &cancellation,
                )
                .await
            })?
        }
        DatasetConfig::Openlab { .. } => {
            anyhow::bail!("Open Lab tasks require the eval scheduler")
        }
        DatasetConfig::Harbor { .. } => {
            let mut members = bind_with_images(
                &config,
                &base,
                TaskPreparationPurpose::Execution,
                None,
                #[cfg(unix)]
                Some(
                    acquired
                        .take()
                        .context("missing original Harbor imports")?
                        .into_harbor()?,
                ),
                #[cfg(unix)]
                None,
            )?;
            let task = match members.len() {
                1 => members.remove(0),
                _ => anyhow::bail!("dataset.tasks must select exactly one locked member"),
            };
            warn_unenforced_requests(&task, &config)?;
            environment_label = summary_environment_label(&task, &config)?;
            let provider = task_provider(&config)?;
            local.block_on(&runtime, async {
                super::shutdown::drain_on_shutdown(
                    aiperf_eval::runs::run::run_task(
                        &config,
                        &task,
                        &output_dir,
                        &provider,
                        &cancellation,
                    ),
                    &cancellation,
                )
                .await
            })?
        }
    };

    finish_task_summary(summary, environment_label, &cancellation)
}

/// The native single-trial run's stdout summary document, split out from
/// [`finish_task_summary`] so the envelope a consumer reads at the moment of
/// an interruption is testable without capturing stdout.
fn task_summary_document(
    summary: &aiperf_eval::runs::trial::EvalRunSummary,
    environment_label: Option<serde_json::Value>,
) -> anyhow::Result<serde_json::Value> {
    let mut document = serde_json::json!({
        "schema_version": "aiperf.eval.run-summary/1",
        "scope": "single_trial",
        "run_dir": &summary.run_dir,
        "stop": serde_json::to_value(summary.stop)?,
        "records_written": summary.records_written,
        "session_retire_errors": summary.session_retire_errors,
    });
    if let Some(label) = environment_label {
        document["environment"] = label;
    }
    if let Some(terminal) = &summary.external_terminal {
        document["external_terminal"] = serde_json::to_value(terminal)?;
    }
    if let Some(verification) = &summary.verification {
        document["reward"] = summary
            .reward
            .map_or(serde_json::Value::Null, serde_json::Value::from);
        document["verification"] = serde_json::to_value(verification)?;
    }
    if let Some(completion) = &summary.completion {
        document["completion"] = serde_json::to_value(completion)?;
    }
    Ok(document)
}

/// The single-trial run's summary document, emission and exit-code mapping,
/// shared by `run_document` and the `-p` local shortcut ([`run_local_shortcut`]).
fn finish_task_summary(
    summary: aiperf_eval::runs::trial::EvalRunSummary,
    environment_label: Option<serde_json::Value>,
    cancellation: &aiperf_core::clock::cancellation::RunCancellation,
) -> anyhow::Result<i32> {
    let document = task_summary_document(&summary, environment_label)?;
    tracing::info!(
        target: aiperf_core::config::logging::FILE_ONLY_TARGET,
        run_dir = %summary.run_dir.display(),
        stop = ?summary.stop,
        records = summary.records_written,
        reward = ?summary.reward,
        "eval run finished"
    );
    aiperf_core::terminal::output::emit(&format!("{}\n", serde_json::to_string(&document)?))?;
    if cancellation.is_cancelled() {
        return Ok(130);
    }
    if matches!(
        summary.stop,
        Some(aiperf_core::model::agent::stop::AgentStopReason::HarnessFault { .. })
    ) {
        return Ok(EXIT_HARNESS_FAULT);
    }
    if matches!(
        summary.verification,
        Some(aiperf_eval::model::wire::trial::record::VerifyRecord::Failed(_))
    ) {
        return Ok(EXIT_INFRASTRUCTURE);
    }
    Ok(0)
}

/// The `-p` local shortcut's execution: the synthesized single-task document
/// rides this module's post-read single-trial path. `config` is the
/// synthesized document with the shortcut environment already applied
/// (`harbor_style`'s local synthesis) and an absolute `dataset.path`; `yaml`
/// is its exact authored text. `output` is the admitted fresh job directory:
/// the task runners create it (a document run's `-o` convention), so the
/// terminal arm's published eval.yaml is written before execution there and
/// the ordinary arms record the same bytes once the run root exists. The
/// terminal request-source record names that persisted eval.yaml, as
/// `run_document` names its configuration file.
pub(super) fn run_local_shortcut(
    config: &EvalRunConfig,
    yaml: &str,
    output: &Path,
    presentation: Presentation,
    web: Option<WebBind>,
    flags: &harbor_style::ShortcutFlags,
) -> anyhow::Result<i32> {
    #[cfg(not(unix))]
    let _ = flags;
    // The local shortcut is always a single-trial route: its terminal arm
    // attaches the live --web observation in `run_terminal_inputs`; its
    // ordinary arms have no live adapter and refuse the flag below — after
    // the input classification the terminal arm needs, before any ordinary
    // execution effect.
    let mut config = config.clone();
    // Synthesis validated the authored document; re-validate with the applied
    // shortcut environment, as `run_document` does after its read.
    if let Err(ordinary) = config.validate() {
        config.validate_terminal_product().map_err(|_| ordinary)?;
    }
    crate::logging::set_log_file_when_run_dir_created();
    tracing::info!(output = %output.display(), "eval run starting");
    // `dataset.path` is already absolute; the job directory is the base for
    // any relative sandbox path, as the configuration file's parent is in
    // `run_document`.
    absolutize_dataset_paths(&mut config, output)?;
    let endpoint = if config.agent.kind == AgentKind::External {
        external_endpoint(&config, output)?
    } else {
        None
    };
    let mut acquired = acquire_document_input(&config, output)?;
    if acquired
        .as_ref()
        .is_some_and(AcquiredDocumentInput::has_terminal)
    {
        #[cfg(not(unix))]
        anyhow::bail!("terminal Driver execution requires a Unix host (Linux or macOS)");
        #[cfg(unix)]
        return run_terminal_document(
            TerminalDocumentAuthoring {
                configuration: yaml.as_bytes().to_vec(),
                request_source: harbor_style::terminal_request::document(
                    &output.join("eval.yaml"),
                    flags,
                )?,
            },
            &config,
            output,
            output,
            acquired
                .take()
                .context("missing original terminal inputs")?,
            endpoint,
            |config, _, _| task_provider(config),
            web,
        );
    }
    // A nonterminal package receives the unchanged ordinary validator; a
    // terminal refusal above never falls back to ordinary execution.
    config.validate()?;
    refuse_web_on_single_trial(web.is_some())?;
    if presentation.ui == UiType::Dashboard && presentation.is_explicit {
        tracing::warn!(
            "--ui dashboard presents multi-trial eval runs; this single-task run prints its summary only"
        );
    }
    // The runners create the job directory; whether it already existed decides
    // whether the synthesized document may be recorded into it afterwards.
    let preexisting = std::fs::symlink_metadata(output).is_ok();
    if config.agent.kind == AgentKind::External {
        let result = run_external(&config, output, output, acquired.take(), endpoint);
        return record_shortcut_document(output, yaml, result, preexisting);
    }

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let local = LocalSet::new();
    let output_dir = output.to_owned();
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    let _owner = super::shutdown::own_shutdown();
    let result = bind_local_acquired(
        &config,
        output,
        acquired
            .take()
            .context("missing original local import")?
            .into_local()?,
        None,
        true,
    )
    .and_then(|task| {
        warn_unenforced_requests(&task, &config)?;
        let environment_label = summary_environment_label(&task, &config)?;
        let provider = task_provider(&config)?;
        let summary = local.block_on(&runtime, async {
            super::shutdown::drain_on_shutdown(
                aiperf_eval::runs::run::run_task(
                    &config,
                    &task,
                    &output_dir,
                    &provider,
                    &cancellation,
                ),
                &cancellation,
            )
            .await
        })?;
        finish_task_summary(summary, environment_label, &cancellation)
    });
    record_shortcut_document(output, yaml, result, preexisting)
}

/// Records the synthesized `-p` document as the run directory's eval.yaml once
/// the runner has created that directory (the single-trial drivers create
/// the run root themselves, so it cannot be written earlier); a terminal run
/// publishes the same bytes before execution instead. A directory the run did
/// not create is never touched — a pre-existing `output` was already refused —
/// and a write failure never masks the run's own error.
fn record_shortcut_document(
    output: &Path,
    yaml: &str,
    result: anyhow::Result<i32>,
    preexisting: bool,
) -> anyhow::Result<i32> {
    if preexisting || std::fs::symlink_metadata(output).is_err() {
        return result;
    }
    let write = aiperf_core::fsio::artifact_file::write_create_new(
        &output.join("eval.yaml"),
        yaml.as_bytes(),
    );
    match (result, write) {
        (Err(error), Err(write)) => {
            tracing::warn!(
                error = %format_args!("{write:#}"),
                "recording the synthesized eval.yaml failed"
            );
            Err(error)
        }
        (Err(error), Ok(())) => Err(error),
        (Ok(_), Err(write)) => Err(write),
        (Ok(code), Ok(())) => Ok(code),
    }
}

/// Runs one Harbor member under an external agent using its original bounded,
/// no-follow, profile-checked keyless binding from preflight. Admits and binds
/// the member to that retained endpoint, and drives the external
/// single-trial driver. Every refusal fires before Docker. Validation
/// already refused a keyed endpoint profile, so no credential variable is
/// ever read on this path.
fn run_external(
    config: &EvalRunConfig,
    base: &Path,
    output: &Path,
    mut acquired: Option<AcquiredDocumentInput>,
    endpoint: Option<KeylessExternalDriverEndpoint>,
) -> anyhow::Result<i32> {
    let agent = config.agent.external()?;
    let mut task = match &config.dataset {
        DatasetConfig::Local { .. } | DatasetConfig::Git { .. } => bind_local_acquired(
            config,
            base,
            acquired
                .take()
                .context("missing original local import")?
                .into_local()?,
            endpoint.as_ref(),
            false,
        )?,
        DatasetConfig::Harbor { .. } => {
            let mut members = bind_with_images(
                config,
                base,
                TaskPreparationPurpose::Execution,
                endpoint.as_ref(),
                #[cfg(unix)]
                Some(
                    acquired
                        .take()
                        .context("missing original Harbor imports")?
                        .into_harbor()?,
                ),
                #[cfg(unix)]
                None,
            )?;
            if members.len() != 1 {
                anyhow::bail!("dataset.tasks must select exactly one locked member");
            }
            members.remove(0)
        }
        DatasetConfig::Instruction { .. } => anyhow::bail!("external agents need a task sandbox"),
        DatasetConfig::Openlab { .. } => {
            anyhow::bail!("dataset.kind: openlab runs the native aiperf-shell-v1 ToolLoop only")
        }
    };
    // A command-only external agent takes no model route; a provider agent
    // carries its endpoint through the provider environment, not a keyless
    // binding, so its task keeps the RequestPlane endpoint.
    if endpoint.is_none() && agent.provider.is_none() {
        task.bind_command_only();
    }
    run_external_bound(config, output, task)
}

/// Executes one already-bound external task through the original direct lifecycle and emitter.
pub(super) fn run_external_bound(
    config: &EvalRunConfig,
    output: &Path,
    task: BoundHarborTask,
) -> anyhow::Result<i32> {
    run_external_bound_with_provider(config, output, task, task_provider)
}

/// Retains the direct lifecycle while selecting its execution provider exactly once.
pub(super) fn run_external_bound_with_provider(
    config: &EvalRunConfig,
    output: &Path,
    mut task: BoundHarborTask,
    create_provider: impl FnOnce(&EvalRunConfig) -> anyhow::Result<LocalProvider>,
) -> anyhow::Result<i32> {
    warn_unenforced_requests(&task, config)?;
    let provider = create_provider(config)?;
    resolve_task_workdirs(std::slice::from_mut(&mut task), &provider)?;
    let environment_label = summary_environment_label(&task, config)?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    let _owner = super::shutdown::own_shutdown();
    let summary = LocalSet::new().block_on(&runtime, async {
        super::shutdown::drain_on_shutdown(
            aiperf_eval::runs::external_agent::run::run_external_task(
                config,
                &mut task,
                output,
                &provider,
                &cancellation,
            ),
            &cancellation,
        )
        .await
    })?;
    let document = external_summary_document(&summary, environment_label)?;
    finish_external_summary(summary, document, &cancellation)
}

/// Pure external observation projection; no configuration serialization or IO.
pub(super) fn external_summary_document(
    summary: &aiperf_eval::runs::trial::EvalRunSummary,
    environment_label: Option<serde_json::Value>,
) -> anyhow::Result<serde_json::Value> {
    let capture = summary.external_capture.unwrap_or_default();
    let mut document = serde_json::json!({
        "schema_version": "aiperf.eval.run-summary/1",
        "scope": "single_trial",
        "run_dir": summary.run_dir,
        "agent_kind": "external",
        "stop": serde_json::to_value(summary.stop)?,
        "external_agent": serde_json::to_value(summary.external)?,
        "capture": capture.capture,
        "model_metrics": capture.model_metrics,
    });
    if let Some(label) = environment_label {
        document["environment"] = label;
    }
    if let Some(terminal) = &summary.external_terminal {
        document["external_terminal"] = serde_json::to_value(terminal)?;
    }
    if let Some(verification) = &summary.verification {
        document["reward"] = summary
            .reward
            .map_or(serde_json::Value::Null, serde_json::Value::from);
        document["verification"] = serde_json::to_value(verification)?;
    }
    if let Some(completion) = &summary.completion {
        document["completion"] = serde_json::to_value(completion)?;
    }
    Ok(document)
}

/// Emit ordinary external results with their existing live cancellation/fault exit precedence.
fn finish_external_summary(
    summary: aiperf_eval::runs::trial::EvalRunSummary,
    document: serde_json::Value,
    cancellation: &aiperf_core::clock::cancellation::RunCancellation,
) -> anyhow::Result<i32> {
    emit_external_summary(&summary, &document)?;
    if cancellation.is_cancelled() {
        return Ok(130);
    }
    if matches!(
        summary.verification,
        Some(aiperf_eval::model::wire::trial::record::VerifyRecord::Failed(_))
    ) {
        return Ok(EXIT_INFRASTRUCTURE);
    }
    Ok(0)
}
fn emit_external_summary(
    summary: &aiperf_eval::runs::trial::EvalRunSummary,
    document: &serde_json::Value,
) -> std::io::Result<()> {
    tracing::info!(
        target: aiperf_core::config::logging::FILE_ONLY_TARGET,
        run_dir = %summary.run_dir.display(),
        stop = ?summary.stop,
        reward = ?summary.reward,
        "eval run finished"
    );
    let text = serde_json::to_string(document).map_err(std::io::Error::other)?;
    aiperf_core::terminal::output::emit(&format!("{text}\n"))
}

#[cfg(any(unix, test))]
fn terminal_exit_code(
    disposition: aiperf_eval::execution::contracts::terminal_result::TerminalCommandDisposition,
) -> i32 {
    use aiperf_eval::execution::contracts::terminal_result::TerminalCommandDisposition;
    match disposition {
        TerminalCommandDisposition::Completed => 0,
        TerminalCommandDisposition::Interrupted => 130,
        TerminalCommandDisposition::InfrastructureFailed => EXIT_INFRASTRUCTURE,
    }
}
#[cfg(unix)]
pub(super) fn finish_terminal_summary(
    result: aiperf_eval::runs::external_agent::product::association::TerminalExecutionResult,
    document: serde_json::Value,
) -> anyhow::Result<i32> {
    // The terminal disposition decides the exit code independently of the
    // summary write, so the code is decided first and a failed stdout delivery
    // must not replace it with the runtime-failure 1. A
    // would-be-success 0 still becomes 1 on a genuine write failure, because
    // the summary is the machine contract and an undelivered one is not
    // success.
    let code = terminal_exit_code(result.disposition);
    let delivered = emit_external_summary(&result.summary, &document);
    Ok(crate::common::clap_output::outcome_for_print(
        code, delivered,
    ))
}

/// Pin the two eval summaries that deliberately keep write-then-decide
/// ordering.
///
/// [`finish_task_summary`] and [`finish_external_summary`] sample the **live**
/// cancellation flag *after* the stdout write, so a decide-first restructuring
/// would move the sample before the write and miss a cancellation landing
/// during it. The resulting propagation on a write failure is intended (a
/// failed delivery is fail-closed). These tests pin that
/// propagation — a genuine `ENOSPC` on stdout must surface as an error, not as
/// a decided `Ok(130/2/3)` — so a later sweep cannot silently convert them to
/// `outcome_for_print` and change the documented behavior.
#[cfg(all(test, target_os = "linux"))]
#[expect(
    clippy::expect_used,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod live_cancellation_write_failure_pins {
    use super::*;

    /// Run `body` with the process's stdout redirected to `/dev/full`, so its
    /// first stdout write observes `ENOSPC`. stdout is restored before
    /// returning, so the libtest harness's own report still reaches the
    /// parent's pipe.
    fn with_full_stdout<T>(body: impl FnOnce() -> T) -> T {
        use std::os::fd::AsRawFd as _;
        let full = std::fs::File::create("/dev/full").expect("open /dev/full");
        // SAFETY: `dup`/`dup2`/`close` operate on live descriptors; fd 1 is
        // restored before this function returns.
        let saved = unsafe { libc::dup(1) };
        assert!(saved >= 0, "dup stdout");
        assert_eq!(
            unsafe { libc::dup2(full.as_raw_fd(), 1) },
            1,
            "redirect stdout to /dev/full"
        );
        let result = body();
        assert_eq!(unsafe { libc::dup2(saved, 1) }, 1, "restore stdout");
        // SAFETY: `saved` is a live descriptor opened above.
        unsafe { libc::close(saved) };
        result
    }

    /// A minimal clean summary: no stop reason and no verification verdict,
    /// so the post-write decision is the success code 0.
    fn clean_summary() -> aiperf_eval::runs::trial::EvalRunSummary {
        aiperf_eval::runs::trial::EvalRunSummary {
            run_dir: "unused-live-cancellation-pin".into(),
            stop: None,
            counters: None,
            ledger: None,
            external_wall_time_ns: None,
            records_written: 0,
            session_retire_errors: 0,
            reward: None,
            verification: None,
            external: None,
            external_terminal: None,
            external_capture: None,
            completion: None,
        }
    }

    #[test]
    fn finish_task_summary_propagates_a_failed_stdout_write() {
        if crate::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(finish_task_summary_propagates_a_failed_stdout_write)
            ),
            &[],
        ) {
            return;
        }
        let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
        // A clean write decides the success code 0 ...
        assert_eq!(
            finish_task_summary(clean_summary(), None, &cancellation).unwrap(),
            0
        );
        // ... and a genuine write failure propagates rather than returning a
        // decided code (the deliberately-unfixed fail-closed choice).
        assert!(
            with_full_stdout(|| finish_task_summary(clean_summary(), None, &cancellation)).is_err(),
            "a failed stdout write must propagate, not return a decided code"
        );
    }

    #[test]
    fn finish_external_summary_propagates_a_failed_stdout_write() {
        if crate::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(finish_external_summary_propagates_a_failed_stdout_write)
            ),
            &[],
        ) {
            return;
        }
        let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
        let document = serde_json::json!({"schema_version": "aiperf.eval.run-summary/1"});
        // A clean write decides the success code 0 ...
        assert_eq!(
            finish_external_summary(clean_summary(), document.clone(), &cancellation).unwrap(),
            0
        );
        // ... and a genuine write failure propagates rather than returning a
        // decided code (the deliberately-unfixed fail-closed choice).
        assert!(
            with_full_stdout(|| {
                finish_external_summary(clean_summary(), document.clone(), &cancellation)
            })
            .is_err(),
            "a failed stdout write must propagate, not return a decided code"
        );
    }
}

/// The single-trial stdout envelope must carry the run's recorded command
/// disposition: on a cancellation during verification the agent stop stays the
/// earlier one (or is absent), so `stop` alone cannot distinguish an
/// interrupted run from a finished-but-unverifiable one.
#[cfg(test)]
mod summary_document_tests {
    use super::*;
    use aiperf_eval::execution::contracts::terminal_result::{
        TerminalCommandDisposition, TerminalCompletionRecord,
    };
    use aiperf_eval::model::wire::trial::record::VerifyRecord;

    fn summary_with(
        completion: Option<TerminalCompletionRecord>,
    ) -> aiperf_eval::runs::trial::EvalRunSummary {
        aiperf_eval::runs::trial::EvalRunSummary {
            run_dir: "unused-summary-document".into(),
            stop: None,
            counters: None,
            ledger: None,
            external_wall_time_ns: None,
            records_written: 0,
            session_retire_errors: 0,
            reward: None,
            verification: Some(VerifyRecord::NotRun {}),
            external: None,
            external_terminal: None,
            external_capture: None,
            completion,
        }
    }

    #[test]
    fn both_run_summary_producers_emit_the_recorded_disposition() {
        let interrupted = TerminalCompletionRecord::new(TerminalCommandDisposition::Interrupted);
        let summary = summary_with(Some(interrupted));
        for document in [
            task_summary_document(&summary, None).unwrap(),
            external_summary_document(&summary, None).unwrap(),
        ] {
            assert!(document["stop"].is_null(), "{document}");
            assert_eq!(
                document["completion"]["schema"], "aiperf.eval.terminal-completion/1",
                "{document}"
            );
            assert_eq!(
                document["completion"]["disposition"], "interrupted",
                "{document}"
            );
            assert_eq!(document["verification"]["kind"], "not_run", "{document}");
        }
        // A route that records no completion disposition (a multi-step
        // program records `program_interrupted` instead) adds no key rather
        // than fabricating one.
        let summary = summary_with(None);
        assert!(
            task_summary_document(&summary, None)
                .unwrap()
                .get("completion")
                .is_none()
        );
        assert!(
            external_summary_document(&summary, None)
                .unwrap()
                .get("completion")
                .is_none()
        );
    }
}

fn external_endpoint(
    config: &EvalRunConfig,
    base: &Path,
) -> anyhow::Result<Option<KeylessExternalDriverEndpoint>> {
    let agent = config.agent.external()?;
    let endpoint = agent
        .model_binding
        .map(|path| {
            let binding_path = base.join(path);
            let (_, profile) = config.endpoint_profile();
            read_external_endpoint(&binding_path, &profile.urls)
        })
        .transpose()?;
    Ok(endpoint)
}

/// Bounded no-follow binding admission with exact endpoint-arm correspondence.
pub(super) fn read_external_endpoint(
    binding_path: &Path,
    urls: &[String],
) -> anyhow::Result<KeylessExternalDriverEndpoint> {
    let bytes = read_bounded_eval_file(binding_path, "agent.model_binding")?;
    let endpoint = read_keyless_binding(&bytes)?;
    if urls.len() != 1 || urls[0] != endpoint.base_url() {
        anyhow::bail!(
            "agent.model_binding's base_url must be the endpoint profile's only url (the \
                 profile names the arm the external agent's endpoint belongs to)"
        );
    }
    Ok(endpoint)
}

/// Acquires the original local/pinned-Git import without task admission or materialization.
fn acquire_local_task(
    config: &EvalRunConfig,
    base: &Path,
) -> anyhow::Result<aiperf_eval::source::import::ImportedTask> {
    use aiperf_eval::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
    let source = match &config.dataset {
        DatasetConfig::Local { path } => HarborSource::local(base.join(path).to_string_lossy())?,
        DatasetConfig::Git {
            repository,
            revision,
            path,
        } => {
            let repository = if is_remote_git_reference(repository) {
                repository.clone()
            } else {
                base.join(repository).to_string_lossy().into_owned()
            };
            let path = if path.ends_with("task.toml") {
                path.clone()
            } else {
                format!("{path}/task.toml")
            };
            HarborSource::pinned_git(repository, revision.clone(), path)?
        }
        _ => anyhow::bail!("local task binding needs dataset.kind: local or git"),
    };
    let imported = if let HarborSource::PinnedGit { repository, .. } = &source
        && is_remote_git_reference(repository)
    {
        let (_checkout, local_source) = super::materialize_pinned_directory(&source)?;
        HarborImporter::new(&NativeSourceAcquirer).import(&local_source)?
    } else {
        HarborImporter::new(&NativeSourceAcquirer).import(&source)?
    };
    Ok(imported)
}

/// Acquire a retained local/pinned-Git package and bind its private assets before Docker.
#[cfg(test)]
fn bind_local_task(
    config: &EvalRunConfig,
    base: &Path,
    keyless: Option<&KeylessExternalDriverEndpoint>,
) -> anyhow::Result<BoundHarborTask> {
    let imported = acquire_local_task(config, base)?;
    bind_local_acquired(config, base, imported, keyless, true)
}

/// Bind the same original import without source reacquisition.
fn bind_local_acquired(
    config: &EvalRunConfig,
    base: &Path,
    imported: aiperf_eval::source::import::ImportedTask,
    keyless: Option<&KeylessExternalDriverEndpoint>,
    allow_program: bool,
) -> anyhow::Result<BoundHarborTask> {
    let sandbox = config
        .sandbox
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("a task package requires sandbox:"))?;
    let admission = keyless.map(|_| admit_task(&imported)).transpose()?;
    let overlay_paths = sandbox
        .extra_docker_compose
        .iter()
        .map(|path| base.join(path))
        .collect::<Vec<_>>();
    let overlays = aiperf_eval::source::inputs::capture_compose_overlays(
        &overlay_paths,
        aiperf_eval::model::wire::import::HarborDatasetSourceLimits {
            bytes: u64::MAX,
            entries: usize::MAX,
        },
    )?;
    let mut task = if allow_program {
        // The authored-step program is admitted only on the local Docker
        // provider; the Kubernetes task provider has no qualified step
        // continuation.
        if super::runtime_selection::is_kubernetes(config)
            && imported.package.execution_plan().is_multi_step()
        {
            anyhow::bail!(
                "authored multi-step programs are not admitted on the Kubernetes task provider"
            );
        }
        aiperf_eval::execution::task::local::bind_program(&imported, sandbox, overlays)?
    } else {
        aiperf_eval::execution::task::local::bind(&imported, sandbox, overlays)?
    };
    task.resolve_task_environment(config, |name| std::env::var(name).ok())?;
    task.bind_timeout_multipliers(config.run_or_default().timeout_multipliers)?;
    if let (Some(endpoint), Some(admission)) = (keyless, admission) {
        task.bind_keyless_endpoint(admission, endpoint)?;
    }
    prepare_bound_programs(
        config,
        vec![task],
        TaskPreparationPurpose::Execution,
        |bindings| attach_images(config, base, bindings),
    )?
    .pop()
    .context("local task preparation returned no binding")
}

/// Git URLs and SCP-style host:path references are remote. A local path
/// containing '@' is still local and resolves against the configuration file.
/// A single-letter "host" with a separator-led path is a Windows drive-letter
/// path (`C:\repo`, `C:/repo`), not an SCP reference, even though the eval
/// Docker surface is POSIX-only.
fn is_remote_git_reference(repository: &str) -> bool {
    repository.contains("://")
        || repository.split_once(':').is_some_and(|(host, path)| {
            !host.is_empty()
                && !host.contains('/')
                && !host.contains('\\')
                && !(host.len() == 1 && (path.starts_with('/') || path.starts_with('\\')))
        })
}

/// The Harbor label contract on the `eval run` summary: a task
/// whose root environment authors requests AIPerf records but does not
/// enforce (storage, build and startup timeouts) gains an `environment`
/// object naming the effective phase networks and each authored request. It
/// is present only when something is unenforced, so its absence on a summary
/// means the task requested nothing AIPerf does not enforce — never a claim
/// that a request was enforced.
fn unenforced_environment_label(
    task: &BoundHarborTask,
    config: &EvalRunConfig,
) -> anyhow::Result<Option<serde_json::Value>> {
    task_environment_label(task, config, None)
}

/// The single-task summary's `environment` label: recorded advisory/emulation
/// plus the owning new-schema runtime projection, including startup semantics.
/// Older-schema summaries omit runtime identity rather than infer startup.
fn summary_environment_label(
    task: &BoundHarborTask,
    config: &EvalRunConfig,
) -> anyhow::Result<Option<serde_json::Value>> {
    let emulation = match &task.image {
        TaskImage::Prepared(image) => image.emulation.clone(),
        TaskImage::Build | TaskImage::Registry(_) => None,
    };
    let mut label = task_environment_label(task, config, emulation)?;
    if config.schema == aiperf_eval::capture::run_config::EVAL_SCHEMA_V2_ID {
        let budgets = config.resolve_budgets(
            task.advisory_environment
                .startup_timeout
                .map(|value| value.as_secs_f64()),
        )?;
        if let Some(runtime) = aiperf_eval::runs::trial::task_runtime_plan(config, &budgets) {
            let environment = label.get_or_insert_with(|| serde_json::json!({}));
            environment["runtime"] = runtime;
        }
    }
    Ok(label)
}

fn task_environment_label(
    task: &BoundHarborTask,
    config: &EvalRunConfig,
    emulation: Option<ImageEmulation>,
) -> anyhow::Result<Option<serde_json::Value>> {
    let sandbox = config.sandbox.as_ref().context("task requires sandbox")?;
    let networks = aiperf_eval::execution::task::policy::attempt_networks(task, sandbox)
        .map_err(anyhow::Error::msg)?;
    let mut label = environment_label(
        &task.advisory_environment,
        networks.agent,
        networks.verifier,
        emulation,
    );
    let verifier_storage_mb = task
        .verifier
        .as_ref()
        .and_then(|verifier| verifier.storage_mb);
    let verifier_emulation = aiperf_eval::execution::task::image::verifier_emulation(task, sandbox);
    augment_verifier_environment(
        &mut label,
        networks.agent,
        networks.verifier,
        verifier_storage_mb,
        verifier_emulation,
    )?;
    Ok(label)
}

fn augment_verifier_environment(
    label: &mut Option<serde_json::Value>,
    agent_network: PhaseNetwork,
    verifier_network: PhaseNetwork,
    verifier_storage_mb: Option<i64>,
    verifier_emulation: Option<ImageEmulation>,
) -> anyhow::Result<()> {
    if verifier_storage_mb.is_some() || verifier_emulation.is_some() {
        let environment = label.get_or_insert_with(|| {
            serde_json::json!({
                "network": agent_network.label(),
                "unenforced_requests": {},
            })
        });
        if let Some(storage_mb) = verifier_storage_mb {
            environment["unenforced_requests"]["verifier_storage_mb"] = storage_mb.into();
        }
        if let Some(emulation) = verifier_emulation {
            environment["verifier_emulation"] = serde_json::to_value(emulation)?;
        }
        if verifier_network != agent_network {
            environment["verifier_network"] = verifier_network.label().into();
        }
    }
    Ok(())
}

/// The label object for one bound task's advisory, resolved phase networks
/// and image emulation: `None` when nothing is unenforced or emulated.
fn environment_label(
    advisory: &HarborAdvisoryEnvironment,
    agent_network: PhaseNetwork,
    verifier_network: PhaseNetwork,
    emulation: Option<ImageEmulation>,
) -> Option<serde_json::Value> {
    if !advisory.has_unenforced_requests() && emulation.is_none() {
        return None;
    }
    let mut unenforced = serde_json::Map::new();
    if let Some(storage_mb) = advisory.storage_mb {
        unenforced.insert("storage_mb".to_owned(), storage_mb.into());
    }
    if let Some(timeout) = advisory.build_timeout {
        unenforced.insert(
            "build_timeout_secs".to_owned(),
            timeout.as_secs_f64().into(),
        );
    }
    if let Some(timeout) = advisory.startup_timeout {
        unenforced.insert(
            "startup_timeout_secs".to_owned(),
            timeout.as_secs_f64().into(),
        );
    }
    let mut environment = serde_json::json!({
        "network": agent_network.label(),
        "unenforced_requests": unenforced,
    });
    if verifier_network != agent_network {
        environment["verifier_network"] = verifier_network.label().into();
    }
    if let Some(emulation) = emulation {
        environment["emulation"] = serde_json::json!(emulation);
    }
    Some(environment)
}

/// The label contract's pre-provisioning warning half: one structured warning
/// per unenforced-requesting task before any Docker operation.
fn warn_unenforced_requests(task: &BoundHarborTask, config: &EvalRunConfig) -> anyhow::Result<()> {
    let advisory = &task.advisory_environment;
    let verifier_storage_mb = task
        .verifier
        .as_ref()
        .and_then(|verifier| verifier.storage_mb);
    if !advisory.has_unenforced_requests() && verifier_storage_mb.is_none() {
        return Ok(());
    }
    let sandbox = config.sandbox.as_ref().context("task requires sandbox")?;
    let networks = aiperf_eval::execution::task::policy::attempt_networks(task, sandbox)
        .map_err(anyhow::Error::msg)?;
    let (agent_network, verifier_network) = (networks.agent, networks.verifier);
    warn_environment_requests(
        advisory,
        verifier_storage_mb,
        agent_network,
        verifier_network,
    );
    Ok(())
}

fn warn_environment_requests(
    advisory: &HarborAdvisoryEnvironment,
    verifier_storage_mb: Option<i64>,
    agent_network: PhaseNetwork,
    verifier_network: PhaseNetwork,
) {
    if !advisory.has_unenforced_requests() && verifier_storage_mb.is_none() {
        return;
    }
    tracing::warn!(
        storage_mb = ?advisory.storage_mb,
        verifier_storage_mb = ?verifier_storage_mb,
        build_timeout_secs = ?advisory.build_timeout.map(|timeout| timeout.as_secs_f64()),
        startup_timeout_secs = ?advisory.startup_timeout.map(|timeout| timeout.as_secs_f64()),
        network = agent_network.label(),
        verifier_network = ?(verifier_network != agent_network).then(|| verifier_network.label()),
        "task requests are recorded but not enforced by this run"
    );
}

/// Warn once per distinct suite disclosure, without exposing task identities.
pub(super) fn warn_suite_unenforced_requests<'a>(
    tasks: impl IntoIterator<Item = &'a BoundHarborTask>,
    config: &EvalRunConfig,
) -> anyhow::Result<()> {
    let mut groups = BTreeMap::<String, (serde_json::Value, usize)>::new();
    for task in tasks {
        if let Some(label) = unenforced_environment_label(task, config)? {
            let key = serde_json::to_string(&label)?;
            groups.entry(key).or_insert((label, 0)).1 += 1;
        }
    }
    for (_, (environment, task_count)) in groups {
        tracing::warn!(
            task_count,
            environment = ?environment,
            "task requests are recorded but not enforced by this run"
        );
    }
    Ok(())
}

/// Dispatch the `eval resume` subcommand.
pub fn resume(args: &[String]) -> anyhow::Result<i32> {
    log_failure("eval resume", resume_run(args))
}

fn resume_run(args: &[String]) -> anyhow::Result<i32> {
    let flags = match EvalResumeFlags::try_parse_from(crate::common::clap_output::invocation_argv(
        "aiperf eval resume",
        args,
    )) {
        Ok(flags) => flags,
        Err(error) => return Ok(crate::common::clap_output::clap_outcome(error)),
    };
    // The retained-terminal fast path (early re-emission) executes no run:
    // refuse --web with the retained-route explanation BEFORE any fast-path
    // work rather than completing a viewer-less re-emission that ignores the
    // flag.
    #[cfg(unix)]
    refuse_web_on_retained_terminal(
        flags.presentation.web && is_retained_terminal_plan(&flags.run_dir),
    )?;
    // Retained original-result re-emission stays a **surface** concern: it
    // publishes the recorded command's own completion, and it classifies the
    // plan under its own exclusive custody, so a journaled suite plan declines
    // here rather than being re-emitted. Everything else is the child's.
    #[cfg(unix)]
    if let Some(exit) = harbor_style::terminal_reuse::try_reemit(&flags.run_dir, None)? {
        return Ok(exit);
    }
    if !flags.presentation.web {
        return run_retained_in_child(
            EvalRunOperationV2::Resume,
            &flags.run_dir,
            flags.presentation.presentation(),
        );
    }
    resume_eval_run_in_process(flags)
}

/// The scheduler path reader's refusal, with the run directory named exactly once.
///
/// Its I/O refusals already format the `plan.json` path they failed on
/// (`<run-dir>/plan.json: <io error>`), so prefixing the directory again would
/// print it twice. Its plan refusals — the classifier's diagnostic, the
/// strict-decode and scheduling refusals — are path-free, and every other
/// resume/regrade refusal names the run directory, so those are prefixed here.
fn name_plan_refusal(
    run_dir: &Path,
    error: aiperf_eval::runs::scheduler::EvalRunError,
) -> anyhow::Error {
    match &error {
        aiperf_eval::runs::scheduler::EvalRunError::Io(_) => error.into(),
        _ => anyhow::Error::new(error).context(run_dir.display().to_string()),
    }
}

/// Resume a journaled eval run in this process.
///
/// A named remaining slice, not a fallback: `--web` needs the listener bound
/// before the engine starts and the projector attached to the run's identity,
/// and that split of `attach_web_observation` is the web-specific slice. Every
/// other resume route runs in the engine child.
fn resume_eval_run_in_process(flags: EvalResumeFlags) -> anyhow::Result<i32> {
    // The scheduler's plan refusals are path-free (its I/O refusals name the
    // plan path themselves), so this caller — which holds the run directory —
    // names it, as every other resume route does.
    let plan = aiperf_eval::runs::scheduler::read_plan(&flags.run_dir)
        .map_err(|error| name_plan_refusal(&flags.run_dir, error))?;
    crate::logging::set_private_log_file(&flags.run_dir);
    tracing::info!(run_dir = %flags.run_dir.display(), "eval resume starting");
    // Create the presenter before rebinding so the full source
    // re-verification runs under live presentation rather than silently.
    let presenter = super::presenter::select(flags.presentation.presentation(), || {
        eval_run_dashboard(&flags.run_dir, &plan.config)
    })?;
    presenter.run_dir(&flags.run_dir);
    #[cfg(unix)]
    {
        presenter.phase(super::progress::ProgressPhase::Sources);
    }
    #[cfg(unix)]
    let sources = presenter.sources();
    let (_, tasks) = bind_suite_members_for_resume(
        &plan.config,
        #[cfg(unix)]
        None,
        #[cfg(unix)]
        sources.as_deref(),
    )?;
    warn_suite_unenforced_requests(tasks.values(), &plan.config)?;
    let mut services = eval_run_services(&plan.config)?;
    services.progress = presenter.progress();
    services.live = presenter.live();
    // `--web` attaches as in `run_eval_run`; a bind failure refuses the resume
    // before any execution effect.
    let _web_server = match flags.presentation.web() {
        Some(bind) => Some(attach_web_observation(
            bind,
            &flags.run_dir,
            &plan,
            &mut services,
        )?),
        None => None,
    };
    // The run-directory owner is taken here and held across the pass: the
    // engine does not acquire it, so the caller that owns the boundary owns
    // the custody.
    let run_owner = aiperf_eval::runs::scheduler::RunDirLock::acquire(&flags.run_dir)?;
    let _owner = super::shutdown::own_shutdown();
    let outcome = block_on_local(super::shutdown::cancel_on_shutdown(
        aiperf_eval::runs::scheduler::resume_eval_run(&run_owner, tasks, services),
    ))?;
    presenter.phase(super::progress::ProgressPhase::Report);
    presenter.release();
    let outcome = match outcome {
        Ok(outcome) => outcome,
        Err(error) => return eval_run_interrupted(error, &flags.run_dir),
    };
    report(&outcome)
}

/// Dispatch the `eval regrade` subcommand.
pub fn regrade(args: &[String]) -> anyhow::Result<i32> {
    log_failure("eval regrade", regrade_run(args))
}

fn regrade_run(args: &[String]) -> anyhow::Result<i32> {
    let flags = match EvalRegradeFlags::try_parse_from(crate::common::clap_output::invocation_argv(
        "aiperf eval regrade",
        args,
    )) {
        Ok(flags) => flags,
        Err(error) => return Ok(crate::common::clap_output::clap_outcome(error)),
    };
    // The retained-terminal fast path (a new verifier pass over retained
    // evidence) executes no run: refuse --web with the retained-route
    // explanation BEFORE any retained input read or verification work rather
    // than executing viewer-less.
    #[cfg(unix)]
    refuse_web_on_retained_terminal(
        flags.presentation.web && is_retained_terminal_plan(&flags.run_dir),
    )?;
    if !flags.presentation.web {
        return run_retained_in_child(
            EvalRunOperationV2::Regrade,
            &flags.run_dir,
            flags.presentation.presentation(),
        );
    }
    regrade_eval_run_in_process(flags)
}

/// Regrade a journaled eval run in this process.
///
/// A named remaining slice, not a fallback: `--web` needs the listener bound
/// before the engine starts and the projector attached to the run's identity,
/// and that split of `attach_web_observation` is the web-specific slice. Every
/// other regrade route — including the retained package-terminal verifier pass
/// — runs in the engine child.
fn regrade_eval_run_in_process(flags: EvalRegradeFlags) -> anyhow::Result<i32> {
    // The scheduler's plan refusals are path-free (its I/O refusals name the
    // plan path themselves), so this caller — which holds the run directory —
    // names it, as every other regrade route does.
    let plan = aiperf_eval::runs::scheduler::read_plan(&flags.run_dir)
        .map_err(|error| name_plan_refusal(&flags.run_dir, error))?;
    crate::logging::set_private_log_file(&flags.run_dir);
    tracing::info!(run_dir = %flags.run_dir.display(), "eval regrade starting");
    let (_, tasks) = bind_suite_members_for_resume(
        &plan.config,
        #[cfg(unix)]
        None,
        #[cfg(unix)]
        None,
    )?;
    warn_suite_unenforced_requests(tasks.values(), &plan.config)?;
    let presenter = super::presenter::select(flags.presentation.presentation(), || {
        eval_run_dashboard(&flags.run_dir, &plan.config)
    })?;
    presenter.run_dir(&flags.run_dir);
    let mut services = eval_run_services(&plan.config)?;
    services.progress = presenter.progress();
    services.live = presenter.live();
    // `--web` attaches as in `run_eval_run`; a bind failure refuses the regrade
    // before any execution effect.
    let _web_server = match flags.presentation.web() {
        Some(bind) => Some(attach_web_observation(
            bind,
            &flags.run_dir,
            &plan,
            &mut services,
        )?),
        None => None,
    };
    // The run-directory owner is taken here and held across the pass: the
    // engine does not acquire it, so the caller that owns the boundary owns
    // the custody.
    let run_owner = aiperf_eval::runs::scheduler::RunDirLock::acquire(&flags.run_dir)?;
    let _owner = super::shutdown::own_shutdown();
    let outcome = block_on_local(super::shutdown::cancel_on_shutdown(
        aiperf_eval::runs::scheduler::regrade_eval_run(&run_owner, tasks, services),
    ))?;
    presenter.phase(super::progress::ProgressPhase::Report);
    presenter.release();
    let outcome = match outcome {
        Ok(outcome) => outcome,
        Err(error) => return eval_run_interrupted(error, &flags.run_dir),
    };
    report(&outcome)
}

/// Run one explicit retained operation's engine in the child and own the
/// surface.
///
/// The parent lowers the operation and the run location into the strict
/// request, keeps the private values for the out-of-band handoff, spawns the
/// exact current executable, folds the child's frames into the presenter and
/// owns the public output. It acquires nothing: the retained root's custody,
/// the recorded plan's classification, the member re-binding and — for a
/// package-terminal regrade — the verifier work are all the child's.
fn run_retained_in_child(
    operation: EvalRunOperationV2,
    run_dir: &Path,
    presentation: Presentation,
) -> anyhow::Result<i32> {
    let (request, private) = retained_request(operation, run_dir, presentation)?;
    // The presenter is selected before the child prepares, so a minutes-long
    // re-acquisition is presented live rather than silently. Its dashboard
    // header is a generic parent-local label: the resolved profile labels are
    // the child's `planned.presenter` metadata, and the parent does not read
    // execution config to initialize a view.
    //
    // A retained **package-terminal** run has no live presentation at all: the
    // in-process verifier pass created no presenter, so this route renders only
    // the pass document. The parent's non-authoritative classification picks
    // the no-op presenter for it — a *surface* decision only, which the child
    // repeats under its own custody before it resolves the route. The
    // classification is content-based, so it can only err towards rendering a
    // suite view for a run that is not one, never towards hiding one that is.
    #[cfg(unix)]
    let presentation = if is_retained_terminal_plan(run_dir) {
        Presentation {
            ui: UiType::None,
            is_explicit: false,
        }
    } else {
        presentation
    };
    let presenter = super::presenter::select(presentation, || super::presenter::DashboardInputs {
        subtitle: dashboard_subtitle(run_dir, std::iter::empty()),
        screenshot_dir: screenshot_dir(run_dir),
        eval_run_id: eval_run_id(run_dir),
    })?;
    // Owned from here through the report, so no signal between the engine's end
    // and report assembly is treated as unowned.
    let _owner = super::shutdown::own_shutdown();
    let outcome = super::parent::drive_eval_child(super::parent::EvalChildSession {
        request: &request,
        private: &private,
        run_location: run_dir,
        presenter: presenter.as_ref(),
    });
    presenter.phase(super::progress::ProgressPhase::Report);
    presenter.release();
    let outcome = match outcome {
        Ok(outcome) => outcome,
        Err(error) => return eval_run_interrupted(error, run_dir),
    };
    // The parent's own custody handle is retained across the whole report tail:
    // the location it acknowledged cannot be released and reused underneath the
    // pathname reads that follow.
    let _custody = outcome.custody;
    match outcome.terminal {
        EvalRunTerminalV2::Completed(completed) => match completed.completion_kind {
            // A resumed or regraded journaled eval run is an eval-run result:
            // its environment disclosure lives inside the outcome.
            EvalRunCompletionKindV2::MultiTrialResult => {
                let eval_run = eval_run_outcome_from_terminal(&completed, run_dir)?;
                report(&eval_run)
            }
            // A retained verifier pass publishes its own document and no Agent
            // summary: the parent renders exactly the document the route
            // published, unchanged. The exit code is a final field decided in
            // the child (130 interrupted, 3 unclosed-resources or a failed
            // verifier pass, 0 pass), so it is decided before the write and a
            // failed stdout delivery must not replace it with the
            // runtime-failure 1.
            EvalRunCompletionKindV2::RetainedVerificationPass => {
                let delivered = emit_retained_verification_pass(&completed)?;
                Ok(crate::common::clap_output::outcome_for_print(
                    completed.exit_code,
                    delivered,
                ))
            }
            other => anyhow::bail!(
                "the eval engine child returned a {other:?} completion for a retained operation"
            ),
        },
        EvalRunTerminalV2::Failed(failed) => failed_terminal_disposition(&failed, run_dir),
    }
}

/// The strict request and private handoff for one explicit retained operation.
///
/// A retained intent declares exactly one private input — the admitted run
/// root — and carries **no** fresh execution fields: the recorded plan holds
/// them, so the parent needs neither the plan nor the resolved configuration to
/// build this request. The authored relative-path base is deliberately absent
/// for the same reason: the recorded plan already holds absolute dataset paths,
/// so nothing is resolved against an authored document.
///
/// # Errors
///
/// Fails when the run-root reference cannot be named, for a fresh `run`
/// operation, which is not a retained session, and when the request cannot be
/// encoded for its session identity.
fn retained_request(
    operation: EvalRunOperationV2,
    run_dir: &Path,
    presentation: Presentation,
) -> anyhow::Result<(EvalRunRequestV2, Vec<EvalRunPrivateValue>)> {
    let run_dir_ref = EvalRunTokenV2::new(RUN_DIR_TOKEN)
        .map_err(|error| anyhow::anyhow!("naming the retained run-root reference: {error}"))?;
    let intent = EvalRunRetainedIntentV2 {
        source: EvalRunAuthoredSourceV2::Document,
        task_environment: Vec::new(),
        private_inputs: vec![EvalRunPrivateInputRefV2::Field {
            field: EvalRunPrivateFieldV2::RunDir,
        }],
    };
    let request = with_session_identity(EvalRunRequestV2 {
        protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
        // Named from the rest of this request by `with_session_identity`.
        session_id: String::new(),
        intent: match operation {
            EvalRunOperationV2::Resume => EvalRunIntentV2::Resume(intent),
            EvalRunOperationV2::Regrade => EvalRunIntentV2::Regrade(intent),
            EvalRunOperationV2::Run => {
                anyhow::bail!("a retained child session is resume or regrade, never a fresh run")
            }
        },
        run_dir_ref: Some(run_dir_ref),
        base_ref: None,
        presentation: EvalRunPresentationV2 {
            ui: match presentation.ui {
                UiType::Dashboard => EvalRunUiV2::Dashboard,
                UiType::Simple => EvalRunUiV2::Simple,
                UiType::None => EvalRunUiV2::None,
            },
            is_explicit: presentation.is_explicit,
        },
        // This route is only taken without `--web`; the web surface's
        // pre-spawn listener reservation and post-`planned` projector
        // attachment are the web-specific slice.
        web: false,
    })?;
    let private = vec![EvalRunPrivateValue::Field {
        field: EvalRunPrivateFieldV2::RunDir,
        value: EvalRunFieldValue::Path(run_dir.to_owned()),
    }];
    Ok((request, private))
}

/// Domain separation for [`with_session_identity`]'s digest.
const EVAL_SESSION_IDENTITY_DOMAIN: &[u8] = b"aiperf.eval.session-identity.v1\n";

/// Name one eval child session after the strict request it frames.
///
/// `session_id` is the parent-owned invocation identity that every session,
/// preparation, admission and terminal frame echoes. It only correlates this
/// parent's frames with its one child over a private pipe, so it draws no
/// entropy: it is `eval-` and the first 32 hex digits of a domain-separated
/// SHA-256 over the request with the identity itself left empty. The same
/// request names the same session on every invocation, and a different
/// operation, lowered document, presentation or surface names a different one.
///
/// The request is the secret-free wire projection: locations and secrets travel
/// only as private references, so this is not a hash of a private path and
/// discloses nothing the request frame does not already carry. It is not an
/// eval run id, plan digest or journal generation, and grants no permission to
/// adopt a directory.
///
/// # Errors
///
/// Fails when the request cannot be serialized.
fn with_session_identity(mut request: EvalRunRequestV2) -> anyhow::Result<EvalRunRequestV2> {
    use sha2::{Digest as _, Sha256};

    request.session_id.clear();
    let content = serde_json::to_vec(&request).map_err(|error| {
        anyhow::anyhow!("encoding the eval run request for its session identity: {error}")
    })?;
    let digest = Sha256::new()
        .chain_update(EVAL_SESSION_IDENTITY_DOMAIN)
        .chain_update(&content)
        .finalize();
    let mut identity = format!("{digest:x}");
    identity.truncate(32);
    request.session_id = format!("eval-{identity}");
    Ok(request)
}

/// Render the retained verifier pass's own document, unchanged.
///
/// The route publishes one JSON document; the child carries it in the
/// terminal's `retained_verification_pass` slot and the parent writes exactly
/// those bytes, so the split adds no rendering step and changes no output. A
/// terminal that carries no pass document fails closed rather than printing an
/// empty result.
///
/// The outer `Result` is the structural failure that precedes the write (the
/// missing pass document, or a serialization fault); the inner one is the
/// stdout delivery, which the caller maps through
/// [`aiperf::common::clap_output::outcome_for_print`] so a genuine write failure keeps
/// the child's decided exit code.
fn emit_retained_verification_pass(
    completed: &EvalRunTerminalCompletedV2,
) -> anyhow::Result<std::io::Result<()>> {
    let document = completed
        .summary
        .retained_verification_pass
        .as_ref()
        .context("the retained verification pass terminal carries no pass document")?;
    let text = serde_json::to_string(&serde_json::Value::Object(document.document().clone()))?;
    Ok(aiperf_core::terminal::output::emit(&format!("{text}\n")))
}

/// Plans and runs a suite into the fresh `output` directory.
///
/// The engine runs in the child: the parent lowers the authored selection into
/// the strict request, spawns the exact current executable, acknowledges the
/// child's admitted plan, folds its frames into the presenter and owns the
/// report/export/upload tail. The parent acquires nothing for this route — an
/// authored suite selection needs no acquisition to recognize, and an
/// acquisition-expanded selection is classified from the bounded lock read
/// rather than by binding the members here.
///
/// One route still composes in this process, and it is a named remaining slice
/// rather than a fallback: `--web` needs the listener bound before the child is
/// spawned and the projector attached to the child's identity after `planned`,
/// and that split of `attach_web_observation` is the web-specific slice.
fn run_eval_run(
    mut config: EvalRunConfig,
    base: &Path,
    output: &Path,
    presentation: Presentation,
    web: Option<WebBind>,
    upload: Option<&harbor_style::UploadRequest>,
    #[cfg(unix)] acquired: Option<super::shortcut_sources::AcquiredHarborMembers>,
) -> anyhow::Result<i32> {
    let Some(bind) = web else {
        return run_eval_run_in_child(config, base, output, presentation, upload);
    };
    // The plan stores absolute dataset paths, so resume and regrade re-bind
    // the same lock and repositories from any working directory.
    absolutize_dataset_paths(&mut config, base)?;
    let (bind_ids, tasks) = bind_fresh_suite_members(
        &mut config,
        #[cfg(unix)]
        acquired,
        #[cfg(unix)]
        None,
    )?;
    // A name selector can expand to multiple members, even when the selectors
    // themselves are unique. Plan every bound execution ID in selection order;
    // never use authored selectors as keys into the bound membership map.
    let ordered: Vec<&BoundHarborTask> = bind_ids
        .iter()
        .map(|id| {
            tasks
                .get(id)
                .ok_or_else(|| anyhow::anyhow!("member {id:?} was not bound"))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    warn_suite_unenforced_requests(ordered.iter().copied(), &config)?;
    let presenter = super::presenter::select(presentation, || eval_run_dashboard(output, &config))?;
    presenter.run_dir(output);
    let plan = aiperf_eval::runs::scheduler::plan_document(config, &ordered)?;
    let mut services = eval_run_services(&plan.config)?;
    services.progress = presenter.progress();
    services.live = presenter.live();
    // `--web` attaches after the plan exists — the observation run id binds
    // the plan digest — and before the suite starts: a viewer that cannot
    // bind refuses the run before any execution effect, never silently
    // dropping the requested surface.
    let _web_server = attach_web_observation(bind, output, &plan, &mut services)?;
    // Owned from here through the report, so no signal between the suite's
    // end and report assembly is treated as unowned.
    let _owner = super::shutdown::own_shutdown();
    let outcome = block_on_local(super::shutdown::cancel_on_shutdown(
        aiperf_eval::runs::scheduler::run_eval_run(output, plan, tasks, services),
    ))?;
    presenter.phase(super::progress::ProgressPhase::Report);
    presenter.release();
    let outcome = match outcome {
        Ok(outcome) => outcome,
        Err(error) => return eval_run_interrupted(error, output),
    };
    // The document path's `--upload` composition: the projection export is
    // implied, and a failed upload never changes the run's exit code.
    if upload.is_some() {
        return report_with_export(&outcome, true, upload);
    }
    report(&outcome)
}

/// Run one suite document's engine in the child and own the report tail.
///
/// The parent lowers the authored document into the strict request, keeps the
/// private values for the out-of-band handoff, spawns the exact current
/// executable, and folds the child's frames into the presenter. It acquires
/// nothing, binds nothing and plans nothing.
fn run_eval_run_in_child(
    config: EvalRunConfig,
    base: &Path,
    output: &Path,
    presentation: Presentation,
    upload: Option<&harbor_style::UploadRequest>,
) -> anyhow::Result<i32> {
    let projection = aiperf_eval::capture::execution_projection::lower(&config, output, base)
        .map_err(|error| {
            anyhow::anyhow!(
                "lowering the authored eval document into the execution request: {error}"
            )
        })?;
    let request = with_session_identity(EvalRunRequestV2 {
        protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
        // Named from the rest of this request by `with_session_identity`.
        session_id: String::new(),
        intent: EvalRunIntentV2::Run(EvalRunFreshIntentV2 {
            source: EvalRunAuthoredSourceV2::Document,
            execution: projection.fields,
            task_environment: projection.task_environment,
            private_inputs: projection.private_inputs,
        }),
        run_dir_ref: Some(projection.run_dir),
        base_ref: Some(projection.base),
        presentation: EvalRunPresentationV2 {
            ui: match presentation.ui {
                UiType::Dashboard => EvalRunUiV2::Dashboard,
                UiType::Simple => EvalRunUiV2::Simple,
                UiType::None => EvalRunUiV2::None,
            },
            is_explicit: presentation.is_explicit,
        },
        // This route is only taken without `--web`; the web surface's
        // pre-spawn listener reservation and post-`planned` projector
        // attachment are the web-specific slice.
        web: false,
    })?;
    let presenter = super::presenter::select(presentation, || eval_run_dashboard(output, &config))?;
    // Owned from here through the report, so no signal between the engine's end
    // and report assembly is treated as unowned.
    let _owner = super::shutdown::own_shutdown();
    let outcome = super::parent::drive_eval_child(super::parent::EvalChildSession {
        request: &request,
        private: &projection.private,
        run_location: output,
        presenter: presenter.as_ref(),
    });
    presenter.phase(super::progress::ProgressPhase::Report);
    presenter.release();
    let outcome = match outcome {
        Ok(outcome) => outcome,
        Err(error) => return eval_run_interrupted(error, output),
    };
    // The parent's own custody handle is retained across the whole report tail:
    // the location it acknowledged cannot be released and reused underneath the
    // pathname reads that follow.
    let _custody = outcome.custody;
    match outcome.terminal {
        EvalRunTerminalV2::Completed(completed) => {
            let eval_run = eval_run_outcome_from_terminal(&completed, output)?;
            if upload.is_some() {
                report_with_export(&eval_run, true, upload)
            } else {
                report(&eval_run)
            }
        }
        EvalRunTerminalV2::Failed(failed) => failed_terminal_disposition(&failed, output),
    }
}

/// The wire-stable eval-run outcome, rebuilt from the child's terminal.
///
/// The terminal is the only source: the parent holds no in-memory eval-run state,
/// and a terminal that does not carry what the report tail needs fails closed
/// rather than rendering a partially invented summary.
fn eval_run_outcome_from_terminal(
    completed: &EvalRunTerminalCompletedV2,
    run_dir: &Path,
) -> anyhow::Result<EvalRunOutcome> {
    let outcome = completed
        .outcome
        .as_ref()
        .context("the completed eval-run terminal carries no outcome document")?;
    let environment = match &outcome.environment {
        Some(entries) => Some(
            entries
                .iter()
                .map(|(task, document)| {
                    let disclosure: aiperf_eval::runs::scheduler::plan::EnvironmentDisclosure =
                        serde_json::from_value(serde_json::Value::Object(
                            document.document().clone(),
                        ))
                        .map_err(|error| {
                            anyhow::anyhow!(
                                "the terminal's environment disclosure for {task} is not the \
                                     suite's own document: {error}"
                            )
                        })?;
                    Ok((task.clone(), disclosure))
                })
                .collect::<anyhow::Result<BTreeMap<_, _>>>()?,
        ),
        None => None,
    };
    Ok(EvalRunOutcome {
        run_dir: run_dir.to_owned(),
        generation: outcome.generation,
        complete: outcome.complete,
        counts: aiperf_eval::runs::scheduler::EvalRunCounts {
            repetitions: outcome.counts.repetitions as usize,
            scored: outcome.counts.scored as usize,
            passed: outcome.counts.passed as usize,
            excluded: outcome.counts.excluded as usize,
            unscored: outcome.counts.unscored as usize,
            infrastructure_failed: outcome.counts.infrastructure_failed as usize,
            harness_fault: outcome.counts.harness_fault as usize,
            not_run: outcome.counts.not_run as usize,
        },
        results_sha256: outcome
            .results_sha256
            .clone()
            .context("the completed eval-run terminal carries no results digest")?,
        environment,
    })
}

/// The public disposition of a failed terminal.
///
/// The child's typed failure carries the class and the exit code; the parent
/// maps them onto the same public surface the in-process route produced, so an
/// operator shutdown keeps its resume guidance and a preparation or execution
/// failure keeps its code rather than collapsing into one generic status.
fn failed_terminal_disposition(
    failed: &EvalRunTerminalFailureV2,
    run_dir: &Path,
) -> anyhow::Result<i32> {
    let message = aiperf_core::model::exchange::redact::redact_diagnostic(failed.message.clone());
    if failed.class == EvalRunFailureClassV2::Interrupted {
        let _ = aiperf_core::terminal::output::emit_err(&format!(
            "aiperf: {message}; {}\n",
            super::progress::resume_command(run_dir)
        ));
        return Ok(failed.exit_code);
    }
    let _ = aiperf_core::terminal::output::emit_err(&format!("aiperf: {message}\n"));
    Ok(failed.exit_code)
}

/// The `--web` refusal text for a single-trial route with no live
/// observation adapter.
///
/// One owner for the sentence: the in-process refusal below and the engine
/// child's typed refusal (`child.rs`) both surface it, so keeping it here is
/// what makes the two routes say the same thing by construction rather than
/// by review.
pub(super) const WEB_SINGLE_TRIAL_REFUSAL: &str = "--web observes live multi-trial eval runs and live single-trial terminal runs; this is a \
     single-trial route with no live observation adapter — rerun without --web";

/// `--web` observes live multi-trial eval runs through the suite's observation adapter
/// and, on Unix, live single-trial terminal (externally driven) runs, whose
/// driver attaches its own observation in `run_terminal_inputs`. Every OTHER single-trial
/// route — the ordinary external and native direct executions — has no live
/// observation adapter (the retained `eval view` viewer covers suite and
/// terminal plans only), so the flag is refused rather than silently running
/// without the requested viewer.
pub(super) fn refuse_web_on_single_trial(web: bool) -> anyhow::Result<()> {
    if web {
        return Err(aiperf_core::terminal::output::usage_error(
            WEB_SINGLE_TRIAL_REFUSAL,
        ));
    }
    Ok(())
}

/// The retained-terminal fast paths (early re-emission, regrade) execute no
/// run: `--web` has nothing live to observe, so the flag is refused with a
/// pointer at the retained viewer rather than silently completing a
/// viewer-less re-emission.
#[cfg(unix)]
pub(super) fn refuse_web_on_retained_terminal(web: bool) -> anyhow::Result<()> {
    if web {
        return Err(aiperf_core::terminal::output::usage_error(
            "--web observes live runs; this single-trial route re-emits or regrades a completed \
             run's retained evidence without executing it, so there is nothing live to observe — \
             rerun without --web, or serve the retained view with `aiperf eval view <run-dir>`",
        ));
    }
    Ok(())
}

/// Whether the run directory's `plan.json` classifies as a retained
/// package-terminal plan — the marker of the early re-emission/regrade fast
/// paths. The classification read is bounded and no-follow and grants no
/// authority: a plan that cannot be read or classified is not terminal HERE
/// and falls through, so the owning fast path's own validated read reports
/// it (and an ordinary eval run plan is never refused by this gate).
#[cfg(unix)]
pub(super) fn is_retained_terminal_plan(run_dir: &Path) -> bool {
    let Ok(bytes) = read_bounded_eval_file(&run_dir.join("plan.json"), "plan.json") else {
        return false;
    };
    matches!(
        aiperf_eval::runs::run_plan::classification::classify_plan(&bytes),
        Ok(aiperf_eval::runs::run_plan::classification::PlanArtifactKind::Terminal)
    )
}

/// The `--web` observation pipeline attached to a suite's services: the
/// suite's `EvalRunEventV2` producer
/// ([`aiperf_eval::runs::scheduler::observe_v2::EvalRunEventProducer`]) encoding journal
/// and live callbacks onto a bounded in-process frame transport
/// ([`aiperf_eval::runs::scheduler::frame_channel`]), the projection [`Projector`], and
/// the loopback web server, whose drain task decodes and reduces the frames
/// into the `aiperf.eval.observe/1` envelopes the projector applies — the
/// wire path, with the projection queue, journal repair, routes, page and
/// security posture unchanged. The terminal presenter's observers and the
/// producer share the single `services.progress`/`services.live` slots
/// through a fan-out composite, so `--web` composes with every `--ui` mode
/// unchanged. Observation is a passive side-channel: it never changes
/// scheduling, scoring, stdout artifacts, or exit codes, and closing the tab
/// never cancels the run.
///
/// The returned server owns its runtime thread and keeps serving until it
/// is dropped at the end of the command's run scope (the printed guidance
/// says so; `aiperf eval view` reopens the finished run); the URL is printed
/// on stderr as soon as it binds. The run id is opaque and binds the run
/// directory's identity through the plan digest — never a reusable path
/// string. The wire frames carry the unstamped-0 `observed_at_ns` sentinel
/// by design: the serving edge stamps receipt time.
pub(super) fn attach_web_observation(
    bind: WebBind,
    run_dir: &Path,
    plan: &aiperf_eval::runs::scheduler::plan::EvalRunPlanDocument,
    services: &mut EvalRunServices,
) -> anyhow::Result<super::web::EvalWebServer> {
    let plan_digest = plan
        .digest()
        .context("digest the eval run plan for the observation run id")?;
    let run_id = format!("run-{plan_digest}");
    let queue = Arc::new(BoundedObservationQueue::new());
    let epoch = ObservationEpoch(0);
    // The run's wire transport: the producer encodes one frame per fact and
    // the server's drain decodes and reduces them into the projection's
    // envelopes. The web projection has no subtitle slot, so the producer's
    // is `None`.
    let (channel, receiver) = aiperf_eval::runs::scheduler::frame_channel::FrameChannel::new(
        aiperf_eval::runs::scheduler::frame_channel::FRAME_CHANNEL_CAPACITY,
    );
    let channel = Arc::new(channel);
    let producer = Arc::new(
        aiperf_eval::runs::scheduler::observe_v2::EvalRunEventProducer::new(
            channel.clone(),
            run_id.clone(),
            None,
        ),
    );
    let projector = Projector::new(
        RunIdentity {
            run_id: run_id.clone(),
            deployment: None,
        },
        epoch,
        web_capabilities(&plan.config),
        Arc::new(crate::ui::clock::SystemWallClock::new()),
    )
    .map_err(|error| anyhow::anyhow!("build the observation projection: {error}"))?;
    let server = super::web::EvalWebServer::for_live_run(
        bind,
        run_id,
        Arc::new(tokio::sync::Mutex::new(projector)),
        queue,
        receiver,
        &channel,
        // The live run directory is the journal repair source, bound to the
        // admitted plan digest: a dropped committed-class observation is
        // restored from a validated journal re-read, never left lost — and a
        // replaced directory fails repair closed instead of importing foreign
        // records under the admitted run id.
        Some(super::web::LiveRepairSource {
            run_dir,
            plan_digest: &plan_digest,
        }),
    )?;
    // A log line, not a raw stderr write: the presenter is already selected at
    // every call site, so a full-screen view may own the terminal, and a write
    // straight to stderr there lands on the screen at the cursor and corrupts
    // it. The console layer routes this to the view's log pane instead.
    //
    // The URL rides in the message rather than a `url = %…` field, unlike most
    // of this crate's events: the notice is a line an operator copies and the
    // docs print verbatim, and a field renders as `url=…` after the message,
    // which is not the line either promises.
    tracing::info!(
        "eval web viewer: {} (read-only; closing the tab never cancels the run; the viewer \
         stops when this command exits; `aiperf eval view {}` reopens the finished run)",
        server.url(),
        run_dir.display()
    );
    let progress: Vec<Arc<dyn EvalRunProgress>> = services
        .progress
        .take()
        .into_iter()
        .chain(std::iter::once(producer.clone() as Arc<dyn EvalRunProgress>))
        .collect();
    services.progress = Some(Arc::new(FanoutProgress(progress)));
    let live: Vec<Arc<dyn EvalRunLive>> = services
        .live
        .take()
        .into_iter()
        .chain(std::iter::once(producer as Arc<dyn EvalRunLive>))
        .collect();
    services.live = Some(Arc::new(FanoutLive(live)));
    Ok(server)
}

/// The `--web` capability map for a foreground eval run: durable lifecycle is
/// available, and settled model calls are available for the native agent. An
/// external agent's model evidence has no capture plane: every external route is an
/// uncaptured pass-through and reads `Unavailable{NotConfigured}` — never
/// live telemetry and never silently zero.
/// Live model/tool spans follow the agent kind: the native driver attaches
/// the trajectory-record span tap per trial, and an external agent never
/// produces live spans. The final report and validated trajectories are
/// custody-bound serving edges (available where descriptor-relative
/// run-directory custody exists, explicitly unsupported elsewhere); per-call
/// token deltas are pending their named slice with a typed reason; a
/// foreground run has no separate resource-release receipt. A capability
/// flag never turns absent samples into zero.
fn web_capabilities(config: &EvalRunConfig) -> CapabilityMap {
    let mut capabilities = CapabilityMap::default();
    capabilities.set(Capability::CommittedLifecycle, CapabilityStatus::Available);
    capabilities.set(
        Capability::SettledModelCalls,
        match config.agent.kind {
            AgentKind::Native => CapabilityStatus::Available,
            // An external agent's model route is its provider's own
            // environment: with the capture plane's authoring surface
            // removed, every external route is an uncaptured pass-through
            // and produces no settled evidence at all — never live
            // settled-call telemetry.
            AgentKind::External => {
                aiperf_eval::runs::scheduler::observe_trial::external_settled_capability()
            }
        },
    );
    capabilities.set(
        Capability::LiveModelToolSpans,
        aiperf_eval::runs::scheduler::observe_trial::live_span_capability(&config.agent.kind),
    );
    capabilities.set(
        Capability::TokenDeltas,
        CapabilityStatus::Pending {
            reason: TypedReason::new(
                ReasonCode::ProducerNotAttached,
                Some("per-call token deltas are an optional later extension; settled per-call usage only"),
            ),
        },
    );
    capabilities.set(
        // The publication watch emits ReportFinalized/ReportUnavailable and the
        // viewer reconciles to the authoritative report — a custody-bound
        // serving edge, so the capability is the platform's (available on
        // unix, explicitly unsupported where descriptor-relative run-directory
        // custody does not exist and the watch refuses closed).
        Capability::FinalReport,
        super::web::custody_serving_capability(),
    );
    capabilities.set(
        Capability::FinalTrajectory,
        match config.agent.kind {
            // The permissioned evidence route serves the validated trajectory
            // — a custody-bound serving edge, so the capability is the
            // platform's.
            AgentKind::Native => super::web::custody_serving_capability(),
            AgentKind::External => CapabilityStatus::Unsupported {
                reason: TypedReason::new(
                    ReasonCode::AgentKindUnsupported,
                    Some(
                        "an external agent's trajectory evidence is provider-dependent; it is not served by the evidence adapter",
                    ),
                ),
            },
        },
    );
    capabilities.set(
        Capability::ResourceRelease,
        CapabilityStatus::Unsupported {
            reason: TypedReason::new(
                ReasonCode::DeploymentUnsupported,
                Some("a foreground local run has no separate resource-release receipt"),
            ),
        },
    );
    capabilities
}

/// The composite journal observer for `--web` alongside `--ui`: the services
/// expose a single `progress` slot, so the terminal presenter's observer and
/// the web observation adapter fan out behind one `Arc`. Every target keeps
/// the observer contract — a cheap `is_enabled` and prompt, non-blocking
/// callbacks — and the composite holds no authority over the suite.
struct FanoutProgress(Vec<Arc<dyn EvalRunProgress>>);

impl EvalRunProgress for FanoutProgress {
    fn is_enabled(&self) -> bool {
        self.0.iter().any(|observer| observer.is_enabled())
    }

    fn replay(
        &self,
        repetitions: &[RepetitionKey],
        concurrency: usize,
        history: &[Vec<EvalJournalRecord>],
        records: &[EvalJournalRecord],
    ) {
        for observer in self.0.iter().filter(|observer| observer.is_enabled()) {
            observer.replay(repetitions, concurrency, history, records);
        }
    }

    fn appended(&self, seq: u64, event: EvalJournalEvent) {
        // One clone per additional enabled target; the last takes the
        // original, matching the single-observer cost when `--ui` is off.
        let mut enabled = self.0.iter().filter(|observer| observer.is_enabled());
        let Some(mut last) = enabled.next() else {
            return;
        };
        for observer in enabled {
            last.appended(seq, event.clone());
            last = observer;
        }
        last.appended(seq, event);
    }
}

/// The composite live observer; see [`FanoutProgress`].
struct FanoutLive(Vec<Arc<dyn EvalRunLive>>);

impl EvalRunLive for FanoutLive {
    fn stage(&self, key: &TrialKey, stage: aiperf_eval::model::wire::trial::stage::TrialStage) {
        for observer in &self.0 {
            observer.stage(key, stage);
        }
    }

    fn budget(&self, key: &TrialKey, budget: TrialBudgetObservation) {
        for observer in &self.0 {
            observer.budget(key, budget);
        }
    }

    fn model_call(&self, key: &TrialKey, call: ModelCallObservation) {
        for observer in &self.0 {
            observer.model_call(key, call);
        }
    }

    fn admission_paused(&self, is_paused: bool) {
        for observer in &self.0 {
            observer.admission_paused(is_paused);
        }
    }

    fn span_observer(
        &self,
        key: &TrialKey,
    ) -> Option<aiperf_results::agent::observe::TrajectoryRecordObserver> {
        // Spans are single-sink: the first member that drives a span tap
        // (the web observation adapter) provides it.
        self.0
            .iter()
            .find_map(|observer| observer.span_observer(key))
    }
}

/// Map an operator shutdown-signal cancellation to the single-task
/// interrupted exit code, printing the run directory's resume command on
/// stderr so every presentation mode reports it. Any other error propagates
/// unchanged.
pub(super) fn eval_run_interrupted(error: anyhow::Error, run_dir: &Path) -> anyhow::Result<i32> {
    let Some(message) = cancellation_message(&error, run_dir) else {
        return Err(error);
    };
    let _ = aiperf_core::terminal::output::emit_err(&message);
    match error.downcast_ref::<super::shutdown::OperatorShutdown>() {
        Some(shutdown) => Ok(shutdown.exit_code()),
        None => Err(error),
    }
}

/// The operator-shutdown line when `error` is the shutdown-signal
/// cancellation: the cause plus the run directory's resume command.
fn cancellation_message(error: &anyhow::Error, run_dir: &Path) -> Option<String> {
    error
        .downcast_ref::<super::shutdown::OperatorShutdown>()
        .map(|error| {
            format!(
                "aiperf: {error}; {}\n",
                super::progress::resume_command(run_dir)
            )
        })
}

/// The dashboard header's subtitle: the run directory's name and the
/// endpoint profile ids (user-chosen labels already printed in shareable
/// output, never hostnames).
pub(super) fn dashboard_subtitle<'a>(
    run_dir: &Path,
    profiles: impl Iterator<Item = &'a String>,
) -> String {
    let name = run_dir.file_name().map_or_else(
        || run_dir.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    );
    let profiles: Vec<&str> = profiles.map(String::as_str).collect();
    if profiles.is_empty() {
        name
    } else {
        format!("{name} · {}", profiles.join(" vs "))
    }
}

/// Where dashboard screenshots go: beside the run directory, never inside
/// it, so a screenshot cannot create the directory a fresh run must create.
pub(super) fn screenshot_dir(run_dir: &Path) -> PathBuf {
    let name = run_dir
        .file_name()
        .map_or_else(|| "eval-run".into(), |n| n.to_string_lossy().into_owned());
    run_dir
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(format!("{name}.screenshots"))
}

/// The observed run's identity for the dashboard's `EvalRunEventV2` frames.
///
/// The envelope names the observed run with one opaque identity string,
/// bounded and free of control characters. The dashboard presenter is
/// constructed before the eval run plan exists — deliberately, so a minutes-long
/// source acquisition is presented live — so the plan digest the `--web`
/// viewer binds is not available here. The in-process consumer binds exactly
/// one run in one process and never subscribes across processes, so the run
/// directory's own identity is the honest binding for it: hashed into the
/// envelope's bounded shape, never a reusable path string.
pub(super) fn eval_run_id(run_dir: &Path) -> String {
    use sha2::Digest as _;
    let absolute = std::path::absolute(run_dir).unwrap_or_else(|_| run_dir.to_owned());
    let digest = sha2::Sha256::digest(absolute.as_os_str().as_encoded_bytes());
    format!("run-{digest:x}")
}

/// Prints the eval run summary and maps it onto the exit code.
fn report(outcome: &EvalRunOutcome) -> anyhow::Result<i32> {
    report_with_export(outcome, false, None)
}

pub(super) fn report_with_export(
    outcome: &EvalRunOutcome,
    export_harbor: bool,
    upload: Option<&super::harbor_style::UploadRequest>,
) -> anyhow::Result<i32> {
    // Report assembly and export always complete; a shutdown signal during
    // them is held, as the run's own handlers held it before.
    let _owner = super::shutdown::own_shutdown();
    let reports_complete = match super::summary::finish_eval_run(outcome, export_harbor) {
        Ok(()) => true,
        Err(error) => {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "error: required eval run reports incomplete; trial evidence retained: {error}\n"
            ));
            false
        }
    };
    // The `eval run --upload` end-of-run composition (the oracle's documented
    // batch fallback): without a completed projection there is nothing to
    // upload, and a failed upload never changes the run's exit code.
    if reports_complete && let Some(request) = upload {
        super::summary::run_uploads(&outcome.run_dir, request);
    }
    tracing::info!(
        target: aiperf_core::config::logging::FILE_ONLY_TARGET,
        run_dir = %outcome.run_dir.display(),
        generation = outcome.generation,
        complete = outcome.complete,
        counts = ?outcome.counts,
        "eval run finished"
    );
    let mut document = serde_json::json!({
        "schema_version": "aiperf.eval.run-summary/1",
        "scope": "multi_trial",
        "run_dir": outcome.run_dir,
        "generation": outcome.generation,
        "complete": outcome.complete && reports_complete,
        "reports_complete": reports_complete,
        "counts": outcome.counts,
        "results_sha256": outcome.results_sha256,
    });
    if let Some(environment) = &outcome.environment {
        document["environment"] = serde_json::to_value(environment)?;
    }
    // The exit code is decided from final fields independently of the summary
    // write, so it is decided first and a failed stdout delivery must not
    // replace it with the runtime-failure 1. A would-be-success 0
    // still becomes 1 on a genuine write failure, because the
    // `aiperf.eval.run-summary/1` stdout JSON is the machine contract and an
    // undelivered one is not success.
    let summary = format!("{}\n", serde_json::to_string(&document)?);
    let delivered = aiperf_core::terminal::output::emit(&summary);
    if outcome.counts.harness_fault > 0 {
        return Ok(crate::common::clap_output::outcome_for_print(
            EXIT_HARNESS_FAULT,
            delivered,
        ));
    }
    if !outcome.complete || !reports_complete {
        // The JSON summary stays the machine contract; stderr carries the
        // recovery guidance for every presentation mode. A suite that
        // returned an outcome closed its journal, and `eval resume` only
        // re-assembles and re-reports a closed journal, so the recovery is a
        // new run (or more infrastructure retries), not a resume.
        if !outcome.complete {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "aiperf: eval run did not complete; {}\n",
                super::progress::closed_incomplete_guidance()
            ));
        }
        return Ok(crate::common::clap_output::outcome_for_print(
            EXIT_INFRASTRUCTURE,
            delivered,
        ));
    }
    Ok(crate::common::clap_output::outcome_for_print(0, delivered))
}

#[cfg(test)]
mod invocation_pin_tests {
    //! The dispatchers hand `aiperf::common::clap_output::invocation_argv` a hard-coded
    //! invocation path ("aiperf eval run") so usage lines carry the full
    //! command; pin each path against the clap leaf it re-parses so the
    //! two cannot drift.

    use clap::Parser;

    /// Pin one dispatcher's hard-coded invocation path against the clap
    /// leaf it re-parses: the leaf name must equal the path's tail.
    fn pin(command: clap::Command, path: &str) {
        let leaf = path.rsplit(' ').next().unwrap();
        assert_eq!(
            command.get_name(),
            leaf,
            "the clap leaf renamed; update the hard-coded invocation path {path:?}"
        );
    }

    #[test]
    fn run_resume_regrade_invocation_paths_match_their_clap_leaves() {
        pin(super::cli_command(), "aiperf eval run");
        pin(super::resume_command(), "aiperf eval resume");
        pin(super::regrade_command(), "aiperf eval regrade");
        // The usage line a parse failure prints must carry the full
        // invocation path, not just the leaf name.
        let error = super::EvalRunFlags::try_parse_from(
            crate::common::clap_output::invocation_argv("aiperf eval run", &["--bogus".to_owned()]),
        )
        .expect_err("a bogus flag is a usage error");
        assert!(
            error.to_string().contains("Usage: aiperf eval run"),
            "usage lines must carry the full invocation path: {error}"
        );
    }
}

#[cfg(test)]
mod presentation_tests {
    use super::*;

    /// The parent's retained request is built from the operation and the run
    /// location alone.
    ///
    /// This is what makes the parent cutover a cutover rather than a relocation
    /// of the same work: the request names the run root by an opaque reference,
    /// declares exactly that one private input, carries no fresh execution
    /// fields and no authored base, and asks for no web surface. Nothing here
    /// reads the recorded plan or the resolved configuration, so the parent
    /// cannot have acquired, bound or planned anything to build it.
    #[test]
    fn a_retained_request_carries_only_the_run_root_and_no_fresh_fields() {
        for operation in [EvalRunOperationV2::Resume, EvalRunOperationV2::Regrade] {
            let run_dir = Path::new("/tmp/retained-run");
            let (request, private) = retained_request(
                operation,
                run_dir,
                Presentation {
                    ui: UiType::None,
                    is_explicit: true,
                },
            )
            .expect("a retained operation lowers");
            assert_eq!(request.intent.operation(), operation);
            assert!(request.run_dir_ref.is_some());
            assert!(
                request.base_ref.is_none(),
                "a retained route resolves nothing against an authored document"
            );
            assert!(!request.web);
            assert_eq!(
                request.intent.private_inputs().to_vec(),
                vec![EvalRunPrivateInputRefV2::Field {
                    field: EvalRunPrivateFieldV2::RunDir,
                }],
                "a retained intent declares exactly the run root"
            );
            assert_eq!(
                private,
                vec![EvalRunPrivateValue::Field {
                    field: EvalRunPrivateFieldV2::RunDir,
                    value: EvalRunFieldValue::Path(run_dir.to_owned()),
                }],
                "the handoff carries exactly the value the intent declares"
            );
            // The request's own admission accepts it, so the child's strict
            // decode is not being handed a shape its own validator refuses.
            request
                .encode()
                .expect("the retained request is admissible");
        }
        assert!(
            retained_request(
                EvalRunOperationV2::Run,
                Path::new("/tmp/retained-run"),
                Presentation {
                    ui: UiType::None,
                    is_explicit: true,
                },
            )
            .is_err(),
            "a fresh run is not a retained session"
        );
    }

    /// The retained request's identities are derived, never minted: the run
    /// root is named by the same fixed reference a fresh lowering uses, and
    /// the session is named after the request's own content.
    ///
    /// Lowering the same operation twice yields the identical request, so the
    /// session identity is reproducible; a different operation or presentation
    /// names a different session; and the private location never reaches the
    /// request, so two run roots lower to the same frame and differ only in
    /// the out-of-band handoff.
    #[test]
    fn a_retained_request_names_its_session_and_run_root_without_entropy() {
        let lower = |operation, run_dir: &str, ui| {
            retained_request(
                operation,
                Path::new(run_dir),
                Presentation {
                    ui,
                    is_explicit: true,
                },
            )
            .expect("a retained operation lowers")
        };
        let (first, first_private) = lower(EvalRunOperationV2::Resume, "/tmp/run-a", UiType::None);
        let (again, _) = lower(EvalRunOperationV2::Resume, "/tmp/run-a", UiType::None);
        assert_eq!(
            first, again,
            "the same retained operation lowers identically"
        );
        assert_eq!(
            first.run_dir_ref.as_ref().map(EvalRunTokenV2::as_str),
            Some(RUN_DIR_TOKEN),
            "the run root is named by the fixed reference a fresh lowering uses"
        );
        let identity = first
            .session_id
            .strip_prefix("eval-")
            .expect("the session identity keeps its eval- marker");
        assert_eq!(identity.len(), 32, "{}", first.session_id);
        assert!(
            identity
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
            "{}",
            first.session_id
        );
        first.encode().expect("the named request is admissible");

        let (elsewhere, elsewhere_private) =
            lower(EvalRunOperationV2::Resume, "/tmp/run-b", UiType::None);
        assert_eq!(
            first, elsewhere,
            "the private location never reaches the request or its session identity"
        );
        assert_ne!(first_private, elsewhere_private);

        let (regrade, _) = lower(EvalRunOperationV2::Regrade, "/tmp/run-a", UiType::None);
        let (simple, _) = lower(EvalRunOperationV2::Resume, "/tmp/run-a", UiType::Simple);
        assert_ne!(first.session_id, regrade.session_id);
        assert_ne!(first.session_id, simple.session_id);
        assert_ne!(regrade.session_id, simple.session_id);
    }

    /// The session identity is a function of the rest of the request alone: a
    /// preassigned value is replaced, so naming is idempotent and a caller
    /// cannot smuggle a different identity through it.
    #[test]
    fn a_session_identity_is_a_function_of_the_rest_of_the_request() {
        let (request, _) = retained_request(
            EvalRunOperationV2::Regrade,
            Path::new("/tmp/retained-run"),
            Presentation {
                ui: UiType::Dashboard,
                is_explicit: false,
            },
        )
        .expect("a retained operation lowers");
        let mut preassigned = request.clone();
        preassigned.session_id = "eval-preassigned".to_owned();
        assert_eq!(
            with_session_identity(preassigned).expect("rename"),
            request,
            "naming replaces a preassigned identity with the content-derived one"
        );
        assert_eq!(
            with_session_identity(request.clone()).expect("rename"),
            request,
            "naming is idempotent"
        );
        let mut web = request.clone();
        web.web = true;
        assert_ne!(
            with_session_identity(web).expect("rename").session_id,
            request.session_id,
            "every request field participates in the identity"
        );
    }

    fn parse(args: &[&str]) -> Result<EvalRunFlags, clap::Error> {
        use clap::{CommandFactory, FromArgMatches};
        let matches = EvalRunFlags::command()
            .try_get_matches_from(std::iter::once("run").chain(args.iter().copied()))?;
        EvalRunFlags::from_arg_matches(&matches)
    }

    #[test]
    fn ui_flags_parse_in_both_modes_with_the_profile_spellings() {
        let explicit = |ui| Presentation {
            ui,
            is_explicit: true,
        };
        let config = parse(&["eval.yaml", "--ui", "dashboard"]).unwrap();
        assert_eq!(
            config.presentation.presentation(),
            explicit(UiType::Dashboard)
        );
        // Presentation flags are not shortcut flags: CONFIG mode accepts them.
        let matches = {
            use clap::CommandFactory;
            EvalRunFlags::command()
                .try_get_matches_from(["run", "eval.yaml", "-q"])
                .unwrap()
        };
        assert!(!matches.contains_id("shortcut"));
        let shortcut = parse(&["-d", "fixture", "--ui-type", "simple"]).unwrap();
        assert_eq!(
            shortcut.presentation.presentation(),
            explicit(UiType::Simple)
        );
        assert_eq!(
            parse(&["eval.yaml", "-q"])
                .unwrap()
                .presentation
                .presentation(),
            explicit(UiType::None)
        );
        assert!(parse(&["eval.yaml", "-q", "--ui", "simple"]).is_err());
        assert!(parse(&["eval.yaml", "--ui", "fancy"]).is_err());
        assert!(parse(&["eval.yaml", "--progress", "text"]).is_err());
        // Unset, it follows stdout: the dashboard on a terminal, simple
        // progress otherwise (the test harness's stdout is a pipe).
        let default = parse(&["eval.yaml"]).unwrap().presentation.presentation();
        assert!(!default.is_explicit);
        assert_eq!(
            default.ui,
            if crate::logging::console::stdout_is_terminal() {
                UiType::Dashboard
            } else {
                UiType::Simple
            }
        );
    }

    #[test]
    fn web_flag_parses_on_run_resume_and_regrade_and_composes_with_ui() {
        assert!(!parse(&["eval.yaml"]).unwrap().presentation.web);
        assert!(parse(&["eval.yaml", "--web"]).unwrap().presentation.web);
        assert!(parse(&["-d", "fixture", "--web"]).unwrap().presentation.web);
        // --web composes with every --ui mode; it is not a UI mode.
        let flags = parse(&["eval.yaml", "--web", "--ui", "simple"]).unwrap();
        assert!(flags.presentation.web);
        assert_eq!(
            flags.presentation.presentation(),
            Presentation {
                ui: UiType::Simple,
                is_explicit: true,
            }
        );
        assert!(
            parse(&["eval.yaml", "--web", "-q"])
                .unwrap()
                .presentation
                .web
        );
        // resume and regrade inherit the flag deliberately: both are suite
        // routes, so --web attaches there exactly as on run.
        let resume = EvalResumeFlags::try_parse_from(["resume", "run-dir", "--web"]).unwrap();
        assert!(resume.presentation.web);
        let regrade = EvalRegradeFlags::try_parse_from(["regrade", "run-dir", "--web"]).unwrap();
        assert!(regrade.presentation.web);
    }

    #[test]
    fn the_web_bind_defaults_to_loopback_and_an_ephemeral_port() {
        let flags = parse(&["eval.yaml", "--web"]).unwrap();
        let bind = flags.presentation.web().expect("--web asks for a viewer");
        assert_eq!(bind.host, "127.0.0.1");
        assert_eq!(bind.port, 0);
        // No --web, no bind: the two cannot disagree.
        assert!(parse(&["eval.yaml"]).unwrap().presentation.web().is_none());
    }

    #[test]
    fn the_web_bind_is_settable_and_requires_the_viewer() {
        let flags = parse(&[
            "eval.yaml",
            "--web",
            "--web-host",
            "192.0.2.10",
            "--web-port",
            "8080",
        ])
        .unwrap();
        let bind = flags.presentation.web().expect("--web asks for a viewer");
        assert_eq!(bind.host, "192.0.2.10");
        assert_eq!(bind.port, 8080);
        assert!(!bind.is_loopback());
        // A bind without the viewer it belongs to is a usage error, not a
        // silently ignored flag.
        for argv in [
            ["eval.yaml", "--web-host", "192.0.2.10"],
            ["eval.yaml", "--web-port", "8080"],
        ] {
            let error = parse(&argv).expect_err("a bind without --web is a usage error");
            assert_eq!(error.exit_code(), 2, "{argv:?}");
        }
    }

    #[test]
    fn required_reporting_failure_marks_suite_incomplete() {
        let dir = tempfile::tempdir().unwrap();
        for (complete, harness_fault, expected) in [
            (true, 0, EXIT_INFRASTRUCTURE),
            (false, 0, EXIT_INFRASTRUCTURE),
            (true, 1, EXIT_HARNESS_FAULT),
        ] {
            let counts = aiperf_eval::runs::scheduler::EvalRunCounts {
                harness_fault,
                ..Default::default()
            };
            let outcome = EvalRunOutcome {
                run_dir: dir.path().join("unreportable"),
                generation: 0,
                complete,
                counts,
                results_sha256: "ab".repeat(32),
                environment: None,
            };
            assert_eq!(report(&outcome).unwrap(), expected);
        }
    }
}

/// The `--web` observation attachment: fan-out composition, the capability
/// map, and the single-trial refusal.
#[cfg(test)]
mod web_observation_tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;

    /// A recording observer double for the fan-out composite.
    #[derive(Default)]
    struct Recording {
        enabled: AtomicBool,
        replays: Mutex<Vec<(usize, usize, usize, usize)>>,
        appended: Mutex<Vec<u64>>,
        stages: Mutex<usize>,
        budgets: Mutex<usize>,
        calls: Mutex<usize>,
        pauses: Mutex<Vec<bool>>,
    }

    impl Recording {
        fn enabled() -> Self {
            Self {
                enabled: AtomicBool::new(true),
                ..Self::default()
            }
        }
    }

    impl EvalRunProgress for Recording {
        fn is_enabled(&self) -> bool {
            self.enabled.load(Ordering::Relaxed)
        }

        fn replay(
            &self,
            repetitions: &[RepetitionKey],
            concurrency: usize,
            history: &[Vec<EvalJournalRecord>],
            records: &[EvalJournalRecord],
        ) {
            self.replays.lock().unwrap().push((
                repetitions.len(),
                concurrency,
                history.len(),
                records.len(),
            ));
        }

        fn appended(&self, seq: u64, _event: EvalJournalEvent) {
            self.appended.lock().unwrap().push(seq);
        }
    }

    impl EvalRunLive for Recording {
        fn stage(
            &self,
            _key: &TrialKey,
            _stage: aiperf_eval::model::wire::trial::stage::TrialStage,
        ) {
            *self.stages.lock().unwrap() += 1;
        }

        fn budget(&self, _key: &TrialKey, _budget: TrialBudgetObservation) {
            *self.budgets.lock().unwrap() += 1;
        }

        fn model_call(&self, _key: &TrialKey, _call: ModelCallObservation) {
            *self.calls.lock().unwrap() += 1;
        }

        fn admission_paused(&self, is_paused: bool) {
            self.pauses.lock().unwrap().push(is_paused);
        }
    }

    fn trial() -> RepetitionKey {
        RepetitionKey {
            endpoint_profile_id: "p".to_owned(),
            task_id: "t".to_owned(),
            repetition_index: 0,
        }
    }

    #[test]
    fn fanout_forwards_journal_and_live_callbacks_to_every_observer() {
        let first = Arc::new(Recording::enabled());
        let second = Arc::new(Recording::enabled());
        let progress = FanoutProgress(vec![
            first.clone() as Arc<dyn EvalRunProgress>,
            second.clone() as Arc<dyn EvalRunProgress>,
        ]);
        let live = FanoutLive(vec![
            first.clone() as Arc<dyn EvalRunLive>,
            second.clone() as Arc<dyn EvalRunLive>,
        ]);
        assert!(progress.is_enabled());
        let record = EvalJournalRecord {
            seq: 3,
            at_ns: 30,
            event: EvalJournalEvent::Closed { complete: true },
        };
        progress.replay(&[trial()], 2, &[vec![record]], &[]);
        progress.appended(4, EvalJournalEvent::Closed { complete: false });
        let key = TrialKey {
            repetition: trial(),
            trial_index: 0,
        };
        live.stage(
            &key,
            aiperf_eval::model::wire::trial::stage::TrialStage::Agent,
        );
        live.budget(&key, TrialBudgetObservation::default());
        live.model_call(&key, ModelCallObservation::default());
        live.admission_paused(true);
        for observer in [&first, &second] {
            assert_eq!(*observer.replays.lock().unwrap(), vec![(1, 2, 1, 0)]);
            assert_eq!(*observer.appended.lock().unwrap(), vec![4]);
            assert_eq!(*observer.stages.lock().unwrap(), 1);
            assert_eq!(*observer.budgets.lock().unwrap(), 1);
            assert_eq!(*observer.calls.lock().unwrap(), 1);
            assert_eq!(*observer.pauses.lock().unwrap(), vec![true]);
        }
    }

    #[test]
    fn fanout_skips_disabled_observers_and_reports_any_enabled() {
        let enabled = Arc::new(Recording::enabled());
        let disabled = Arc::new(Recording::default());
        let progress = FanoutProgress(vec![
            disabled.clone() as Arc<dyn EvalRunProgress>,
            enabled.clone() as Arc<dyn EvalRunProgress>,
        ]);
        assert!(progress.is_enabled());
        progress.appended(1, EvalJournalEvent::Closed { complete: true });
        assert!(disabled.appended.lock().unwrap().is_empty());
        assert_eq!(*enabled.appended.lock().unwrap(), vec![1]);
        enabled.enabled.store(false, Ordering::Relaxed);
        assert!(!progress.is_enabled());
        progress.appended(2, EvalJournalEvent::Closed { complete: true });
        assert_eq!(*enabled.appended.lock().unwrap(), vec![1]);
    }

    #[test]
    fn web_capabilities_match_the_availability_matrix() {
        let native: EvalRunConfig = serde_yaml::from_str(
            "schema: aiperf.eval/1\ndataset: {kind: instruction, instruction: test}\nendpoint_profiles: {p: {urls: [http://127.0.0.1:9/v1], model: m, streaming: true}}\nagent: {kind: native, preset: echo, limits: {model_calls: 1}}\n",
        )
        .unwrap();
        let capabilities = web_capabilities(&native);
        assert_eq!(
            capabilities.get(Capability::CommittedLifecycle),
            Some(&CapabilityStatus::Available)
        );
        assert_eq!(
            capabilities.get(Capability::SettledModelCalls),
            Some(&CapabilityStatus::Available)
        );
        // The native driver attaches the trajectory-record span tap per
        // trial: live model/tool spans are available, not pending.
        assert_eq!(
            capabilities.get(Capability::LiveModelToolSpans),
            Some(&CapabilityStatus::Available)
        );
        assert!(
            matches!(
                capabilities.get(Capability::TokenDeltas),
                Some(CapabilityStatus::Pending { .. })
            ),
            "TokenDeltas must be pending with a typed reason"
        );
        // The publication watch + evidence route serve both on unix; off unix
        // descriptor-relative run-directory custody does not exist, both
        // serving edges refuse closed, and the capabilities say so instead of
        // advertising reads the platform never performs.
        for capability in [Capability::FinalReport, Capability::FinalTrajectory] {
            #[cfg(unix)]
            assert!(
                matches!(
                    capabilities.get(capability),
                    Some(CapabilityStatus::Available)
                ),
                "{capability:?} must be available once the report/evidence serving is attached"
            );
            #[cfg(not(unix))]
            assert!(
                matches!(
                    capabilities.get(capability),
                    Some(CapabilityStatus::Unsupported {
                        reason: TypedReason {
                            code: ReasonCode::DeploymentUnsupported,
                            ..
                        }
                    })
                ),
                "{capability:?} must be unsupported where descriptor-relative custody does not exist"
            );
        }
        assert!(
            matches!(
                capabilities.get(Capability::ResourceRelease),
                Some(CapabilityStatus::Unsupported { .. })
            ),
            "a foreground run has no resource-release receipt"
        );
        // An external agent's model calls are its provider's own environment:
        // with the capture plane's authoring surface removed, every external
        // route is an uncaptured pass-through and has no settled evidence at
        // all (NotConfigured), never silently zero.
        let external: EvalRunConfig = serde_yaml::from_str(
            "schema: aiperf.eval/1\ndataset: {kind: instruction, instruction: test}\nendpoint_profiles: {p: {urls: [http://127.0.0.1:9/v1], model: m, streaming: true}}\nagent: {kind: external, model_binding: binding.toml}\n",
        )
        .unwrap();
        let capabilities = web_capabilities(&external);
        assert!(
            matches!(
                capabilities.get(Capability::SettledModelCalls),
                Some(CapabilityStatus::Unavailable {
                    reason: TypedReason {
                        code: ReasonCode::NotConfigured,
                        ..
                    }
                })
            ),
            "an uncaptured external route has no settled evidence: {:?}",
            capabilities.get(Capability::SettledModelCalls)
        );
        // An external agent's model route is its provider's own environment:
        // it never produces live spans.
        assert!(
            matches!(
                capabilities.get(Capability::LiveModelToolSpans),
                Some(CapabilityStatus::Unsupported {
                    reason: TypedReason {
                        code: ReasonCode::AgentKindUnsupported,
                        ..
                    }
                })
            ),
            "external agents never produce live spans"
        );
        // An external agent's trajectory evidence is provider-dependent on
        // every platform: unsupported by agent kind, never by omission.
        assert!(
            matches!(
                capabilities.get(Capability::FinalTrajectory),
                Some(CapabilityStatus::Unsupported {
                    reason: TypedReason {
                        code: ReasonCode::AgentKindUnsupported,
                        ..
                    }
                })
            ),
            "an external agent's trajectory evidence is never served"
        );
    }

    #[test]
    fn web_is_refused_on_single_trial_routes() {
        if crate::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(web_is_refused_on_single_trial_routes)
            ),
            &[],
        ) {
            return;
        }
        refuse_web_on_single_trial(false).unwrap();
        let error = refuse_web_on_single_trial(true).unwrap_err();
        assert!(aiperf_core::terminal::output::is_usage_error(&error));
        assert!(error.to_string().contains("--web"));

        // The document route refuses after acquisition classifies the run as
        // single-trial, before any execution effect.
        let job = tempfile::tempdir().unwrap();
        let config_path = job.path().join("eval.yaml");
        std::fs::write(
            &config_path,
            "schema: aiperf.eval/1\ndataset: {kind: instruction, instruction: test}\nendpoint_profiles: {p: {urls: [http://127.0.0.1:9/v1], model: m, streaming: true}}\nagent: {kind: native, preset: echo, limits: {model_calls: 1}, sampling: {temperature: 0.7, max_output_tokens: 128}}\n",
        )
        .unwrap();
        let output = job.path().join("out");
        let error = run_document(
            &config_path,
            &output,
            Presentation {
                ui: UiType::None,
                is_explicit: true,
            },
            Some(WebBind::default()),
            &harbor_style::ShortcutFlags::default(),
            None,
            |config, _, _| task_provider(config),
        )
        .unwrap_err();
        assert!(
            aiperf_core::terminal::output::is_usage_error(&error),
            "{error:#}"
        );
        assert!(format!("{error:#}").contains("--web"), "{error:#}");
        assert!(!output.exists());
    }
}

pub(super) fn block_on_local<T>(future: impl std::future::Future<Output = T>) -> anyhow::Result<T> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    Ok(LocalSet::new().block_on(&runtime, future))
}

/// The in-memory fault-matrix provider's state, in a
/// `fake-container-runtime` build with [`FAKE_RUNTIME_ENV`] set.
#[cfg(feature = "fake-container-runtime")]
fn fake_container_state()
-> anyhow::Result<Option<std::sync::Arc<aiperf_eval::runs::trial::fake::FakeContainerState>>> {
    let Some(path) = std::env::var_os(FAKE_RUNTIME_ENV) else {
        return Ok(None);
    };
    let bytes = read_bounded_eval_file(Path::new(&path), "fake container runtime script")?;
    let script: aiperf_eval::runs::trial::fake::FakeScript =
        serde_json::from_slice(&bytes).with_context(|| format!("parsing {FAKE_RUNTIME_ENV}"))?;
    tracing::warn!(
        "{FAKE_RUNTIME_ENV} is set: this command runs on the in-memory fake container runtime, not Docker"
    );
    Ok(Some(
        aiperf_eval::runs::trial::fake::FakeContainerState::new(script),
    ))
}

/// The suite's services: the Docker daemon, or — in a
/// `fake-container-runtime` build with [`FAKE_RUNTIME_ENV`] set — the
/// in-memory fault-matrix provider.
pub(super) fn eval_run_services(config: &EvalRunConfig) -> anyhow::Result<EvalRunServices> {
    if super::runtime_selection::is_kubernetes(config) {
        return Ok(aiperf_eval::runs::scheduler::services::task_services(
            config,
            super::runtime_selection::source(config)?,
        ));
    }
    #[cfg(feature = "fake-container-runtime")]
    if let Some(state) = fake_container_state()? {
        return Ok(aiperf_eval::runs::scheduler::services::fake_services(
            config, state,
        ));
    }
    Ok(aiperf_eval::runs::scheduler::services::docker_services(
        config,
        super::runtime_selection::docker_source()?,
    ))
}

pub(super) fn task_provider(config: &EvalRunConfig) -> anyhow::Result<LocalProvider> {
    if super::runtime_selection::is_kubernetes(config) {
        return Ok(LocalProvider::Task(super::runtime_selection::source(
            config,
        )?));
    }
    local_provider()
}

/// The provider `eval images` and `eval eligibility` run on: the Docker
/// daemon, or the fake under [`FAKE_RUNTIME_ENV`] as for a suite.
pub(super) fn local_provider() -> anyhow::Result<LocalProvider> {
    #[cfg(feature = "fake-container-runtime")]
    if let Some(state) = fake_container_state()? {
        return Ok(LocalProvider::Fake(state));
    }
    Ok(LocalProvider::Task(
        super::runtime_selection::docker_source()?,
    ))
}

/// Joins relative `dataset.lock`, `dataset.repositories` and
/// `sandbox.image_ledger` paths onto the configuration file's directory and
/// makes them absolute.
pub(super) fn absolutize_dataset_paths(
    config: &mut EvalRunConfig,
    base: &Path,
) -> anyhow::Result<()> {
    if let Some(ledger) = config
        .sandbox
        .as_mut()
        .and_then(|sandbox| sandbox.image_ledger.as_mut())
    {
        *ledger = std::path::absolute(base.join(&*ledger))
            .with_context(|| format!("resolving sandbox.image_ledger {}", ledger.display()))?;
    }
    if let Some(source_cache) = config
        .sandbox
        .as_mut()
        .and_then(|sandbox| sandbox.source_cache.as_mut())
    {
        *source_cache = std::path::absolute(base.join(&*source_cache)).with_context(|| {
            format!("resolving sandbox.source_cache {}", source_cache.display())
        })?;
    }
    if let Some(sandbox) = config.sandbox.as_mut() {
        for overlay in &mut sandbox.extra_docker_compose {
            *overlay = std::path::absolute(base.join(&*overlay))
                .context("resolving sandbox.extra_docker_compose")?;
        }
    }
    if let Some(placement) = config
        .sandbox
        .as_mut()
        .and_then(|sandbox| sandbox.kubernetes.as_mut())
    {
        placement.prepared_images = std::path::absolute(base.join(&placement.prepared_images))
            .context("resolving sandbox.kubernetes.prepared_images")?;
        // Publication runs from the trusted client, where the configuration
        // file is, never from the run's `base` — which is `/` on the suite and
        // resume paths that bind members without a configuration directory.
        if let Some(publication) = placement.image_publication.as_mut() {
            publication.credentials = std::path::absolute(base.join(&publication.credentials))
                .context("resolving sandbox.kubernetes.image_publication.credentials")?;
        }
    }
    if let DatasetConfig::Openlab { overlay, .. } = &mut config.dataset {
        *overlay = std::path::absolute(base.join(&*overlay))
            .with_context(|| format!("resolving dataset.overlay {}", overlay.display()))?;
    }
    if let DatasetConfig::Harbor {
        lock, repositories, ..
    } = &mut config.dataset
    {
        *lock = std::path::absolute(base.join(&*lock))
            .with_context(|| format!("resolving dataset.lock {}", lock.display()))?;
        for path in repositories.values_mut() {
            *path = std::path::absolute(base.join(&*path))
                .with_context(|| format!("resolving dataset repository {}", path.display()))?;
        }
    }
    Ok(())
}

/// Binds every selected member of a suite configuration (absolute paths),
/// keyed by the member's execution id (its authored name, ordinal-qualified
/// when the selection repeats a name), and returns the ids in bind order.
pub(super) fn bind_suite_members(
    config: &EvalRunConfig,
    #[cfg(unix)] acquired: Option<super::shortcut_sources::AcquiredHarborMembers>,
    #[cfg(unix)] progress: Option<&dyn aiperf_eval::source::AcquisitionProgress>,
) -> anyhow::Result<(Vec<String>, BTreeMap<String, BoundHarborTask>)> {
    let (ids, tasks) = index_suite_members(bind_with_images(
        config,
        Path::new("/"),
        TaskPreparationPurpose::Execution,
        None,
        #[cfg(unix)]
        acquired,
        #[cfg(unix)]
        progress,
    )?)?;
    Ok((ids, tasks))
}

/// Bind one fresh suite's members, in the plan's own execution-id order.
///
/// Open Lab and Harbor/document datasets bind through different owners — an
/// overlay descriptor versus an acquired lock selection — but the *composition*
/// is one thing, so the in-process parent and the `--execute-eval-v2` child
/// both call this rather than each keeping a copy that can drift. The caller
/// must already have absolutized the dataset paths against the authored base.
pub(super) fn bind_fresh_suite_members(
    config: &mut EvalRunConfig,
    #[cfg(unix)] acquired: Option<super::shortcut_sources::AcquiredHarborMembers>,
    #[cfg(unix)] progress: Option<&dyn aiperf_eval::source::AcquisitionProgress>,
) -> anyhow::Result<(Vec<String>, BTreeMap<String, BoundHarborTask>)> {
    if !matches!(&config.dataset, DatasetConfig::Openlab { .. }) {
        return bind_suite_members(
            config,
            #[cfg(unix)]
            Some(acquired.context("missing original eval run imports")?),
            #[cfg(unix)]
            progress,
        );
    }
    let mut bound = aiperf_eval::execution::task::openlab::bind(config, Path::new("/"))?;
    if config.run.is_none() {
        let mut run = config.run_or_default();
        run.retry.max_trials = u32::from(bound.maximum_attempts);
        config.run = Some(run);
    }
    // Open Lab binds through the same plan-recorded posture as Harbor runs:
    // an authored `sandbox.offline_images` binds the daemon-local guarantee
    // here too, so fresh and resumed runs agree.
    restore_offline_image_posture(config, &mut bound.tasks);
    attach_images(config, Path::new("/"), &mut bound.tasks)?;
    // Open Lab overlay ids are unique (configuration refuses duplicates),
    // so the execution id is the authored id.
    let ids = bound
        .tasks
        .iter()
        .map(|task| task.manifest.name.clone())
        .collect::<Vec<_>>();
    let tasks = bound
        .tasks
        .into_iter()
        .map(|task| (task.manifest.name.clone(), task))
        .collect();
    Ok((ids, tasks))
}

/// Binds the recorded plan's members for a resume or regrade: the same
/// re-acquisition and admission as a fresh bind, with the recorded run's
/// image posture restored rather than re-derived fresh. A saved explicit
/// offline record (`sandbox.offline_images: true`, stamped by the shortcut
/// `--offline` run) re-binds every member's offline image guarantee, and a
/// Harbor run whose plan carries no `sandbox.image_ledger` keeps its lazy
/// deferral: deferrable image-default workdirs are observed from each
/// trial's provisioned image instead of being re-resolved before the suite
/// reads its journal, so members with no remaining trials never re-resolve
/// anything.
///
/// Shared by the in-process route and the `--execute-eval-v2` child's retained
/// routes, so the two cannot drift on the recorded image posture.
pub(super) fn bind_suite_members_for_resume(
    config: &EvalRunConfig,
    #[cfg(unix)] acquired: Option<super::shortcut_sources::AcquiredHarborMembers>,
    #[cfg(unix)] progress: Option<&dyn aiperf_eval::source::AcquisitionProgress>,
) -> anyhow::Result<(Vec<String>, BTreeMap<String, BoundHarborTask>)> {
    let (ids, tasks) = index_suite_members(bind_for_resume(
        config,
        #[cfg(unix)]
        acquired,
        #[cfg(unix)]
        progress,
    )?)?;
    Ok((ids, tasks))
}

/// The resume/regrade binding tail: restore the recorded image posture, then
/// attach the recorded images and resolve workdirs the way the recorded run
/// prepared them.
fn bind_for_resume(
    config: &EvalRunConfig,
    #[cfg(unix)] acquired: Option<super::shortcut_sources::AcquiredHarborMembers>,
    #[cfg(unix)] progress: Option<&dyn aiperf_eval::source::AcquisitionProgress>,
) -> anyhow::Result<Vec<BoundHarborTask>> {
    let mut tasks = bind_members(
        config,
        Path::new("/"),
        None,
        #[cfg(unix)]
        acquired,
        #[cfg(unix)]
        progress,
    )?;
    // The offline posture must bind before any image work: a pre-plan
    // preparation (a Compose topology's workdir or an unprepared separate
    // verifier) honors it exactly as the fresh offline run's did.
    restore_offline_image_posture(config, &mut tasks);
    prepare_bound_programs(
        config,
        tasks,
        TaskPreparationPurpose::Execution,
        |bindings| {
            attach_recorded_images(config, Path::new("/"), bindings)?;
            let provider = task_provider(config)?;
            if recorded_run_defers_workdirs(config) {
                let docker_ops = config.run_or_default().concurrency.docker_ops as usize;
                resolve_task_workdirs_concurrent(bindings, &provider, docker_ops)
            } else {
                resolve_task_workdirs(bindings, &provider)
            }
        },
    )
}

/// Binds the recorded offline image posture: `sandbox.offline_images: true`
/// — authored directly in the document or stamped by a shortcut `--offline`
/// run — is the only source of the offline image guarantee, bound on a fresh
/// run and restored on resume or regrade (daemon-local acquisition; a
/// confirmed miss is an offline-labeled refusal, never a network attempt).
/// `dataset.fetch` is the source-acquisition policy and defaults to false,
/// so it must not imply an image policy: an ordinary online document that
/// never authored the field runs and resumes with ordinary online image
/// acquisition.
fn restore_offline_image_posture(config: &EvalRunConfig, tasks: &mut [BoundHarborTask]) {
    let offline = config
        .sandbox
        .as_ref()
        .and_then(|sandbox| sandbox.offline_images)
        .unwrap_or(false);
    if !offline {
        return;
    }
    tracing::info!(
        "binding the recorded offline image policy: image acquisition is daemon-local only"
    );
    for task in tasks.iter_mut() {
        task.set_offline_images(true);
    }
}

/// Whether the run prepares its images per trial: a Harbor suite whose
/// plan carries no `sandbox.image_ledger` claims no pinned prepared-image
/// identity, so deferrable image-default workdirs are observed from each
/// trial's provisioned image and only the non-deferrable preparations
/// (Compose-topology workdirs and unprepared separate verifiers) resolve up
/// front — the fresh bind and a resume agree on this. A recorded ledger
/// remains an explicit pinning promise: its prepared images attach and their
/// workdirs resolve up front.
fn recorded_run_defers_workdirs(config: &EvalRunConfig) -> bool {
    matches!(&config.dataset, DatasetConfig::Harbor { .. })
        && config
            .sandbox
            .as_ref()
            .and_then(|sandbox| sandbox.image_ledger.as_ref())
            .is_none()
}

/// Index the whole bound selection with its owning ordinal-qualified execution IDs.
pub(super) fn index_suite_members(
    bound: Vec<BoundHarborTask>,
) -> anyhow::Result<(Vec<String>, BTreeMap<String, BoundHarborTask>)> {
    let ids = aiperf_eval::model::wire::task::identity::execution_task_ids(
        bound
            .iter()
            .map(|task| (task.manifest.name.as_str(), task.manifest.ordinal)),
    );
    let tasks: BTreeMap<String, BoundHarborTask> =
        ids.iter().cloned().zip(bound).collect::<BTreeMap<_, _>>();
    anyhow::ensure!(
        tasks.len() == ids.len(),
        "task execution ids are not distinct; the bound members would collapse"
    );
    Ok((ids, tasks))
}

/// Applies the provider's public and secret environment (base URL, model,
/// credential, and the task-local instruction) to every bound suite member
/// for `agent.provider`. A no-op for native or authored-command agents.
fn apply_provider_environment_to_bindings<'a>(
    config: &EvalRunConfig,
    tasks: impl IntoIterator<Item = &'a mut BoundHarborTask>,
    snapshot: &BTreeMap<String, String>,
) -> anyhow::Result<()> {
    let mut tasks = tasks.into_iter().collect::<Vec<_>>();
    if config.agent.kind != AgentKind::External {
        // Native shell agents consume MCP metadata and discover skills inside
        // their opened task through the shared trial lifecycle. They do not
        // run installed-provider registration or expose HTTP header secrets.
        return Ok(());
    }
    let agent = config.agent.external()?;
    for task in &tasks {
        aiperf_eval::execution::environment::provider_registration::check_task_registration_support(
            agent.provider,
            agent.version,
            task.inputs.mcp_servers(),
            task.inputs.skills_dir(),
        )
        .map_err(anyhow::Error::msg)?;
    }
    let Some(provider) = agent.provider else {
        return Ok(());
    };
    // The captured provider arm had the installed CLI's base URL
    // overridden to the sidecar listener's fixed in-namespace address; the
    // `capture.model_listener` authoring surface is removed, so no override
    // can be configured and every provider run takes the direct environment.
    let (environment, secret) =
        aiperf_eval::runs::external_agent::run::resolve_provider_environment(config)?;
    for task in &mut tasks {
        // The task's authored MCP servers and skills directory register
        // through the public environment; header credentials resolve now —
        // before provisioning, as Harbor resolves `mcp_header_env` before
        // environment setup — from the admitted task environment first, then
        // the trusted host's process environment (the layering
        // `resolve_task_environment` applies), and ride the secret seam.
        let registration =
            aiperf_eval::execution::environment::provider_registration::task_registration(
                provider,
                task.inputs.mcp_servers(),
                task.inputs.skills_dir(),
            );
        let mut environment = environment.clone();
        environment.extend(registration.environment);
        environment.insert(
            aiperf_eval::runs::external_agent::provider::INSTRUCTION_VARIABLE.to_owned(),
            task.inputs.instruction.clone(),
        );
        let mut task_secret = secret.clone();
        let resolution =
            aiperf_eval::execution::environment::provider_registration::resolve_mcp_header_templates(
                &registration.header_templates,
                |name| {
                    config
                        .task_environment
                        .get(name)
                        .map(|value| value.exposed().to_owned())
                        .or_else(|| snapshot.get(name).cloned())
                },
            )
            .map_err(anyhow::Error::msg)?;
        task_secret.extend(resolution.carriers);
        task.inputs.set_provider_environment(
            provider,
            agent.version.map(str::to_owned),
            environment,
            task_secret,
            resolution.secrets,
        );
    }
    Ok(())
}

fn task_lookup_snapshot() -> BTreeMap<String, String> {
    std::env::vars_os()
        .filter_map(|(name, value)| Some((name.into_string().ok()?, value.into_string().ok()?)))
        .collect()
}

/// Host call-site intent; reference/image-only utilities do not prepare Agent credentials.
#[derive(Clone, Copy)]
pub(super) enum TaskPreparationPurpose {
    /// Original Agent execution ingress, including its selected provider layer.
    Execution,
    /// Image/reference-only utility, without model/provider credential resolution.
    WithoutAgent,
}

/// Apply the owning provider-free verification-policy check for one execution
/// ingress. Image/reference-only utilities do not call this boundary.
pub(super) fn validate_execution_verification_policy(
    config: &EvalRunConfig,
    tasks: &[BoundHarborTask],
) -> anyhow::Result<()> {
    let Some(sandbox) = config.sandbox.as_ref() else {
        return Ok(());
    };
    for task in tasks {
        aiperf_eval::execution::task::policy::attempt_networks(task, sandbox)
            .map_err(|error| anyhow::anyhow!(error))?;
    }
    Ok(())
}

/// Prepare every original ordinal before image effects, then retain the actual facts.
/// The already-resolved first binding is moved, never resolved a second time.
pub(super) fn prepare_bound_programs(
    config: &EvalRunConfig,
    tasks: Vec<BoundHarborTask>,
    purpose: TaskPreparationPurpose,
    images: impl FnOnce(&mut [BoundHarborTask]) -> anyhow::Result<()>,
) -> anyhow::Result<Vec<BoundHarborTask>> {
    // The owning verification-policy check is provider-free. Run it at the
    // shared execution-preparation boundary so direct and shortcut ingress
    // both refuse before workdir resolution or any other image effect.
    if matches!(purpose, TaskPreparationPurpose::Execution) {
        validate_execution_verification_policy(config, &tasks)?;
    }
    let snapshot = task_lookup_snapshot();
    let mut lengths = Vec::with_capacity(tasks.len());
    let mut bindings = Vec::new();
    for task in tasks {
        let mut selected = task.into_program_bindings()?;
        for binding in selected.iter_mut().skip(1) {
            binding.resolve_task_environment(config, |name| snapshot.get(name).cloned())?;
            binding.bind_timeout_multipliers(config.run_or_default().timeout_multipliers)?;
        }
        lengths.push(selected.len());
        bindings.extend(selected);
    }
    if matches!(purpose, TaskPreparationPurpose::Execution) {
        apply_provider_environment_to_bindings(config, bindings.iter_mut(), &snapshot)?;
    }
    images(&mut bindings)?;
    let mut bindings = bindings.into_iter();
    lengths
        .into_iter()
        .map(|length| {
            BoundHarborTask::from_prepared_bindings(bindings.by_ref().take(length).collect())
                .map_err(anyhow::Error::from)
        })
        .collect()
}

/// Binds the selected members (each admitted and bound to `keyless` for an
/// external agent, as [`bind_harbor_members`]) and attaches their
/// `sandbox.image_ledger` images (the ledger path joined onto `base`),
/// refusing any ledger entry that modifies the published image. Reference-only
/// Harbor preparation consumes original acquired V1/V2 members through the shared
/// pure binding entrance; ordinary Agent execution retains its admission checks.
pub(super) fn bind_with_images(
    config: &EvalRunConfig,
    base: &Path,
    purpose: TaskPreparationPurpose,
    keyless: Option<&KeylessExternalDriverEndpoint>,
    #[cfg(unix)] acquired: Option<super::shortcut_sources::AcquiredHarborMembers>,
    #[cfg(unix)] progress: Option<&dyn aiperf_eval::source::AcquisitionProgress>,
) -> anyhow::Result<Vec<BoundHarborTask>> {
    let mut tasks = match (&config.dataset, purpose) {
        #[cfg(unix)]
        (DatasetConfig::Harbor { .. }, TaskPreparationPurpose::WithoutAgent) => {
            let acquired = match acquired {
                Some(acquired) => acquired,
                None => acquire_harbor_members(config, base, progress)?,
            };
            super::shortcut_sources::bind_preparation_acquired(config, base, acquired)?
        }
        _ => bind_members(
            config,
            base,
            keyless,
            #[cfg(unix)]
            acquired,
            #[cfg(unix)]
            progress,
        )?,
    };
    // The offline posture binds before any image work, exactly as on resume:
    // an authored `sandbox.offline_images: true` is the same explicit opt-in
    // the shortcut `--offline` stamps, and a fresh document run honors it
    // from image admission onward.
    restore_offline_image_posture(config, &mut tasks);
    prepare_bound_programs(config, tasks, purpose, |bindings| {
        attach_images(config, base, bindings)
    })
}

/// Binds the selected members (each admitted and bound to `keyless` for an
/// external agent, as [`bind_harbor_members`]), without any image attachment
/// or workdir resolution.
fn bind_members(
    config: &EvalRunConfig,
    base: &Path,
    keyless: Option<&KeylessExternalDriverEndpoint>,
    #[cfg(unix)] acquired: Option<super::shortcut_sources::AcquiredHarborMembers>,
    #[cfg(unix)] progress: Option<&dyn aiperf_eval::source::AcquisitionProgress>,
) -> anyhow::Result<Vec<BoundHarborTask>> {
    Ok(match &config.dataset {
        DatasetConfig::Openlab { .. } => {
            if keyless.is_some() {
                anyhow::bail!("Open Lab overlays run native agents, not a keyless external agent");
            }
            aiperf_eval::execution::task::openlab::bind(config, base)?.tasks
        }
        #[cfg(unix)]
        _ => match acquired {
            Some(acquired) => bind_harbor_acquired(config, base, acquired, keyless)?,
            None => bind_harbor_members(config, base, keyless, progress)?,
        },
        #[cfg(not(unix))]
        _ => bind_harbor_members(config, base, keyless)?,
    })
}

fn attach_images(
    config: &EvalRunConfig,
    base: &Path,
    tasks: &mut [BoundHarborTask],
) -> anyhow::Result<()> {
    publish_missing_task_images(config, base, tasks)?;
    attach_recorded_images(config, base, tasks)?;
    let provider = task_provider(config)?;
    // A ledgerless Harbor run is lazy: the fresh bind keeps the same
    // deferral resume keeps, so a fresh run and its resume resolve the same
    // workdirs — only the non-deferrable preparations (a Compose topology's
    // unauthored workdir, an unprepared separate verifier) resolve up front,
    // and deferrable image-default workdirs are observed from each trial's
    // provisioned image. A recorded `sandbox.image_ledger` remains an
    // explicit pinning promise whose attached images resolve eagerly.
    if recorded_run_defers_workdirs(config) {
        let docker_ops = config.run_or_default().concurrency.docker_ops as usize;
        resolve_task_workdirs_concurrent(tasks, &provider, docker_ops)
    } else {
        resolve_task_workdirs(tasks, &provider)
    }
}

/// Publishes the selected task images this run needs and the manifest lacks.
///
/// This is the lazy half of task-image publication, and it is the only place a
/// Kubernetes run reaches a registry to write: with
/// `sandbox.kubernetes.image_publication` authored, a task the manifest does
/// not already cover is acquired locally and published now, and the entry is
/// appended to the manifest before the run reads it. A resumed run therefore
/// reuses what its predecessor published instead of pushing again, and the
/// manifest is written only from entries this command actually retained — a
/// failure is reported, never papered over with an entry that was not read
/// back from the registry.
///
/// Absent the section, nothing is published and a task the manifest does not
/// cover is refused by [`attach_recorded_images`], exactly as before.
fn publish_missing_task_images(
    config: &EvalRunConfig,
    base: &Path,
    tasks: &mut [BoundHarborTask],
) -> anyhow::Result<()> {
    let Some(kubernetes) = config
        .sandbox
        .as_ref()
        .and_then(|sandbox| sandbox.kubernetes.as_ref())
    else {
        return Ok(());
    };
    let Some(publication) = kubernetes.image_publication.as_ref() else {
        return Ok(());
    };
    let manifest_path = base.join(&kubernetes.prepared_images);
    let manifest = match manifest_path.exists() {
        true => {
            let bytes = aiperf_eval::source::read_bounded_lock(&manifest_path, u64::MAX)?;
            let existing =
                aiperf_eval::execution::task::image::registry::PreparedRegistryImages::from_slice(
                    &bytes,
                )
                .with_context(|| format!("reading {}", manifest_path.display()))?;
            // A program manifest carries one image per authored step, which
            // this publisher does not produce; appending a package-wide entry
            // would leave the task half-covered.
            if existing.schema
                != aiperf_eval::execution::task::image::registry::PREPARED_REGISTRY_IMAGES_SCHEMA
            {
                anyhow::bail!(
                    "sandbox.kubernetes.image_publication publishes one image per task package, \
                     so it cannot extend the authored-step manifest {}",
                    manifest_path.display()
                );
            }
            existing
        }
        false => aiperf_eval::runs::trial::images::publish::prepared_images(Vec::new()),
    };

    // Refuse a contradictory retained image before credentials, local pulls,
    // registry writes, or a manifest rewrite. Missing entries may still be
    // published by the explicit policy below.
    aiperf_eval::execution::task::image::registry::validate_registry_image_overrides(
        tasks, &manifest,
    )?;

    let missing: Vec<usize> = tasks
        .iter()
        .enumerate()
        .filter(|(_, task)| {
            !manifest.entries.iter().any(|entry| {
                entry.task == task.manifest.name
                    && entry.source_digest == task.manifest.source_digest
                    && entry.normalized_package_digest == task.manifest.normalized_package_digest
            })
        })
        .map(|(index, _)| index)
        .collect();
    if missing
        .iter()
        .any(|index| tasks[*index].openlab_image_pin().is_some())
    {
        anyhow::bail!(
            "Open Lab descriptor-pinned tasks do not support lazy image publication; use `aiperf eval run` on Docker with the exact descriptor pin directly"
        );
    }
    if missing.is_empty() {
        return Ok(());
    }

    let credentials = base.join(&publication.credentials);
    let document = read_bounded_eval_file(&credentials, "registry credentials")?;
    let client =
        aiperf_eval::runs::trial::images::registry_client::RegistryClient::from_docker_auths(
            &document,
        )
        .with_context(|| format!("reading {}", credentials.display()))?;
    // The credential value lives only in this private directory, which is
    // removed when the step returns; it never becomes an argument.
    let scratch = tempfile::TempDir::new().context("creating the publication scratch directory")?;
    let docker_config = aiperf_eval::runs::trial::images::publish::credential_directory(
        &document,
        scratch.path(),
        &super::docker_cli_environment()?,
    )
    .context("writing the publication credential directory")?;

    let selected: Vec<BoundHarborTask> =
        missing.iter().map(|index| tasks[*index].clone()).collect();
    let options = aiperf_eval::runs::trial::images::publish::PublishOptions {
        cancellation: super::shutdown::cancel_flag_on_shutdown(),
        // Kubernetes admission requires the task image's platform to equal the
        // helper's, so publication targets that platform rather than the client
        // daemon's — otherwise a client on another platform pushes an image the
        // run refuses, after the push has already happened.
        target_platform: Some((
            kubernetes.helper.image.platform.os.clone(),
            kubernetes.helper.image.platform.architecture.clone(),
        )),
        ..Default::default()
    };
    // Publication is client-side and needs a Docker daemon, which is exactly
    // what a Kubernetes task provider does not have: its worker carries no
    // image runtime, because the run's images are pulled by kubelet, not built
    // here. The publication provider is therefore always the local Docker one,
    // whatever the run's own placement is.
    let provider = local_provider()?;
    let outcomes = block_on_local(aiperf_eval::runs::trial::images::publish::publish_command(
        &selected,
        &options,
        &provider,
        &client,
        &publication.repository,
        &docker_config,
    ))??;
    super::image_publication::finish_image_publication(
        &manifest_path,
        manifest,
        outcomes,
        missing.len(),
    )
}

#[cfg(test)]
mod lazy_publication_tests {
    use super::*;
    use aiperf_eval::execution::task::harbor::TaskManifest;
    use aiperf_eval::execution::task::image::registry::{
        PREPARED_REGISTRY_IMAGES_SCHEMA, PreparedRegistryImageEntry, PreparedRegistryImages,
    };
    use aiperf_eval::model::wire::image::{ImagePlatform, RegistryImageIdentity};
    use aiperf_eval::model::wire::policy::PhaseNetwork;
    use sha2::{Digest, Sha256};

    fn task(pin: Option<&str>) -> BoundHarborTask {
        let digest = aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"openlab");
        let mut task = BoundHarborTask::synthetic(
            TaskManifest {
                name: "openlab".into(),
                ordinal: 0,
                dataset_name: "openlab-suite".into(),
                lock_sha256: "lock".into(),
                selection_sha256: "selection".into(),
                harbor_sha256: "harbor".into(),
                source_digest: digest.clone(),
                normalized_package_digest: digest,
                workdir: "/testbed".into(),
                user: None,
                verifier_user: None,
                environment: BTreeMap::new(),
                verifier_environment: BTreeMap::new(),
                resources: None,
                agent_network: PhaseNetwork::NoNetwork,
                verifier_network: PhaseNetwork::NoNetwork,
                agent_timeout: None,
                verifier_timeout: None,
            },
            "instruction",
            tempfile::tempdir().unwrap(),
        );
        if let Some(pin) = pin {
            task.set_openlab_image_pin(pin.to_owned());
        }
        task
    }

    fn publication_config() -> EvalRunConfig {
        serde_json::from_value(serde_json::json!({
            "schema": "aiperf.eval/2",
            "dataset": {"kind": "openlab", "overlay": "unused", "tasks": ["openlab"]},
            "endpoint_profiles": {"m": {"urls": ["http://127.0.0.1:1/v1"], "model": "m", "streaming": true}},
            "agent": {"kind": "native", "preset": "aiperf-shell-v1", "limits": {"model_calls": 1}},
            "sandbox": {"backend": "kubernetes", "kubernetes": {
                "context": "explicit", "namespace": "eval", "prepared_images": "prepared.json",
                "helper": {"image": {
                    "schema": "aiperf.eval.registry-image/1",
                    "repository": "registry.example/helper",
                    "manifest_digest": format!("sha256:{}", "b".repeat(64)),
                    "config_digest": format!("sha256:{}", "c".repeat(64)),
                    "platform": {"os": "linux", "architecture": "amd64"}
                }, "binary_sha256": "d".repeat(64)},
                "image_publication": {
                    "repository": "registry.example/openlab",
                    "credentials": "missing-auths.json"
                }
            }}
        }))
        .unwrap()
    }

    fn mismatched_manifest(task: &BoundHarborTask) -> PreparedRegistryImages {
        let config_json = r#"{"os":"linux","architecture":"amd64","config":{}}"#;
        let config_digest = format!("sha256:{:x}", Sha256::digest(config_json.as_bytes()));
        let manifest_json = serde_json::json!({
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": {
                "mediaType": "application/vnd.oci.image.config.v1+json",
                "digest": config_digest,
                "size": config_json.len()
            },
            "layers": []
        })
        .to_string();
        PreparedRegistryImages {
            schema: PREPARED_REGISTRY_IMAGES_SCHEMA.into(),
            entries: vec![PreparedRegistryImageEntry {
                authored_step_ordinal: None,
                task: task.manifest.name.clone(),
                source_digest: task.manifest.source_digest.clone(),
                normalized_package_digest: task.manifest.normalized_package_digest.clone(),
                image: RegistryImageIdentity {
                    schema: aiperf_eval::model::wire::image::REGISTRY_IMAGE_SCHEMA.into(),
                    repository: "registry.example/openlab/stale".into(),
                    manifest_digest: format!(
                        "sha256:{:x}",
                        Sha256::digest(manifest_json.as_bytes())
                    ),
                    config_digest,
                    platform: ImagePlatform {
                        os: "linux".into(),
                        architecture: "amd64".into(),
                        variant: None,
                    },
                },
                manifest_json,
                config_json: config_json.into(),
                verifier: None,
            }],
        }
    }

    #[test]
    fn pin_mismatch_precedes_publication_credentials_and_preserves_manifest() {
        let root = tempfile::tempdir().unwrap();
        let pin = format!("registry.example/openlab@sha256:{}", "a".repeat(64));
        let mut tasks = [task(Some(&pin))];
        let manifest = mismatched_manifest(&tasks[0]);
        let original = serde_json::to_vec(&manifest).unwrap();
        std::fs::write(root.path().join("prepared.json"), &original).unwrap();
        let config = publication_config();

        let error = publish_missing_task_images(&config, root.path(), &mut tasks).unwrap_err();
        assert!(error.to_string().contains("explicit image pin"), "{error}");
        assert!(!error.to_string().contains("missing-auths"), "{error}");
        assert_eq!(
            std::fs::read(root.path().join("prepared.json")).unwrap(),
            original
        );
        assert!(!root.path().join("missing-auths.json").exists());
    }

    #[test]
    fn missing_openlab_pin_refuses_lazy_publication_before_credentials_or_manifest() {
        let root = tempfile::tempdir().unwrap();
        let pin = format!("registry.example/openlab@sha256:{}", "a".repeat(64));
        let mut tasks = [task(Some(&pin))];
        let error = publish_missing_task_images(&publication_config(), root.path(), &mut tasks)
            .unwrap_err();
        assert!(error.to_string().contains("do not support lazy"), "{error}");
        assert!(error.to_string().contains("aiperf eval run"), "{error}");
        assert!(
            !error.to_string().contains("prepared registry manifest"),
            "{error}"
        );
        assert!(!error.to_string().contains("missing-auths"), "{error}");
        assert!(!root.path().join("prepared.json").exists());
    }

    #[test]
    fn ordinary_first_publication_accepts_the_empty_in_memory_accumulator() {
        let root = tempfile::tempdir().unwrap();
        let mut tasks = [task(None)];
        let error = publish_missing_task_images(&publication_config(), root.path(), &mut tasks)
            .unwrap_err();
        assert!(error.to_string().contains("missing-auths"), "{error}");
        assert!(!error.to_string().contains("empty"), "{error}");
        assert!(!root.path().join("prepared.json").exists());
    }
}

/// Attaches the run's recorded images: the prepared registry manifest or the
/// `sandbox.image_ledger` entries (the ledger path joined onto `base`),
/// refusing any ledger entry that modifies the published image. Workdir
/// resolution is the caller's choice; the fresh bind and a resume agree — a
/// ledgerless (lazy) Harbor run defers in both, and only a recorded-ledger
/// run resolves eagerly.
fn attach_recorded_images(
    config: &EvalRunConfig,
    base: &Path,
    tasks: &mut [BoundHarborTask],
) -> anyhow::Result<()> {
    // GKE validates aliases and accelerator/profile combinations before image
    // preparation (Harbor c3cc0d2). Keep this backend-specific: Docker
    // accepts and ignores type preferences, and has its own TPU capability gate.
    #[cfg(feature = "eval-kubernetes")]
    if super::runtime_selection::is_kubernetes(config) {
        for task in tasks.iter() {
            for (environment, uses_compose) in [
                (task.agent_readiness(), task.topology().is_some()),
                (task.verifier_readiness(), task.verifier_uses_compose()),
            ] {
                if let Some(environment) = environment {
                    aiperf_eval::kubernetes::validate_accelerators(
                        &environment.accelerators,
                        uses_compose,
                    )?;
                }
            }
        }
    }
    if let Some(manifest) = super::runtime_selection::prepared_images(config, base)? {
        aiperf_eval::execution::task::image::registry::attach_registry_images(tasks, &manifest)?;
    } else if let Some(sandbox) = &config.sandbox {
        let mut sandbox = sandbox.clone();
        if let Some(ledger) = sandbox.image_ledger.as_mut() {
            *ledger = base.join(&*ledger);
        }
        aiperf_eval::runs::trial::images::attach_ledger_images(tasks.iter_mut(), &sandbox)?;
    }
    Ok(())
}

/// Resolve image defaults through the same provider used by task execution.
pub(super) fn resolve_task_workdirs(
    tasks: &mut [BoundHarborTask],
    provider: &LocalProvider,
) -> anyhow::Result<()> {
    block_on_local(
        aiperf_eval::runs::trial::images::pool::resolve_task_workdirs(
            tasks,
            provider,
            aiperf_core::clock::RealClock::new(),
        ),
    )??;
    Ok(())
}

/// Whether a task genuinely cannot defer its image work to trial time. An
/// unauthored workdir otherwise defers: each trial observes the exact
/// provisioned image's configured `WORKDIR` at environment start (Harbor's
/// container-start rule). What still needs the image before planning:
/// - a Compose topology's unauthored workdir — its images build inside the
///   admitted task open, so no provisioned image exists to inspect first; and
/// - an unprepared separate verifier — its image must be pinned and its
///   workdir resolved before the trial admits it.
fn needs_pre_plan_image_preparation(task: &BoundHarborTask) -> bool {
    (task.image_workdir_pending && !task.has_deferred_image_workdir())
        || task.verifier.as_ref().is_some_and(|verifier| {
            verifier.workdir.is_none()
                || (verifier.image.is_none() && verifier.registry_image.is_none())
        })
}

/// The pre-plan resolution lane count, or `None` when the serial path is
/// enough: nothing to prepare, registry-metadata-only resolution (no Docker
/// runtime needed), or no useful parallelism.
fn pre_plan_preparation_lanes(
    pending: usize,
    needs_runtime: bool,
    docker_ops: usize,
) -> Option<usize> {
    (needs_runtime && pending > 1)
        .then(|| docker_ops.max(1).min(pending))
        .filter(|lanes| *lanes > 1)
}

/// Lazy-mode pre-plan image preparation. Deferrable unauthored workdirs are
/// NOT resolved here: the trials observe them from the images they build or
/// pull at environment start, so a lazy run does no image work before the
/// suite at all for those tasks. Only the tasks that cannot defer — Compose
/// topologies with unauthored workdirs and unprepared separate verifiers —
/// build or pull here, concurrently (bounded by the suite's `docker_ops`, one
/// worker per lane) instead of serially. Tasks whose images are
/// registry-metadata-only keep the serial provider path.
pub(super) fn resolve_task_workdirs_concurrent(
    tasks: &mut [BoundHarborTask],
    provider: &LocalProvider,
    docker_ops: usize,
) -> anyhow::Result<()> {
    let pending = tasks
        .iter()
        .filter(|task| needs_pre_plan_image_preparation(task))
        .count();
    if pending == 0 {
        return Ok(());
    }
    let needs_runtime = tasks.iter().any(|task| {
        needs_pre_plan_image_preparation(task) && !matches!(task.image, TaskImage::Registry(_))
    });
    let Some(lanes) = pre_plan_preparation_lanes(pending, needs_runtime, docker_ops) else {
        if needs_runtime {
            return resolve_preparation_lane(tasks, provider);
        }
        // Registry metadata never requires a Docker runtime.
        return tasks.iter_mut().try_for_each(|task| {
            if needs_pre_plan_image_preparation(task) {
                aiperf_eval::execution::task::image::workdir::resolve(task, None)
                    .map_err(anyhow::Error::from)?;
            }
            Ok(())
        });
    };
    tracing::info!(
        pending,
        lanes,
        "preparing images before planning for tasks that cannot defer \
         (Compose topology workdirs and unprepared separate verifiers)"
    );
    let chunk_len = tasks.len().div_ceil(lanes);
    let lanes: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = tasks
            .chunks_mut(chunk_len)
            .filter(|chunk| chunk.iter().any(needs_pre_plan_image_preparation))
            .map(|chunk| scope.spawn(move || resolve_preparation_lane(chunk, provider)))
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("a workdir resolution lane panicked"))
            })
            .collect()
    });
    for outcome in lanes {
        outcome??;
    }
    Ok(())
}

/// One preparation lane: a worker of its own over the shared provider,
/// resolving its chunk's non-deferrable tasks serially.
fn resolve_preparation_lane(
    tasks: &mut [BoundHarborTask],
    provider: &LocalProvider,
) -> anyhow::Result<()> {
    let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> = aiperf_core::clock::RealClock::new();
    block_on_local(async {
        let worker = aiperf_eval::runs::trial::HarborWorker::open_on(provider, &clock, None)?;
        let mut result = {
            let services = worker.services(&clock);
            let runtime = services.image_runtime.as_deref();
            tasks.iter_mut().try_for_each(|task| {
                if needs_pre_plan_image_preparation(task) {
                    aiperf_eval::execution::task::image::workdir::resolve(task, runtime)
                        .map_err(anyhow::Error::from)?;
                }
                Ok(())
            })
        };
        worker.close().await;
        let cleanup = worker.cleanup_errors().join("; ");
        if !cleanup.is_empty() {
            let primary = result
                .as_ref()
                .err()
                .map(|error| format!("{error}; "))
                .unwrap_or_default();
            result = Err(anyhow::anyhow!("{primary}cleanup: {cleanup}"));
        }
        result
    })?
}

/// Recover the shortcut's recorded source cache only from its exact ledger layout.
#[cfg(unix)]
fn recorded_source_cache_root(ledger: &Path, lock_digest: &str) -> Option<PathBuf> {
    if ledger.file_name()? != "as-published-v1.jsonl" {
        return None;
    }
    let release = ledger.parent()?;
    if release.file_name()? != lock_digest {
        return None;
    }
    let images = release.parent()?;
    if images.file_name()? != "images" {
        return None;
    }
    Some(images.parent()?.to_owned())
}

/// Re-acquire the configured lock exactly as the lock path does (bounded
/// no-follow read, every locked commit re-acquired and its source and
/// package digests re-verified; a lock is never resolved here), select the
/// named members and bind each for a trial, in lock order. With a keyless
/// endpoint (an external agent), each member is admitted first
/// ([`admit_task`](aiperf_eval::execution::task::binding::admit_task):
/// declared public networks, no task-authored OpenAI
/// environment) and bound to the endpoint.
#[cfg(unix)]
pub(super) fn bind_harbor_members(
    config: &EvalRunConfig,
    base: &Path,
    keyless: Option<&KeylessExternalDriverEndpoint>,
    progress: Option<&dyn aiperf_eval::source::AcquisitionProgress>,
) -> anyhow::Result<Vec<BoundHarborTask>> {
    let acquired = acquire_harbor_members(config, base, progress)?;
    bind_harbor_acquired(config, base, acquired, keyless)
}

/// Acquire original members before selecting their execution mode.
#[cfg(unix)]
pub(super) fn acquire_harbor_members(
    config: &EvalRunConfig,
    base: &Path,
    progress: Option<&dyn aiperf_eval::source::AcquisitionProgress>,
) -> anyhow::Result<super::shortcut_sources::AcquiredHarborMembers> {
    use aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock;
    use aiperf_eval::model::wire::import::HarborDatasetSourceLimits;
    use aiperf_eval::source::import::NativeSourceAcquirer;

    let DatasetConfig::Harbor {
        lock,
        repositories,
        fetch,
        max_source_bytes,
        max_source_entries,
        tasks,
        selected_ordinals,
        ..
    } = &config.dataset
    else {
        anyhow::bail!("binding Harbor members needs dataset.kind: harbor");
    };
    aiperf_eval::source::validate_limits(*max_source_bytes, *max_source_entries)?;
    let lock_path = base.join(lock);
    let lock_bytes = aiperf_eval::source::read_bounded_lock(&lock_path, u64::MAX)?;
    let lock = ExecutableDatasetLock::from_json_bytes(&lock_bytes)
        .with_context(|| format!("reading dataset lock {}", lock_path.display()))?;
    let lock = match lock {
        ExecutableDatasetLock::V1(lock) => lock,
        ExecutableDatasetLock::V2(lock) => {
            let mappings = repositories
                .iter()
                .map(|(url, path)| (url.clone(), base.join(path)))
                .collect();
            let recorded_root = config
                .sandbox
                .as_ref()
                .and_then(|sandbox| sandbox.image_ledger.as_ref())
                .and_then(|ledger| {
                    recorded_source_cache_root(&base.join(ledger), lock.digest_sha256())
                })
                .or_else(|| {
                    config
                        .sandbox
                        .as_ref()
                        .and_then(|sandbox| sandbox.source_cache.as_ref())
                        .map(|root| base.join(root))
                });
            let has_recorded_root = recorded_root.is_some();
            let root = recorded_root.map(Ok).unwrap_or_else(|| {
                aiperf_eval::source::cache::CacheOptions::from_env().map(|options| options.root)
            })?;
            let options = aiperf_eval::source::cache::CacheOptions {
                root,
                offline: !*fetch,
                allow_full_tree: true,
            };
            return super::shortcut_sources::acquire_v2(
                &lock,
                lock_bytes,
                tasks,
                &mappings,
                &options,
                HarborDatasetSourceLimits {
                    bytes: *max_source_bytes,
                    entries: *max_source_entries,
                },
                progress,
            )
            .with_context(|| {
                if options.offline {
                    if has_recorded_root {
                        "offline source rebind failed; restore the recorded cache before retrying (no network fallback)".to_owned()
                    } else {
                        // A per-trial run authors no image ledger, so no
                        // cache root is recorded: the rebind consulted the
                        // environment default. A run created with a custom
                        // `--cache-dir` must be re-run through its named job
                        // with the same `--cache-dir`.
                        "offline source rebind failed: the run recorded no source-cache location, so the environment default cache was used; re-run the named job with its original --cache-dir (no network fallback)".to_owned()
                    }
                } else {
                    "reacquiring pinned Hub task sources".to_owned()
                }
            });
        }
    };
    let mappings = repositories
        .iter()
        .map(|(url, path)| {
            let path = base.join(path);
            let path = path.to_str().ok_or_else(|| {
                anyhow::anyhow!("dataset repository path for {url} must be UTF-8")
            })?;
            Ok(format!("{url}={path}"))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let repositories =
        aiperf_eval::source::acquire_repositories(lock.metadata(), &mappings, *fetch)?;
    let imported = reacquire_dataset_lock(
        &lock,
        &repositories.mappings,
        &NativeSourceAcquirer,
        HarborDatasetSourceLimits {
            bytes: *max_source_bytes,
            entries: *max_source_entries,
        },
    )?;
    let selection = match selected_ordinals {
        Some(ordinals) => lock.select_ordinals(tasks, ordinals, None)?,
        None => lock.select(tasks, None)?,
    };
    let members = super::shortcut_sources::acquired_v1_selection(&lock, &selection, imported)?;
    Ok(super::shortcut_sources::AcquiredHarborMembers::V1 {
        lock,
        lock_bytes,
        selection,
        members,
    })
}

/// Consume retained source snapshots through the original ordinary binding tails.
#[cfg(unix)]
pub(super) fn bind_harbor_acquired(
    config: &EvalRunConfig,
    base: &Path,
    acquired: super::shortcut_sources::AcquiredHarborMembers,
    keyless: Option<&KeylessExternalDriverEndpoint>,
) -> anyhow::Result<Vec<BoundHarborTask>> {
    use aiperf_eval::model::wire::import::HarborDatasetSourceLimits;
    let DatasetConfig::Harbor {
        max_source_bytes,
        max_source_entries,
        ..
    } = &config.dataset
    else {
        anyhow::bail!("binding Harbor members needs dataset.kind: harbor");
    };
    match acquired {
        super::shortcut_sources::AcquiredHarborMembers::V2 { lock, members, .. } => {
            let mut tasks = super::shortcut_sources::bind_v2_acquired(&lock, members, keyless)?;
            let snapshot = task_lookup_snapshot();
            for task in &mut tasks {
                task.resolve_task_environment(config, |name| snapshot.get(name).cloned())?;
                task.bind_timeout_multipliers(config.run_or_default().timeout_multipliers)?;
            }
            Ok(tasks)
        }
        super::shortcut_sources::AcquiredHarborMembers::V1 {
            lock,
            selection,
            members,
            ..
        } => {
            let sandbox = config
                .sandbox
                .as_ref()
                .context("Harbor tasks require sandbox")?;
            let overlay_paths = sandbox
                .extra_docker_compose
                .iter()
                .map(|path| base.join(path))
                .collect::<Vec<_>>();
            let overlays = aiperf_eval::source::inputs::capture_compose_overlays(
                &overlay_paths,
                HarborDatasetSourceLimits {
                    bytes: *max_source_bytes,
                    entries: *max_source_entries,
                },
            )?;
            members
                .into_iter()
                .map(|member| {
                    let ordinal = member.source.ordinal;
                    let member = &member.imported;
                    let admission = keyless.map(|_| admit_task(member)).transpose()?;
                    let mut task = BoundHarborTask::bind(member, &lock, &selection, ordinal)?;
                    task.resolve_task_environment(config, |name| std::env::var(name).ok())?;
                    task.bind_timeout_multipliers(config.run_or_default().timeout_multipliers)?;
                    task.configure_compose(sandbox, overlays.clone())?;
                    if let (Some(endpoint), Some(admission)) = (keyless, admission) {
                        task.bind_keyless_endpoint(admission, endpoint)?;
                    }
                    Ok(task)
                })
                .collect()
        }
    }
}

/// Harbor datasets need Unix no-follow admission (the lock path's
/// boundary).
#[cfg(not(unix))]
pub(super) fn bind_harbor_members(
    _: &EvalRunConfig,
    _: &Path,
    _: Option<&KeylessExternalDriverEndpoint>,
) -> anyhow::Result<Vec<BoundHarborTask>> {
    anyhow::bail!("dataset.kind: harbor requires Unix (Linux or macOS) no-follow admission")
}

/// Thin access to actual retained-source acquisition and binding owners.
#[cfg(all(feature = "test-util", unix))]
pub mod integration_support;

#[cfg(test)]
mod acquisition_tests {
    use super::*;
    use aiperf_eval::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
    use std::fs;

    #[cfg(unix)]
    #[test]
    fn membership_read_failure_names_the_lock_once() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("missing-lock.json");
        let error = selected_harbor_membership_count(&path, &[], None).unwrap_err();
        let message = format!("{error:#}");
        assert_eq!(
            message.matches(&path.display().to_string()).count(),
            1,
            "{message}"
        );
        assert!(message.contains("unable to open"), "{message}");
    }

    /// Run one retained package-terminal verifier pass the way the engine child
    /// does, with an injected provider.
    ///
    /// The parent dispatcher does not run this pass — it is the child's, and
    /// the parent selects the route and renders the result. The engine semantics
    /// these cases exercise (custody before the first retained read, closure
    /// validation, verification generations, custody reconciliation) do not
    /// depend on where the pass runs, so they drive the same composition
    /// directly instead of spawning a process.
    ///
    /// The retained-terminal route is Unix-only — its evidence reads and its
    /// held-root receipt are descriptor-relative — so this helper, like the
    /// cases that use it, is gated to that platform.
    #[cfg(unix)]
    fn regrade_retained(
        run_dir: &std::path::Path,
        create_provider: impl FnOnce(&EvalRunConfig) -> anyhow::Result<LocalProvider>,
    ) -> anyhow::Result<i32> {
        let Some((owner, bytes)) = harbor_style::terminal_reuse::terminal_owner(run_dir)? else {
            anyhow::bail!("the fixture is not a retained package-terminal plan");
        };
        let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
        let pass = harbor_style::terminal_reuse::regrade_retained_pass(
            &owner,
            &bytes,
            &cancellation,
            create_provider,
        )?;
        Ok(pass.exit_code)
    }

    const TERMINAL_TASK: &str = r#"schema_version = "1.1"

[task]
name = "example/external-authorization"

[native_graph]
profile = "externally_driven"
adapter_manifest = "adapters.toml"
driver = "driver-adapter"
external_driver_factory_id = "terminal_v1"
[environment]
network = "public"

[agent]
network = "public"
timeout_sec = 90.0

[verifier]
environment_mode = "separate"
timeout_sec = 30.0
"#;

    fn config_document() -> serde_json::Value {
        serde_json::json!({
            "schema":"aiperf.eval/1", "dataset":{"kind":"local","path":"not-read-by-pure-assembly"},
            "endpoint_profiles":{"model-label":{"urls":["http://keyless.example/v1"],"model":"opaque-model","streaming":true}},
            "agent":{"kind":"external","model_binding":"not-read-by-pure-assembly.toml"},
            "sandbox":{"verify":"authored","verifier_egress":"authored"}
        })
    }
    fn config() -> EvalRunConfig {
        serde_json::from_value(config_document()).unwrap()
    }

    #[test]
    fn local_acquisition_retains_terminal_import_before_ordinary_admission() {
        let task = tempfile::tempdir().unwrap();
        fs::create_dir_all(task.path().join("environment")).unwrap();
        fs::create_dir_all(task.path().join("tests")).unwrap();
        fs::create_dir_all(task.path().join("tools")).unwrap();
        fs::write(task.path().join("environment/Dockerfile"), "FROM scratch\n").unwrap();
        fs::write(task.path().join("instruction.md"), "Do work.\n").unwrap();
        fs::write(task.path().join("tests/test.sh"), "exit 0\n").unwrap();
        fs::write(task.path().join("task.toml"), TERMINAL_TASK).unwrap();
        fs::write(
            task.path().join("adapters.toml"),
            r#"[[adapters]]
id = "driver-adapter"
role = "driver"
argv = ["tools/driver.sh"]
executable = "tools/driver.sh"
"#,
        )
        .unwrap();
        fs::write(task.path().join("tools/driver.sh"), "#!/bin/sh\nexit 0\n").unwrap();

        std::fs::create_dir(task.path().join("solution")).unwrap();
        std::fs::write(
            task.path().join("solution/solve.sh"),
            b"write answer.txt 42\n",
        )
        .unwrap();

        let imported = HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(task.path().to_string_lossy()).unwrap())
            .unwrap();

        let mut config = config();
        config.dataset = DatasetConfig::Local {
            path: task.path().to_owned(),
        };
        let acquired = acquire_local_task(&config, task.path()).unwrap();
        assert_eq!(acquired, imported);
        let source =
            aiperf_eval::execution::task::source_identity::TaskSourceIdentity::from_package(
                &acquired,
                acquired.task.id.as_str(),
            );
        assert_eq!(source.name, "example/external-authorization");
        assert!(source.matches_imported(&acquired));
        assert_eq!(
            acquired
                .package
                .native_graph()
                .unwrap()
                .external_driver_factory_id()
                .unwrap()
                .as_str(),
            "terminal_v1"
        );
        assert!(bind_local_task(&config, task.path(), None).is_err());
        drop(task);
        let materialized = acquired.package.materialize_source().unwrap();
        assert!(materialized.root().join("tools/driver.sh").is_file());
    }

    #[cfg(unix)]
    fn terminal_fixture_git(root: &Path, args: &[&str]) -> String {
        let output = std::process::Command::new("git")
            .arg("-C")
            .arg(root)
            .args([
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "user.name=Shortcut Fixture",
                "-c",
                "user.email=shortcut@example.invalid",
            ])
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap().trim().to_owned()
    }

    #[test]
    #[cfg(unix)]
    fn external_prepare_only_reaches_real_preparation_before_keyless_execution_admission() {
        if crate::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::external_prepare_only_reaches_real_preparation_before_keyless_execution_admission"
            ),
            &[],
        ) {
            return;
        }
        assert_external_preparation_before_keyless_execution_admission(1);
    }

    #[test]
    #[cfg(unix)]
    #[ignore = "known defect: prepare-only shortcut synthesis still applies execution validation and falls back to the singleton guard, so a multi-member prepare-only run is refused; remove when prepare-only bypasses the execution-only checks"]
    fn external_prepare_only_prepares_multiple_ordinary_members_before_execution_admission() {
        // Preparation allows multiple ordinary members. Shortcut synthesis still
        // applies execution validation and falls back to the singleton guard, so
        // prepare-only intent does not yet bypass those execution-only checks.
        // Remove this ignore when it does.
        if crate::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(external_prepare_only_prepares_multiple_ordinary_members_before_execution_admission)
            ),
            &[],
        ) {
            return;
        }
        assert_external_preparation_before_keyless_execution_admission(2);
    }

    #[cfg(unix)]
    fn assert_external_preparation_before_keyless_execution_admission(count: usize) {
        use super::super::harbor_style;
        use super::super::presenter::Presentation;
        use aiperf_core::config::model::runtime::UiType;
        use clap::Parser as _;

        let repository = tempfile::tempdir().unwrap();
        terminal_fixture_git(repository.path(), &["init", "--quiet"]);
        for name in ["first", "second"] {
            let root = repository.path().join(name);
            fs::create_dir_all(root.join("tests")).unwrap();
            fs::write(root.join("instruction.md"), name).unwrap();
            fs::write(root.join("tests/test.sh"), "exit 0\n").unwrap();
            fs::write(root.join("task.toml"), "schema_version = '1.0'\n[environment]\ndocker_image = 'fixture:original'\nworkdir = '/work'\nnetwork_mode = 'no-network'\n[agent.env]\nOPENAI_BASE_URL = 'http://authored.invalid/v1'\n").unwrap();
        }
        terminal_fixture_git(repository.path(), &["add", "."]);
        terminal_fixture_git(
            repository.path(),
            &["commit", "--quiet", "-m", "Preparation intent fixture"],
        );
        let revision = terminal_fixture_git(repository.path(), &["rev-parse", "HEAD"]);
        let url = "https://example.invalid/preparation-intent.git";
        let registry = serde_json::to_vec(&serde_json::json!([{
            "name":"preparation-intent", "version":"1.0", "description":"Preparation fixture",
            "tasks":[
                {"name":"first", "git_url":url, "git_commit_id":revision, "path":"first"},
                {"name":"second", "git_url":url, "git_commit_id":revision, "path":"second"}
            ]
        }]))
        .unwrap();
        let metadata = aiperf_eval::source::import::resolve_metadata_lock(
            &registry,
            "https://example.invalid/registry.git",
            &"a".repeat(40),
            "preparation-intent",
            "1.0",
        )
        .unwrap();
        let (lock, _) = aiperf_eval::source::import::acquire_dataset_lock(
            metadata,
            &std::collections::HashMap::from([(
                url.to_owned(),
                repository.path().to_str().unwrap().to_owned(),
            )]),
            &NativeSourceAcquirer,
            aiperf_eval::model::wire::import::HarborDatasetSourceLimits {
                bytes: 1024 * 1024,
                entries: 100,
            },
        )
        .unwrap();
        let invocation = tempfile::tempdir().unwrap();
        let lock_path = invocation.path().join("dataset.lock.json");
        fs::write(&lock_path, serde_json::to_vec(&lock).unwrap()).unwrap();
        let binding = invocation.path().join("binding.toml");
        fs::write(
            &binding,
            "version = 1\n[external_driver_binding]\nbase_url = 'http://keyless.example/v1'\n",
        )
        .unwrap();
        let mapping = format!("{url}={}", repository.path().display());
        for prepare_only in [false, true] {
            let output = invocation
                .path()
                .join(format!("job-{count}-{prepare_only}"));
            let cache = invocation
                .path()
                .join(format!("cache-{count}-{prepare_only}"));
            let count_arg = count.to_string();
            let mut argv = vec![
                "run",
                "--dataset-lock",
                lock_path.to_str().unwrap(),
                "-a",
                "external",
                "--model-binding",
                binding.to_str().unwrap(),
                "-m",
                "fixture",
                "--url",
                "http://keyless.example/v1",
                "--repository",
                mapping.as_str(),
                "--cache-dir",
                cache.to_str().unwrap(),
                "-l",
                count_arg.as_str(),
            ];
            if prepare_only {
                argv.push("--prepare-only");
            }
            let flags = super::EvalRunFlags::try_parse_from(argv).unwrap().shortcut;
            let reached = std::cell::Cell::new(false);
            let error = harbor_style::dispatch(
                &flags,
                Presentation {
                    ui: UiType::None,
                    is_explicit: true,
                },
                None,
                Some(&output),
                &harbor_style::LocalResolver,
                |prepared, presenter| {
                    super::super::shortcut_pipeline::run_package_external_with_providers(
                        prepared,
                        presenter.as_ref(),
                        |tasks| {
                            reached.set(true);
                            assert!(prepare_only);
                            assert_eq!(tasks.len(), count);
                            for task in tasks {
                                assert_eq!(
                                    task.manifest.agent_network,
                                    aiperf_eval::model::wire::policy::PhaseNetwork::NoNetwork
                                );
                                // Harbor ignores generic task [agent.env] metadata.
                                assert!(task.agent_environment_values().is_empty());
                                assert!(task.inputs.provider_setup().is_none());
                            }
                            anyhow::bail!("reached original preparation provider")
                        },
                        |_, _, _| panic!("terminal execution must not run"),
                        |_| panic!("ordinary execution must not run"),
                        None,
                    )
                },
            )
            .unwrap_err();
            assert_eq!(reached.get(), prepare_only, "{error:#}");
            if prepare_only {
                assert!(
                    error
                        .to_string()
                        .contains("reached original preparation provider")
                );
            }
            assert!(!output.exists());
        }
    }

    #[test]
    #[cfg(unix)]
    fn terminal_document_classifies_original_inputs_before_ordinary_dispatch() {
        if crate::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(terminal_document_classifies_original_inputs_before_ordinary_dispatch)
            ),
            &[],
        ) {
            return;
        }
        let fixture = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/inspect_terminal_v1"
        ));
        let flags = harbor_style::ShortcutFlags::default();
        let presentation = Presentation {
            ui: UiType::None,
            is_explicit: true,
        };
        let job = tempfile::tempdir().unwrap();
        let mut document = config_document();
        document["dataset"]["path"] = serde_json::json!(fixture);
        document["agent"]["model_binding"] = "binding.toml".into();
        document["run"] = serde_json::json!({"seed":19});
        fs::write(
            job.path().join("binding.toml"),
            r#"version = 1
[external_driver_binding]
base_url = "http://keyless.example/v1"
"#,
        )
        .unwrap();
        let typed: EvalRunConfig = serde_json::from_value(document.clone()).unwrap();
        assert!(
            typed.validate().is_err(),
            "ordinary Local run authoring remains unchanged"
        );
        typed.validate_terminal_product().unwrap();
        let config_path = job.path().join("terminal.yaml");
        fs::write(&config_path, serde_yaml::to_string(&document).unwrap()).unwrap();
        let output = job.path().join("timing-output");
        let error = run_document(
            &config_path,
            &output,
            presentation,
            None,
            &flags,
            None,
            |config, _, _| task_provider(config),
        )
        .unwrap_err();
        assert!(
            format!("{error:#}").contains("task provider does not support the terminal protocol"),
            "{error:#}"
        );
        assert!(!output.exists());

        let mut keyed = config_document();
        keyed["dataset"]["path"] = serde_json::json!(job.path().join("missing-source"));
        keyed["agent"]["model_binding"] = "missing-binding.toml".into();
        keyed["endpoint_profiles"]["model-label"]["api_key_env"] =
            "NEVER_READ_TERMINAL_CREDENTIAL".into();
        fs::write(&config_path, serde_yaml::to_string(&keyed).unwrap()).unwrap();
        let output = job.path().join("credential-output");
        let error = run_document(
            &config_path,
            &output,
            presentation,
            None,
            &flags,
            None,
            |config, _, _| task_provider(config),
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("api_key_env"), "{error:#}");
        assert!(!output.exists());

        let mut bad_binding = config_document();
        bad_binding["dataset"]["path"] =
            serde_json::json!(job.path().join("missing-binding-source"));
        bad_binding["agent"]["model_binding"] = "credential-binding.toml".into();
        fs::write(
            job.path().join("credential-binding.toml"),
            r#"version = 1
[external_driver_binding]
base_url = "http://keyless.example/v1"
api_key = "private-binding-canary"
"#,
        )
        .unwrap();
        fs::write(&config_path, serde_yaml::to_string(&bad_binding).unwrap()).unwrap();
        let output = job.path().join("binding-before-source-output");
        let error = run_document(
            &config_path,
            &output,
            presentation,
            None,
            &flags,
            None,
            |config, _, _| task_provider(config),
        )
        .unwrap_err();
        assert!(
            format!("{error:#}").contains("keyless [external_driver_binding]"),
            "{error:#}"
        );
        assert!(!format!("{error:#}").contains("private-binding-canary"));
        assert!(!output.exists());

        let repository = tempfile::tempdir().unwrap();
        terminal_fixture_git(repository.path(), &["init", "--quiet"]);
        for directory in ["first", "last"] {
            let target = repository.path().join(directory);
            for name in [
                "adapters.toml",
                "instruction.md",
                "task.toml",
                "environment/Dockerfile",
                "environment/driver.py",
                "environment/inspect_task.py",
                "tests/test.sh",
                "tools/inspect-version.txt",
            ] {
                let path = target.join(name);
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                fs::copy(fixture.join(name), path).unwrap();
            }
        }
        terminal_fixture_git(repository.path(), &["add", "."]);
        terminal_fixture_git(
            repository.path(),
            &["commit", "--quiet", "-m", "original terminal fixture"],
        );
        let revision = terminal_fixture_git(repository.path(), &["rev-parse", "HEAD"]);
        let url = "https://example.invalid/terminal-fixtures.git";
        let registry = serde_json::to_vec(&serde_json::json!([{
            "name":"terminal-fixture", "version":"1.0", "description":"original pinned Inspect tasks",
            "tasks":[
                {"name":"shared", "git_url":url, "git_commit_id":revision, "path":"first"},
                {"name":"shared", "git_url":url, "git_commit_id":revision, "path":"last"}
            ]
        }])).unwrap();
        let metadata = aiperf_eval::source::import::resolve_metadata_lock(
            &registry,
            "https://example.invalid/registry.git",
            &"a".repeat(40),
            "terminal-fixture",
            "1.0",
        )
        .unwrap();
        let (lock, _) = aiperf_eval::source::import::acquire_dataset_lock(
            metadata,
            &std::collections::HashMap::from([(
                url.to_owned(),
                repository.path().to_str().unwrap().to_owned(),
            )]),
            &NativeSourceAcquirer,
            aiperf_eval::model::wire::import::HarborDatasetSourceLimits {
                bytes: 1024 * 1024,
                entries: 100,
            },
        )
        .unwrap();
        fs::write(
            job.path().join("dataset.lock.json"),
            serde_json::to_vec(&lock).unwrap(),
        )
        .unwrap();
        let mut multiple = config_document();
        multiple["dataset"] = serde_json::json!({"kind":"harbor", "lock":"dataset.lock.json", "repositories":{url:repository.path()}, "fetch":false, "tasks":["shared"]});
        multiple["agent"]["model_binding"] = "binding.toml".into();
        fs::write(&config_path, serde_yaml::to_string(&multiple).unwrap()).unwrap();
        let output = job.path().join("multiple-output");
        let error = run_document(
            &config_path,
            &output,
            presentation,
            None,
            &flags,
            None,
            |config, _, _| task_provider(config),
        )
        .unwrap_err();
        assert!(
            format!("{error:#}").contains("terminal Driver requires exactly one acquired member"),
            "{error:#}"
        );
        assert!(!output.exists());
    }

    #[test]
    fn recorded_terminal_exit_preserves_original_command_disposition() {
        use aiperf_eval::execution::contracts::terminal_result::TerminalCommandDisposition;
        for (disposition, expected) in [
            (TerminalCommandDisposition::Completed, 0),
            (TerminalCommandDisposition::Interrupted, 130),
            (
                TerminalCommandDisposition::InfrastructureFailed,
                EXIT_INFRASTRUCTURE,
            ),
        ] {
            assert_eq!(terminal_exit_code(disposition), expected);
        }
    }

    #[test]
    #[cfg(unix)]
    fn terminal_summary_keeps_scripted_runtime_and_absent_observations_separate() {
        let fixture = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/inspect_terminal_v1"
        ));
        let mut configured = config();
        configured.dataset = DatasetConfig::Local {
            path: fixture.to_owned(),
        };
        let imported = acquire_local_task(&configured, Path::new("/")).unwrap();
        let source =
            aiperf_eval::execution::task::source_identity::TaskSourceIdentity::from_package(
                &imported,
                imported.task.id.as_str(),
            );
        let prepared = aiperf_eval::runs::external_agent::product::prepare_terminal_run(
            &configured,
            aiperf_eval::runs::external_agent::product::TerminalTaskInputs {
                imported,
                source,
                prepared_images: None,
            },
            aiperf_eval::model::wire::task::runtime::TaskMechanismFacts {
                backend: aiperf_eval::model::wire::task::runtime::TaskMechanismBackend::Scripted,
                helper_protocol_version: aiperf_eval::model::wire::task::protocol::VERSION,
                supports_agent_protocol: true,
                startup: None,
            },
            KeylessExternalDriverEndpoint::parse("http://keyless.example/v1".into()).unwrap(),
            aiperf_eval::execution::contracts::terminal_identity::namespace::TerminalRunNonce::from_bytes(
                [91; 32],
            )
            .namespace(),
            |_| panic!("pure fixture has no host inputs"),
        )
        .unwrap();
        let (environment, runtime, images) = terminal_summary_inputs(&prepared).unwrap();
        assert_eq!(runtime, serde_json::to_value(prepared.runtime()).unwrap());
        assert_eq!(images, serde_json::json!({"status":"unrecorded"}));
        let summary = aiperf_eval::runs::trial::EvalRunSummary {
            run_dir: "unused-terminal-output".into(),
            stop: None,
            counters: None,
            ledger: None,
            external_wall_time_ns: None,
            records_written: 0,
            session_retire_errors: 0,
            reward: None,
            verification: Some(aiperf_eval::model::wire::trial::record::VerifyRecord::NotRun {}),
            external: None,
            external_terminal: None,
            external_capture: Some(aiperf_eval::runs::trial::ExternalCapture::new()),
            completion: None,
        };
        let mut document = external_summary_document(&summary, environment).unwrap();
        document["terminal_runtime"] = runtime;
        document["prepared_image_observations"] = images;
        assert!(document["stop"].is_null());
        assert!(document["external_agent"].is_null());
        assert!(document["reward"].is_null());
        assert!(document.get("counters").is_none());
        assert!(document.get("ledger").is_none());
        assert_eq!(document["capture"], "missing");
        assert_eq!(document["model_metrics"], "absent");
        assert!(
            !serde_json::to_string(&document["terminal_runtime"])
                .unwrap()
                .contains("docker")
        );
    }

    #[test]
    #[cfg(unix)]
    fn terminal_document_publication_requires_exclusive_fresh_root() {
        if crate::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(terminal_document_publication_requires_exclusive_fresh_root)
            ),
            &[],
        ) {
            return;
        }
        let fixture = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/inspect_terminal_v1"
        ));
        let mut configured = config();
        configured.dataset = DatasetConfig::Local {
            path: fixture.to_owned(),
        };
        let imported = acquire_local_task(&configured, Path::new("/")).unwrap();
        let source =
            aiperf_eval::execution::task::source_identity::TaskSourceIdentity::from_package(
                &imported,
                imported.task.id.as_str(),
            );
        let prepared = aiperf_eval::runs::external_agent::product::prepare_terminal_run(
            &configured,
            aiperf_eval::runs::external_agent::product::TerminalTaskInputs {
                imported,
                source,
                prepared_images: None,
            },
            aiperf_eval::model::wire::task::runtime::TaskMechanismFacts {
                backend: aiperf_eval::model::wire::task::runtime::TaskMechanismBackend::Scripted,
                helper_protocol_version: aiperf_eval::model::wire::task::protocol::VERSION,
                supports_agent_protocol: true,
                startup: None,
            },
            KeylessExternalDriverEndpoint::parse("http://keyless.example/v1".into()).unwrap(),
            aiperf_eval::execution::contracts::terminal_identity::namespace::TerminalRunNonce::from_bytes(
                [91; 32],
            )
            .namespace(),
            |_| panic!("pure fixture has no host inputs"),
        )
        .unwrap();
        let job = tempfile::tempdir().unwrap();
        let output = job.path().join("fresh-terminal-output");
        let owner = publish_terminal_document(&prepared, &output, false, None).unwrap();
        assert!(!owner.plan_bytes().unwrap().is_empty());
        assert!(
            !output.join("trials").exists(),
            "only the executor creates its trial"
        );
        drop(owner);
        assert!(publish_terminal_document(&prepared, &output, false, None).is_err());
        let existing = job.path().join("existing-empty-root");
        fs::create_dir(&existing).unwrap();
        assert!(publish_terminal_document(&prepared, &existing, false, None).is_err());
        assert!(!existing.join("plan.json").exists());
    }
    #[cfg(unix)]
    fn terminal_expected_source(
        source: &aiperf_eval::execution::task::source_identity::TaskSourceIdentity,
    ) -> aiperf_eval::runs::run_plan::terminal::TerminalPlanSource {
        aiperf_eval::runs::run_plan::terminal::TerminalPlanSource {
            name: source.name.clone(),
            ordinal: source.ordinal,
            dataset_name: source.dataset_name.clone(),
            lock_sha256: source.lock_sha256.clone(),
            selection_sha256: source.selection_sha256.clone(),
            harbor_sha256: source.harbor_sha256.clone(),
            source_digest: source.source_digest.clone(),
            normalized_package_digest: source.normalized_package_digest.clone(),
        }
    }

    #[cfg(unix)]
    fn terminal_fixture_ledger_entry(
        source: &aiperf_eval::execution::task::source_identity::TaskSourceIdentity,
    ) -> aiperf_eval::runs::trial::images::ledger::ImageLedgerEntry {
        aiperf_eval::runs::trial::images::ledger::ImageLedgerEntry {
            authored_step_ordinal: None,
            agent_workdir: None,
            schema: aiperf_eval::runs::trial::images::ledger::IMAGE_LEDGER_SCHEMA.to_owned(),
            task: source.name.clone(),
            ordinal: source.ordinal,
            lock_sha256: source.lock_sha256.clone(),
            normalized_package_digest: source.normalized_package_digest.as_str().to_owned(),
            built_image_id: format!("sha256:{}", "b".repeat(64)),
            image_id: format!("sha256:{}", "b".repeat(64)),
            os: "linux".to_owned(),
            architecture: "amd64".to_owned(),
            uv: aiperf_eval::runs::trial::images::ledger::UvRecord {
                version: None,
                path: None,
                is_proven: false,
            },
            built_size_bytes: 1,
            size_bytes: 1,
            emulation: None,
            verifier: None,
        }
    }

    #[test]
    #[cfg(unix)]
    fn fake_terminal_clock_drives_sleeps_and_deadlines() {
        let provider =
            LocalProvider::Fake(aiperf_eval::runs::trial::fake::FakeContainerState::new(
                aiperf_eval::runs::trial::fake::FakeScript::default(),
            ));
        block_on_terminal(&provider, |clock| async move {
            assert!(clock.is_virtual());
            assert_eq!(clock.now_ns(), 0);
            clock.clone().sleep(5_000_000).await;
            assert!(clock.now_ns() >= 5_000_000);
            let deadline = clock.now_ns() + 10_000_000;
            assert!(
                aiperf_core::clock::timeout_at(&clock, deadline, std::future::pending::<()>())
                    .await
                    .is_err()
            );
            assert!(clock.now_ns() >= deadline);
        })
        .unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn terminal_document_framed_sources_preserve_inputs_and_reporting() {
        use aiperf_core::digest::artifact_digest::ArtifactDigest;
        use aiperf_eval::execution::contracts::adapter_protocol::{
            AdapterEnvelope, AdapterMessage, HostEnvelope, HostMessage, ProtocolCapability,
        };
        use aiperf_eval::model::wire::task::runtime::TaskMechanismBackend;
        use aiperf_eval::runs::external_agent::product::description::{
            DescriptionInputs, resolve_description,
        };
        use aiperf_eval::runs::run_plan::{ownership::DirectRunOwner, terminal::TerminalPlanV1};
        use aiperf_eval::runs::trial::fake::{FakeContainerState, FakeScript};
        const TEST: &str = concat!(
            module_path!(),
            "::",
            stringify!(terminal_document_framed_sources_preserve_inputs_and_reporting)
        );
        for (mode, expected_answer, late_cancel) in [
            ("local", "42", false),
            ("local", "wrong", false),
            ("git", "42", false),
            ("git", "wrong", false),
            ("v1", "42", false),
            ("v1", "wrong", false),
            ("v2", "42", false),
            ("v2", "wrong", false),
            ("local", "42", true),
        ] {
            if let Some(captured) = crate::isolation::captured_child_output(
                TEST,
                &[
                    ("AIPERF_TERMINAL_SOURCE_CASE", Some(mode)),
                    ("AIPERF_TERMINAL_EXPECTED_ANSWER", Some(expected_answer)),
                    ("AIPERF_TERMINAL_LATE_CANCEL", late_cancel.then_some("1")),
                    // The framed terminal run's future chain overflows the
                    // stock 2 MiB harness thread in the child process; the env
                    // is the only lever on a spawned harness thread's stack.
                    ("RUST_MIN_STACK", Some("16777216")),
                ],
            ) {
                let stdout = String::from_utf8(captured.stdout).unwrap();
                let summaries: Vec<serde_json::Value> = stdout
                    .lines()
                    .filter_map(|line| {
                        let start = line.find('{')?;
                        let document: serde_json::Value =
                            serde_json::from_str(&line[start..]).ok()?;
                        (document["schema_version"] == "aiperf.eval.run-summary/1")
                            .then_some(document)
                    })
                    .collect();
                assert_eq!(summaries.len(), 2, "{mode}/{expected_answer}: {stdout}");
                let summary = &summaries[0];
                let mut reused = summaries[1].clone();
                let qualification = reused
                    .as_object_mut()
                    .unwrap()
                    .remove("original_result_reuse")
                    .unwrap();
                assert_eq!(reused, *summary);
                assert_eq!(qualification["private_inputs"], "not_read_or_evaluated");
                assert_eq!(
                    qualification["effective_private_input_equality"],
                    "unestablished"
                );
                assert_eq!(qualification["acquisition"], "not_performed");
                assert_eq!(
                    summary["reward"],
                    if expected_answer == "42" { 1.0 } else { 0.0 }
                );
                assert_eq!(summary["capture"], "missing");
                assert_eq!(summary["model_metrics"], "absent");
                assert!(summary["stop"].is_null());
                assert!(summary["external_agent"].is_null());
                assert!(summary.get("counters").is_none());
                assert!(summary.get("ledger").is_none());
                assert!(summary["external_terminal"].is_object());
                let elapsed = summary["external_wall_time_ns"].as_u64().unwrap();
                assert!(
                    (5_000_000..=6_000_000).contains(&elapsed),
                    "scripted terminal delay must be accounted: {elapsed}"
                );
                assert_eq!(
                    summary["prepared_image_observations"]["status"],
                    if matches!(mode, "v1" | "v2") {
                        "recorded_prepared_images"
                    } else {
                        "unrecorded"
                    }
                );
                let runtime: aiperf_eval::execution::contracts::terminal_identity::TerminalRuntimeV1 =
                    serde_json::from_value(summary["terminal_runtime"].clone()).unwrap();
                assert_eq!(runtime.mechanism().backend, TaskMechanismBackend::Scripted);
                assert!(!stdout.contains("discard-me"));
                assert!(!stdout.contains("binding-reread-canary"));
                continue;
            }
            let mode = std::env::var("AIPERF_TERMINAL_SOURCE_CASE").unwrap();
            let expected_answer = std::env::var("AIPERF_TERMINAL_EXPECTED_ANSWER").unwrap();
            let late_cancel = std::env::var_os("AIPERF_TERMINAL_LATE_CANCEL").is_some();
            let fixture = Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/inspect_terminal_v1"
            ));
            let job = tempfile::tempdir().unwrap();
            let repository = tempfile::tempdir().unwrap();
            terminal_fixture_git(repository.path(), &["init", "--quiet"]);
            for directory in ["first", "last", "middle", "fourth"] {
                let target = repository.path().join(directory);
                for name in [
                    "adapters.toml",
                    "instruction.md",
                    "task.toml",
                    "environment/Dockerfile",
                    "environment/driver.py",
                    "environment/inspect_task.py",
                    "tests/test.sh",
                    "tools/inspect-version.txt",
                ] {
                    let path = target.join(name);
                    fs::create_dir_all(path.parent().unwrap()).unwrap();
                    fs::copy(fixture.join(name), path).unwrap();
                }
            }

            terminal_fixture_git(repository.path(), &["add", "."]);
            terminal_fixture_git(
                repository.path(),
                &["commit", "--quiet", "-m", "Original Inspect fixture"],
            );
            let revision = terminal_fixture_git(repository.path(), &["rev-parse", "HEAD"]);
            let mut document = config_document();
            let url = "https://example.invalid/terminal-fixtures.git";
            let mut ledger_path = job.path().join("images.jsonl");
            let expected_files = if mode == "v2" {
                BTreeMap::from([(
                    "metrics/λ + original.py".to_owned(),
                    b"# original document shared metric\n".to_vec(),
                )])
            } else {
                BTreeMap::new()
            };
            let mut expected_source = None;
            let mut original_entry = None;
            document["dataset"] = match mode.as_str() {
                "local" => {
                    serde_json::json!({"kind":"local", "path":repository.path().join("first")})
                }
                "git" => {
                    serde_json::json!({"kind":"git", "repository":repository.path(), "revision":revision, "path":"first"})
                }
                "v1" | "v2" => {
                    use aiperf_eval::execution::task::source_identity::TaskSourceIdentity;
                    let source;
                    let imported = if mode == "v1" {
                        let registry = serde_json::to_vec(&serde_json::json!([{
                            "name":"terminal-fixture", "version":"1.0", "description":"original pinned Inspect tasks",
                            "tasks":[
                                {"name":"shared", "git_url":url, "git_commit_id":revision, "path":"first"},
                                {"name":"shared", "git_url":url, "git_commit_id":revision, "path":"last"}
                            ]
                        }])).unwrap();
                        let metadata = aiperf_eval::source::import::resolve_metadata_lock(
                            &registry,
                            "https://example.invalid/registry.git",
                            &"a".repeat(40),
                            "terminal-fixture",
                            "1.0",
                        )
                        .unwrap();
                        let (lock, _) = aiperf_eval::source::import::acquire_dataset_lock(
                            metadata,
                            &std::collections::HashMap::from([(
                                url.to_owned(),
                                repository.path().to_str().unwrap().to_owned(),
                            )]),
                            &NativeSourceAcquirer,
                            aiperf_eval::model::wire::import::HarborDatasetSourceLimits {
                                bytes: 1024 * 1024,
                                entries: 100,
                            },
                        )
                        .unwrap();

                        let selection = lock
                            .select_ordinals(&["shared".into()], &[1], None)
                            .unwrap();
                        source = TaskSourceIdentity::from_v1(&lock, &selection, 1).unwrap();
                        assert_eq!(selection.ordinals(), &[1]);
                        fs::write(
                            job.path().join("dataset.lock.json"),
                            serde_json::to_vec(&lock).unwrap(),
                        )
                        .unwrap();
                        HarborImporter::new(&NativeSourceAcquirer)
                            .import(
                                &HarborSource::local(
                                    repository.path().join("last").to_string_lossy(),
                                )
                                .unwrap(),
                            )
                            .unwrap()
                    } else {
                        use aiperf_eval::model::wire::dataset::{
                            DatasetFile, DatasetProvenance, DatasetRelease, DatasetReleaseMember,
                            DatasetTaskSource,
                        };
                        use aiperf_eval::source::hub::{
                            HubClient, HubError,
                            config::HubConfig,
                            transport::{HubRequest, HubResponse, HubTransport},
                        };
                        use sha2::{Digest, Sha256};
                        use std::{collections::VecDeque, sync::Mutex};
                        struct SharedFiles(Mutex<VecDeque<HubResponse>>);
                        impl HubTransport for &SharedFiles {
                            fn send(&self, _: HubRequest) -> Result<HubResponse, HubError> {
                                Ok(self
                                    .0
                                    .lock()
                                    .unwrap()
                                    .pop_front()
                                    .expect("unexpected warmup request"))
                            }
                        }
                        let fake = SharedFiles(Mutex::new(VecDeque::from([HubResponse {
                            status: 200,
                            body: expected_files.values().next().unwrap().clone(),
                            retry_after: None,
                            location: None,
                            upload_offset: None,
                        }])));
                        let release = DatasetRelease::new(
                            "terminal-fixture-v2".into(),
                            "1.0".into(),
                            DatasetProvenance::Hub {
                                service: "https://example.invalid".into(),
                            },
                            ["first", "last", "middle", "fourth"]
                                .into_iter()
                                .enumerate()
                                .map(|(ordinal, path)| DatasetReleaseMember {
                                    ordinal: ordinal as u32,
                                    name: format!("member-{ordinal}"),
                                    root_filter_name: None,
                                    source: DatasetTaskSource::Git {
                                        url: url.into(),
                                        commit: revision.clone(),
                                        path: path.into(),
                                    },
                                })
                                .collect(),
                            expected_files
                                .iter()
                                .map(|(path, bytes)| DatasetFile {
                                    path: path.clone(),
                                    storage_path: "fixture/original-metric.py".into(),
                                    content_hash: format!("{:x}", Sha256::digest(bytes)),
                                })
                                .collect(),
                            vec![],
                        )
                        .unwrap();
                        let selection = release.select_ordinals(&[3], None).unwrap();
                        let hub = HubClient::with_transport(HubConfig::anonymous().unwrap(), &fake);
                        let prepared = aiperf_eval::source::selected::acquire(
                            &hub,
                            release,
                            selection,
                            &aiperf_eval::source::cache::CacheOptions {
                                root: job.path().join("source-cache"),
                                offline: false,
                                allow_full_tree: true,
                            },
                            aiperf_eval::model::wire::import::HarborDatasetSourceLimits {
                                bytes: 1024 * 1024,
                                entries: 100,
                            },
                            &std::collections::HashMap::from([(
                                url.to_owned(),
                                repository.path().to_str().unwrap().to_owned(),
                            )]),
                            None,
                        )
                        .unwrap();
                        assert!(fake.0.lock().unwrap().is_empty());
                        assert_eq!(prepared.files, expected_files);
                        ledger_path = job
                            .path()
                            .join("source-cache/images")
                            .join(prepared.lock.digest_sha256())
                            .join("as-published-v1.jsonl");
                        fs::create_dir_all(ledger_path.parent().unwrap()).unwrap();
                        assert_eq!(prepared.lock.selection().ordinals(), &[3]);
                        assert_eq!(prepared.tasks.len(), 1);
                        source = TaskSourceIdentity::from_v2(&prepared.lock, 3).unwrap();
                        fs::write(
                            job.path().join("dataset.lock.json"),
                            prepared.lock.to_json_bytes().unwrap(),
                        )
                        .unwrap();
                        prepared.tasks.into_iter().next().unwrap()
                    };
                    assert!(source.matches_imported(&imported));
                    let mut entry = terminal_fixture_ledger_entry(&source);
                    let metadata =
                        aiperf_eval::execution::task::selection::separate_verifier_metadata(
                            &imported.package,
                        )
                        .unwrap();
                    let binding = metadata.as_ref().unwrap();
                    entry.verifier = Some(
                        aiperf_eval::runs::trial::images::ledger::VerifierImageLedgerEntry {
                            image_selection: None,
                            compose_cache_observation: None,
                            workdir: binding.workdir.clone().unwrap_or_else(|| "/".into()),
                            source_digest: binding.source_digest.clone(),
                            built_image_id: format!("sha256:{}", "c".repeat(64)),
                            image_id: format!("sha256:{}", "c".repeat(64)),
                            os: "linux".into(),
                            architecture: "amd64".into(),
                            uv: aiperf_eval::runs::trial::images::ledger::UvRecord {
                                version: Some("unreviewed".into()),
                                path: Some("/uv".into()),
                                is_proven: false,
                            },
                            built_size_bytes: 2,
                            size_bytes: 2,
                            emulation: None,
                        },
                    );

                    let mut writer =
                        aiperf_eval::runs::trial::images::ledger::ImageLedgerWriter::open(
                            &ledger_path,
                        )
                        .unwrap();
                    writer.append(entry.clone()).unwrap();
                    drop(writer);
                    document["sandbox"]["image_ledger"] = serde_json::json!(ledger_path);
                    let dataset = serde_json::json!({"kind":"harbor", "lock":"dataset.lock.json", "repositories":{url:repository.path()}, "fetch":false,"tasks":[source.name.clone()], "selected_ordinals":[source.ordinal]});
                    expected_source = Some(source);
                    original_entry = Some(entry);
                    dataset
                }
                _ => panic!("unexpected source case"),
            };
            let lock_path = job.path().join("dataset.lock.json");
            let original_lock = if matches!(mode.as_str(), "v1" | "v2") {
                let mut bytes = fs::read(&lock_path).unwrap();
                bytes.extend_from_slice(b"\n  \n");
                fs::write(&lock_path, &bytes).unwrap();
                Some(bytes)
            } else {
                None
            };
            document["agent"]["model_binding"] = "binding.toml".into();
            document["run"] = serde_json::json!({"seed":19});
            let binding_path = job.path().join("binding.toml");
            fs::write(&binding_path, "version = 1\n[external_driver_binding]\nbase_url = \"http://keyless.example/v1\"\n").unwrap();
            let config_path = job.path().join("terminal.yaml");
            let original_authoring = format!(
                "# exact private original document\n{}\n# original trailing comment\n",
                serde_yaml::to_string(&document).unwrap()
            )
            .into_bytes();
            fs::write(&config_path, &original_authoring).unwrap();
            let reference = format!("sha256:{}", "b".repeat(64));
            let verifier_reference = format!("sha256:{}", "c".repeat(64));
            let store_path = job.path().join("images.json");
            let images = BTreeMap::from([
                (
                    reference.clone(),
                    serde_json::json!(["agent", {"/work/inspect-answer.txt":"42"}]),
                ),
                (
                    verifier_reference.clone(),
                    serde_json::json!(["grader", {
                        "/tests/test.sh":"bundled verifier",
                        "/tests/fake-expect.json":serde_json::to_string(&serde_json::json!({"/work/inspect-answer.txt":expected_answer})).unwrap()
                    }]),
                ),
            ]);
            fs::write(&store_path, serde_json::to_vec(&serde_json::json!({
                "images":images, "tags":{}, "workdirs":{reference.clone():"/", verifier_reference.clone():"/"}
            })).unwrap()).unwrap();
            let state = FakeContainerState::new(FakeScript {
                image_store: Some(store_path),
                ..Default::default()
            });
            let output = job.path().join("fresh-terminal-output");
            let retained_source = std::cell::RefCell::new(None);
            let retained_description = std::cell::RefCell::new(None);
            let late_cancel_observed = std::rc::Rc::new(std::cell::Cell::new(false));
            if late_cancel {
                let observed = late_cancel_observed.clone();
                let published = output.clone();
                TERMINAL_PUBLICATION_TEST_HOOK.with(|slot| {
                    assert!(slot.borrow().is_none());
                    *slot.borrow_mut() = Some(Box::new(move |cancellation| {
                        let plan = TerminalPlanV1::from_slice(&fs::read(published.join("plan.json")).unwrap()).unwrap();
                        let path = published.join(plan.fields().trial_key.directory().as_str()).join("trial.json");
                        let original: aiperf_eval::execution::contracts::terminal_result::TerminalTrialRecord = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
                        original.validate().unwrap();
                        assert_eq!(original.completion.unwrap().disposition, aiperf_eval::execution::contracts::terminal_result::TerminalCommandDisposition::Completed);
                        assert_eq!(original.reward, Some(1.0));
                        cancellation.cancel();
                        assert!(cancellation.is_cancelled());
                        observed.set(true);
                    }));
                });
            }
            let result = run_document(
                &config_path,
                &output,
                Presentation {
                    ui: UiType::None,
                    is_explicit: true,
                },
                None,
                &harbor_style::ShortcutFlags::default(),
                None,
                |config, inputs, namespace| {
                    assert!(inputs.source.matches_imported(&inputs.imported));
                    assert_eq!(
                        inputs.imported.task.id.as_str(),
                        "example/inspect-terminal-v1"
                    );
                    if let Some(expected) = &expected_source {
                        assert_eq!(&inputs.source, expected);
                        assert_eq!(
                            inputs.prepared_images.as_ref().unwrap().entry(),
                            original_entry.as_ref().unwrap()
                        );
                    } else {
                        assert_eq!(inputs.source.ordinal, 0);
                        assert!(inputs.prepared_images.is_none());
                    }
                    *retained_source.borrow_mut() = Some(inputs.source.clone());
                    let tag = format!(
                        "aiperf-eval-task:{}",
                        &inputs.source.normalized_package_digest.bare_hex()[..16]
                    );
                    if expected_source.is_none() {
                        state
                            .set_image_build_outputs(vec![
                                (tag.clone(), reference.clone()),
                                (format!("{tag}-verifier"), verifier_reference.clone()),
                            ])
                            .unwrap();
                    }
                    let provider = LocalProvider::Fake(state.clone());
                    let mut anticipated = provider.ordinary_runtime_facts()?;
                    assert!(!anticipated.supports_agent_protocol);
                    anticipated.supports_agent_protocol = true;
                    *retained_description.borrow_mut() =
                        Some((config.clone(), anticipated.clone()));
                    let preview = resolve_description(DescriptionInputs {
                        config,
                        task: inputs,
                        mechanism: anticipated.clone(),
                        namespace,
                        has_opaque_environment: false,
                        implementation_package_version: env!("CARGO_PKG_VERSION"),
                    })?;
                    let mut stdout = serde_json::to_vec(&AdapterEnvelope::new(
                        preview.trial.trial_id().as_str(),
                        "startup",
                        0,
                        "hello",
                        AdapterMessage::Ready {
                            protocol_version: 1,
                            capabilities: vec![ProtocolCapability::Driver],
                            implementation_digest: ArtifactDigest::from_bytes(
                                b"external-driver-transaction",
                            ),
                        },
                    ))
                    .unwrap();
                    stdout.push(b'\n');
                    stdout.extend(
                        serde_json::to_vec(&AdapterEnvelope::new(
                            preview.trial.trial_id().as_str(),
                            "external-driver-terminal",
                            1,
                            "external-driver-terminal",
                            AdapterMessage::TrialTerminalCandidate {
                                output: serde_json::json!({"private":"discard-me", "score":99}),
                            },
                        ))
                        .unwrap(),
                    );
                    stdout.push(b'\n');

                    let argv = inputs
                        .imported
                        .package
                        .native_graph()
                        .unwrap()
                        .driver_adapter()
                        .unwrap()
                        .container_argv();
                    assert_eq!(argv, ["/environment/driver.py"]);
                    state.set_agent_protocol_transcript(argv, stdout);
                    state.set_agent_protocol_terminal_delay_ns(5_000_000);
                    assert_eq!(provider.ordinary_runtime_facts()?, anticipated);
                    // Source, binding and any ledger were consumed before this callback: replacement must
                    // neither reacquire source nor reopen private binding authority.
                    fs::write(&binding_path, "binding-reread-canary").unwrap();
                    fs::write(&config_path, "authoring-reread-canary").unwrap();
                    if original_lock.is_some() {
                        fs::write(&lock_path, "lock-reread-canary").unwrap();
                    }
                    if original_entry.is_some() {
                        fs::write(&ledger_path, "ledger-reread-canary").unwrap();
                    }
                    if mode == "v2" {
                        fs::rename(
                            job.path().join("source-cache"),
                            job.path().join("retained-source-cache"),
                        )
                        .unwrap();
                    }
                    fs::rename(repository.path(), job.path().join("retained-source")).unwrap();
                    fs::create_dir(repository.path()).unwrap();
                    Ok(provider)
                },
            )
            .unwrap();
            assert_eq!(
                result, 0,
                "an independently graded zero reward is not an infrastructure fault"
            );
            assert_eq!(
                late_cancel_observed.get(),
                late_cancel,
                "one-shot post-publication cancellation hook must execute"
            );
            TERMINAL_PUBLICATION_TEST_HOOK.with(|slot| assert!(slot.borrow().is_none()));
            let source = retained_source.into_inner().unwrap();
            let owner = DirectRunOwner::acquire(&output).unwrap();
            let bytes = owner.plan_bytes().unwrap();
            let plan = TerminalPlanV1::from_slice(&bytes).unwrap();
            assert!(plan.fields().source == terminal_expected_source(&source));
            let archive =
                aiperf_eval::runs::run_plan::terminal_inputs::read_terminal_input_archive(
                    owner.directory().unwrap(),
                    &bytes,
                )
                .unwrap()
                .unwrap();
            assert_eq!(
                archive.inputs.dataset_lock_json.is_some(),
                original_lock.is_some()
            );
            assert_eq!(
                fs::read(output.join("eval.yaml")).unwrap(),
                original_authoring
            );
            if let Some(original) = &original_lock {
                assert_eq!(
                    &fs::read(output.join("dataset.lock.json")).unwrap(),
                    original
                );
            } else {
                assert!(!output.join("dataset.lock.json").exists());
            }
            let context =
                aiperf_eval::runs::run_plan::terminal_inputs::read_terminal_retained_context(
                    owner.directory().unwrap(),
                    &bytes,
                    aiperf_eval::model::wire::import::HarborDatasetSourceLimits {
                        bytes: 1024 * 1024,
                        entries: 100,
                    },
                )
                .unwrap()
                .unwrap();
            assert_eq!(context.config_yaml, original_authoring);
            assert_eq!(context.dataset_lock_json.as_ref(), original_lock.as_ref());
            let requested = harbor_style::terminal_request::document(
                &config_path,
                &harbor_style::ShortcutFlags::default(),
            )
            .unwrap();
            assert_eq!(
                context.request_source_json.as_deref(),
                Some(requested.as_slice())
            );
            let archived_config: EvalRunConfig =
                serde_yaml::from_slice(&context.config_yaml).unwrap();
            let imported = context.source.unwrap();
            assert_eq!(imported.report.source_digest, source.source_digest);
            assert_eq!(
                imported.report.normalized_digest,
                source.normalized_package_digest
            );
            assert_eq!(context.dataset_files.is_some(), original_lock.is_some());
            assert_eq!(
                context.dataset_files.as_ref(),
                original_lock.as_ref().map(|_| &expected_files)
            );
            let association: serde_json::Value =
                serde_json::from_slice(&owner.read_terminal_association_bytes().unwrap()).unwrap();
            assert_eq!(
                association["source"],
                serde_json::to_value(&plan.fields().source).unwrap()
            );
            assert_eq!(
                association["core"]["trial_key"],
                serde_json::to_value(&plan.fields().trial_key).unwrap()
            );
            assert_eq!(
                association["plan_digest"],
                serde_json::to_value(ArtifactDigest::from_bytes(&bytes)).unwrap()
            );
            assert_eq!(
                association["image_ledger_entry"],
                serde_json::to_value(&original_entry).unwrap()
            );
            let trial = output.join(plan.fields().trial_key.directory().as_str());
            let bytes = fs::read(trial.join("trial.json")).unwrap();
            let raw: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            let original: aiperf_eval::execution::contracts::terminal_result::TerminalTrialRecord =
                serde_json::from_slice(&bytes).unwrap();
            original.validate().unwrap();
            let elapsed = original.external_wall_time_ns.unwrap();
            assert!(
                (5_000_000..=6_000_000).contains(&elapsed),
                "retained timing must include the scripted delay: {elapsed}"
            );
            let (original_config, original_mechanism) = retained_description.into_inner().unwrap();
            let core: aiperf_eval::execution::contracts::terminal_identity::association::TerminalAssociationV1 =
                serde_json::from_value(association["core"].clone()).unwrap();
            let readback = aiperf_eval::runs::external_agent::product::association::result::read_terminal_result(
                aiperf_eval::runs::external_agent::product::association::TerminalAssociationReadContext {
                    config: &original_config, imported: &imported, source: &source,
                    mechanism: &original_mechanism, has_opaque_environment: false,
                    implementation_package_version: env!("CARGO_PKG_VERSION"), nonce: core.nonce,
                }, &owner, u64::MAX,
            ).unwrap();
            assert_eq!(serde_json::to_value(readback.record()).unwrap(), raw);
            assert_eq!(
                readback.qualification().has_recorded_prepared_selection,
                original_entry.is_some()
            );
            assert!(readback.qualification().capture_bytes_match_original_seal);
            let reemitted = readback.into_original_result().unwrap();
            assert_eq!(reemitted.summary.reward, original.reward);
            assert_eq!(terminal_exit_code(reemitted.disposition), result);
            let read_retained = || {
                aiperf_eval::runs::external_agent::product::association::result::read_retained_terminal_result(
                &archived_config, &imported, &source, &owner, u64::MAX,
            )
            };
            let read_retained_closure = || {
                aiperf_eval::runs::external_agent::product::association::closure::read_retained_terminal_agent_closure(
                    &archived_config, &imported, &source, &owner, u64::MAX,
                )
            };
            let closure_effects = state.log();
            let original_closed = read_retained_closure().unwrap().unwrap();
            assert_eq!(original_closed.stage.execution, core.execution);
            assert_eq!(
                original_closed.prepared_image_entry.is_some(),
                original_entry.is_some()
            );
            assert_eq!(state.log(), closure_effects);
            let retained = read_retained().unwrap();
            assert_eq!(serde_json::to_value(retained.record()).unwrap(), raw);
            assert_eq!(
                terminal_exit_code(retained.into_original_result().unwrap().disposition),
                result
            );
            fs::write(
                output.join("eval.yaml"),
                b"changed required original authoring",
            )
            .unwrap();
            assert!(
                read_retained().is_err(),
                "retained completion cannot bypass required archival completeness"
            );
            assert!(
                read_retained_closure().is_err(),
                "closed-stage readback cannot bypass original input completeness"
            );
            fs::write(output.join("eval.yaml"), &original_authoring).unwrap();
            assert!(read_retained_closure().unwrap().is_some());
            assert_eq!(read_retained().unwrap().record().reward, original.reward);
            assert_eq!(
                original.completion.unwrap().disposition,
                aiperf_eval::execution::contracts::terminal_result::TerminalCommandDisposition::Completed
            );
            assert_eq!(
                original.reward,
                Some(if expected_answer == "42" { 1.0 } else { 0.0 })
            );
            assert_eq!(raw["task_id"], plan.fields().trial_key.repetition.task_id);
            assert_eq!(raw["image_id"], reference);
            assert_eq!(raw["verifier_image_id"], verifier_reference);
            for field in ["stop", "counters", "ledger", "trajectory"] {
                assert_eq!(raw.get(field), Some(&serde_json::Value::Null));
            }
            assert!(!String::from_utf8(bytes).unwrap().contains("discard-me"));
            let report = aiperf_eval::runs::reporting::reader::read_run_dir(&output).unwrap();
            let observed =
                &report.profiles[&plan.fields().trial_key.repetition.endpoint_profile_id].tasks[0]
                    .repetitions[0];
            assert_eq!(
                observed.reward,
                Some(if expected_answer == "42" { 1.0 } else { 0.0 })
            );
            assert_eq!(
                serde_json::to_value(&observed.external_terminal).unwrap(),
                raw["external_terminal"]
            );
            assert!(observed.stop.is_none());
            assert!(observed.counters.is_none());
            let (starts, stops, input) = state.agent_protocol_observations();
            assert_eq!((starts, stops), (1, 0));
            let frames: Vec<HostEnvelope> = input
                .split(|byte| *byte == b'\n')
                .filter(|bytes| !bytes.is_empty())
                .map(|bytes| serde_json::from_slice(bytes).unwrap())
                .collect();
            assert!(matches!(
                frames.as_slice(),
                [
                    HostEnvelope {
                        message: HostMessage::Hello { .. },
                        ..
                    },
                    HostEnvelope {
                        message: HostMessage::RequestTrialTerminal { .. },
                        ..
                    }
                ]
            ));
            assert_eq!(
                state.image_build_requests().len(),
                if original_entry.is_some() { 0 } else { 2 }
            );
            assert_eq!(state.live_containers(), 0);
            let result_path = trial.join("trial.json");
            let original_bytes = fs::read(&result_path).unwrap();
            let operations = state.log();
            let private_loads = super::super::task_environment::load_calls();
            drop(owner);
            assert_eq!(
                resume_run(&[output.to_str().unwrap().to_owned()]).unwrap(),
                result
            );
            assert_eq!(state.log(), operations);
            assert_eq!(super::super::task_environment::load_calls(), private_loads);
            assert_eq!(fs::read(&result_path).unwrap(), original_bytes);
            let mut unknown = raw.clone();
            unknown.as_object_mut().unwrap().remove("completion");
            fs::write(&result_path, serde_json::to_vec(&unknown).unwrap()).unwrap();
            assert!(resume_run(&[output.to_str().unwrap().to_owned()]).is_err());
            fs::write(&result_path, &original_bytes).unwrap();
            let plan_path = output.join("plan.json");
            let original_plan = fs::read(&plan_path).unwrap();
            let mut downgraded: serde_json::Value = serde_json::from_slice(&original_plan).unwrap();
            downgraded["schema"] = serde_json::json!("aiperf.eval/1");
            fs::write(&plan_path, serde_json::to_vec(&downgraded).unwrap()).unwrap();
            assert!(
                resume_run(&[output.to_str().unwrap().to_owned()]).is_err(),
                "protected terminal evidence cannot select an ordinary fallback"
            );
            fs::write(&plan_path, &original_plan).unwrap();
            assert_eq!(
                super::super::report::run(&[output.to_str().unwrap().to_owned()]).unwrap(),
                0,
                "standalone report must accept terminal sources including V2 locks"
            );
            assert!(output.join("report.json").is_file());
            assert!(output.join("report.md").is_file());
            assert!(!output.join("dataset-metrics.json").exists());
            assert_eq!(state.log(), operations);
            assert_eq!(super::super::task_environment::load_calls(), private_loads);
            {
                use aiperf_eval::model::wire::verification_pass::VerificationPassCompletion;
                use aiperf_eval::runs::trial::fake::{FakeFault, FakeOperation};
                // Fresh providers have no Agent protocol transcript. Retain only the
                // fixture's explicit build outputs, not its original Agent session.
                let fresh_provider = |faults: Vec<FakeFault>| {
                    let fresh = FakeContainerState::new(FakeScript {
                        faults,
                        image_store: Some(job.path().join("images.json")),
                        ..Default::default()
                    });
                    if original_entry.is_none() {
                        let tag = format!(
                            "aiperf-eval-task:{}",
                            &source.normalized_package_digest.bare_hex()[..16]
                        );
                        fresh
                            .set_image_build_outputs(vec![
                                (tag.clone(), reference.clone()),
                                (format!("{tag}-verifier"), verifier_reference.clone()),
                            ])
                            .unwrap();
                    }
                    fresh
                };
                let stage_bytes = fs::read(trial.join("agent-stage.json")).unwrap();
                let closure_bytes = fs::read(trial.join("agent-closed.json")).unwrap();
                for reserved in ["verify-2", "verify-1"] {
                    fs::create_dir(trial.join(reserved)).unwrap();
                    let fresh = fresh_provider(Vec::new());
                    aiperf_eval::runs::external_agent::product::association::execution::replace_trial_before_inventory_once();
                    assert!(
                        regrade_retained(&output, |_| Ok(LocalProvider::Fake(fresh.clone())))
                            .is_err()
                    );
                    assert!(fresh.log().is_empty());
                    assert!(!trial.join("verify-3").exists());
                    let held = trial.with_file_name("held-original-trial");
                    assert!(held.join(reserved).is_dir());
                    assert!(!trial.join("verify-1").exists());
                    // The replacement is admissible: reopening it would start a pass,
                    // not reproduce the original unresolved-custody refusal.
                    assert_eq!(fs::read_dir(&trial).unwrap().count(), 0);
                    // Restore only the synthetic replacement and empty fault fixture.
                    fs::remove_dir(&trial).unwrap();
                    fs::rename(held, &trial).unwrap();
                    fs::remove_dir(trial.join(reserved)).unwrap();
                }
                for generation in [1, 2] {
                    let fresh = fresh_provider(Vec::new());
                    if generation == 1 {
                        aiperf_eval::runs::external_agent::product::association::execution::replace_trial_after_inventory_once();
                    }
                    assert_eq!(
                        regrade_retained(&output, |_| Ok(LocalProvider::Fake(fresh.clone())))
                            .unwrap(),
                        0
                    );
                    assert_eq!(fresh.agent_protocol_observations().0, 0);
                    assert_eq!(fresh.live_containers(), 0);
                    if generation == 1 {
                        let held = trial.with_file_name("held-original-trial");
                        assert!(held.join("verify-1/verification.json").is_file());
                        assert!(!trial.join("verify-1").exists());
                        assert_eq!(fs::read_dir(&trial).unwrap().count(), 1);
                        assert!(trial.join("verify-2").is_dir());
                        // Remove only the synthetic replacement and restore the held fixture.
                        fs::remove_dir(trial.join("verify-2")).unwrap();
                        fs::remove_dir(&trial).unwrap();
                        fs::rename(held, &trial).unwrap();
                    }
                    let directory = trial.join(format!("verify-{generation}"));
                    let completion: VerificationPassCompletion = serde_json::from_slice(
                        &fs::read(directory.join("verification.json")).unwrap(),
                    )
                    .unwrap();
                    assert_eq!(completion.pass.generation.get(), generation);
                    assert_eq!(completion.pass.trial, plan.fields().trial_key);
                    assert!(completion.has_closed_resources());
                    assert!(matches!(&completion.verification,
                        aiperf_eval::model::wire::trial::record::VerifyRecord::Verified { metrics, .. }
                        if metrics.get("reward") == Some(&if expected_answer == "42" { 1.0 } else { 0.0 })));
                    let started: aiperf_eval::model::wire::verification_pass::VerificationPassRecord =
                        serde_json::from_slice(&fs::read(directory.join("started.json")).unwrap())
                            .unwrap();
                    assert_eq!(completion.pass, started);
                    assert_eq!(started.execution().generation, generation);
                    use aiperf_eval::model::wire::task::resource_custody::{
                        TaskResourceCustodyEventV1 as CustodyEvent, TaskResourceCustodyHistory,
                    };
                    let held_directory = fs::File::open(&directory).unwrap();
                    let (mut custody, events) =
                        aiperf_eval::execution::task_custody::TaskCustodyJournal::open_existing::<
                            CustodyEvent,
                        >(&held_directory)
                        .unwrap();
                    assert_eq!(custody.committed_prefix().unwrap().records, 5);
                    assert!(
                        !directory.join("custody").exists(),
                        "fresh verifier must retain the original pass recorder"
                    );
                    let history = TaskResourceCustodyHistory::from_events(events.clone()).unwrap();
                    assert_eq!(history.execution(), &started.execution());
                    assert_eq!(
                        history.role(),
                        aiperf_eval::model::wire::task::runtime::TaskRole::Verifier
                    );
                    assert_eq!(history.unresolved_resources().count(), 0);
                    let [
                        CustodyEvent::Binding { .. },
                        CustodyEvent::CreateIntent {
                            ordinal: 0,
                            identity: intended,
                            has_topology: false,
                        },
                        CustodyEvent::Observed {
                            ordinal: 0,
                            identity: observed,
                        },
                        CustodyEvent::DeleteRequested {
                            ordinal: 0,
                            identity: deleting,
                        },
                        CustodyEvent::Released {
                            ordinal: 0,
                            identity: released,
                        },
                    ] = events.as_slice()
                    else {
                        panic!("unexpected original verifier custody events: {events:?}");
                    };
                    assert_eq!(intended.task_id, observed.task_id);
                    assert!(!observed.generation.is_empty());
                    assert_eq!(observed, deleting);
                    assert_eq!(observed, released);
                    assert!(directory.join("stdout.txt").is_file());
                    assert!(!directory.join("agent-stage.json").exists());
                    assert!(!directory.join("trial.json").exists());
                }
                assert_eq!(fs::read(&result_path).unwrap(), original_bytes);
                assert_eq!(fs::read(&plan_path).unwrap(), original_plan);
                assert_eq!(
                    fs::read(trial.join("agent-stage.json")).unwrap(),
                    stage_bytes
                );
                assert_eq!(
                    fs::read(trial.join("agent-closed.json")).unwrap(),
                    closure_bytes
                );
                assert_eq!(state.agent_protocol_observations().0, 1);
                for (generation, fault, exit) in [
                    (3, FakeOperation::VerifierNoReward, 0),
                    (4, FakeOperation::Verifier, 3),
                ] {
                    let fresh = fresh_provider(vec![FakeFault {
                        task: "grader".into(),
                        op: fault,
                        times: 1,
                    }]);
                    assert_eq!(
                        regrade_retained(&output, |_| Ok(LocalProvider::Fake(fresh.clone())))
                            .unwrap(),
                        exit
                    );
                    let completion: VerificationPassCompletion = serde_json::from_slice(
                        &fs::read(trial.join(format!("verify-{generation}/verification.json")))
                            .unwrap(),
                    )
                    .unwrap();
                    assert!(completion.has_closed_resources());
                    if generation == 3 {
                        assert!(matches!(
                            completion.verification,
                            aiperf_eval::model::wire::trial::record::VerifyRecord::NoReward { .. }
                        ));
                    } else {
                        assert!(matches!(
                            completion.verification,
                            aiperf_eval::model::wire::trial::record::VerifyRecord::Failed(_)
                        ));
                    }
                    assert_eq!(fresh.agent_protocol_observations().0, 0);
                    assert_eq!(fresh.live_containers(), 0);
                }
                let faults = if late_cancel {
                    Vec::new()
                } else {
                    vec![FakeFault {
                        task: "grader".into(),
                        op: FakeOperation::DeleteRefused,
                        times: 1,
                    }]
                };
                let fresh = fresh_provider(faults);
                if late_cancel {
                    aiperf_eval::runs::external_agent::product::association::execution::cancel_verification_before_drain_once();
                }
                assert_eq!(
                    regrade_retained(&output, |_| Ok(LocalProvider::Fake(fresh.clone()))).unwrap(),
                    if late_cancel { 130 } else { 3 }
                );
                let completion: VerificationPassCompletion = serde_json::from_slice(
                    &fs::read(trial.join("verify-5/verification.json")).unwrap(),
                )
                .unwrap();
                assert!(!completion.has_closed_resources());
                assert_eq!(completion.interrupted, late_cancel);
                assert!(!completion.teardown_errors.is_empty());
                if late_cancel {
                    assert!(matches!(
                        completion.verification,
                        aiperf_eval::model::wire::trial::record::VerifyRecord::NotRun {}
                    ));
                }
                let fresh = fresh_provider(Vec::new());
                assert!(
                    regrade_retained(&output, |_| Ok(LocalProvider::Fake(fresh.clone()))).is_err()
                );
                assert!(fresh.log().is_empty());
                assert!(!trial.join("verify-6").exists());
                assert_eq!(fs::read(&result_path).unwrap(), original_bytes);
            }
            return;
        }
    }

    /// The terminal document route's live `--web` arm (the live
    /// single-trial attach): the run is ACCEPTED (no
    /// single-trial refusal), the viewer attaches before any execution
    /// effect and prints its loopback URL bound to the admitted plan's
    /// identity, and the framed driver journey completes unchanged on the
    /// fake runtime — the stdout summary is the route's ordinary document.
    /// (The surface's own semantics — the seeded membership, the capability
    /// map, the streamed stages and the closure-derived terminal — are the
    /// `eval_web` integration suite's; the driver's boundary reporting is the
    /// `eval-external-agent` executor test's.)
    #[test]
    #[cfg(unix)]
    fn terminal_document_web_attaches_before_execution_and_runs_unchanged() {
        use aiperf_core::digest::artifact_digest::ArtifactDigest;
        use aiperf_eval::execution::contracts::adapter_protocol::{
            AdapterEnvelope, AdapterMessage, ProtocolCapability,
        };
        use aiperf_eval::runs::external_agent::product::description::{
            DescriptionInputs, resolve_description,
        };
        use aiperf_eval::runs::trial::fake::{FakeContainerState, FakeScript};
        const TEST: &str = concat!(
            module_path!(),
            "::",
            stringify!(terminal_document_web_attaches_before_execution_and_runs_unchanged)
        );
        let job = tempfile::tempdir().unwrap();
        if let Some(captured) = crate::isolation::captured_child_output(
            TEST,
            &[
                ("AIPERF_TERMINAL_WEB_JOB", job.path().to_str()),
                // The framed terminal run's future chain overflows the stock
                // 2 MiB harness thread in the child process; the env is the
                // only lever on a spawned harness thread's stack.
                ("RUST_MIN_STACK", Some("16777216")),
            ],
        ) {
            let stderr = String::from_utf8(captured.stderr).unwrap();
            assert!(
                !stderr.contains("no live observation adapter"),
                "the terminal execution route must not refuse --web: {stderr}"
            );
            // The notice is a console log line, so the URL is the token after
            // the marker; the guidance and the `(file:line)` suffix follow it.
            let url = stderr
                .lines()
                .find_map(|line| line.split_once("eval web viewer: "))
                .and_then(|(_, rest)| rest.split_whitespace().next())
                .unwrap_or_else(|| panic!("the viewer attaches and logs its URL: {stderr}"));
            // The URL is `http://127.0.0.1:<port>/eval/<run-id>`.
            let served_id = url
                .strip_prefix("http://127.0.0.1:")
                .and_then(|rest| rest.split('/').nth(2))
                .expect("the viewer URL is the loopback page URL");
            // The served identity binds the exact admitted plan bytes — the
            // identity `eval view` derives from the same bytes.
            use sha2::Digest as _;
            let plan = fs::read(job.path().join("out/plan.json")).unwrap();
            assert_eq!(
                served_id,
                format!("{:x}", sha2::Sha256::digest(&plan)),
                "the served run id binds the admitted plan bytes: {stderr}"
            );
            let stdout = String::from_utf8(captured.stdout).unwrap();
            let summaries: Vec<serde_json::Value> = stdout
                .lines()
                .filter_map(|line| {
                    let start = line.find('{')?;
                    let document: serde_json::Value = serde_json::from_str(&line[start..]).ok()?;
                    (document["schema_version"] == "aiperf.eval.run-summary/1").then_some(document)
                })
                .collect();
            assert_eq!(summaries.len(), 1, "{stdout}");
            // The run is unchanged by observation: the framed journey's
            // ordinary document, reward and terminal record.
            assert_eq!(summaries[0]["reward"], 1.0);
            assert!(summaries[0]["external_terminal"].is_object());
            assert_eq!(summaries[0]["capture"], "missing");
            assert_eq!(summaries[0]["model_metrics"], "absent");
            assert!(!stdout.contains("discard-me"));
            return;
        }
        // The child runs against the PARENT's job directory (its path arrives
        // by environment), so the parent can verify the admitted plan's
        // identity against the served URL after the run.
        //
        // The viewer's notice is a console log line, so the child needs the
        // process console layer installed for it to reach the stderr the
        // parent scrapes: a test harness installs no subscriber of its own.
        crate::logging::init(&["eval".to_owned()]);
        let job = std::path::PathBuf::from(std::env::var("AIPERF_TERMINAL_WEB_JOB").unwrap());
        let fixture = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/inspect_terminal_v1"
        ));
        let mut document = config_document();
        document["dataset"]["path"] = serde_json::json!(fixture);
        document["agent"]["model_binding"] = "binding.toml".into();
        document["run"] = serde_json::json!({"seed":19});
        fs::write(
            job.join("binding.toml"),
            "version = 1\n[external_driver_binding]\nbase_url = \"http://keyless.example/v1\"\n",
        )
        .unwrap();
        let config_path = job.join("terminal.yaml");
        fs::write(&config_path, serde_yaml::to_string(&document).unwrap()).unwrap();
        let reference = format!("sha256:{}", "b".repeat(64));
        let verifier_reference = format!("sha256:{}", "c".repeat(64));
        let store_path = job.join("images.json");
        let images = BTreeMap::from([
            (
                reference.clone(),
                serde_json::json!(["agent", {"/work/inspect-answer.txt":"42"}]),
            ),
            (
                verifier_reference.clone(),
                serde_json::json!(["grader", {
                    "/tests/test.sh":"bundled verifier",
                    "/tests/fake-expect.json":serde_json::to_string(&serde_json::json!({"/work/inspect-answer.txt":"42"})).unwrap()
                }]),
            ),
        ]);
        fs::write(
            &store_path,
            serde_json::to_vec(&serde_json::json!({
                "images":images, "tags":{}, "workdirs":{reference.clone():"/", verifier_reference.clone():"/"}
            }))
            .unwrap(),
        )
        .unwrap();
        let state = FakeContainerState::new(FakeScript {
            image_store: Some(store_path),
            ..Default::default()
        });
        let output = job.join("out");
        let result = run_document(
            &config_path,
            &output,
            Presentation {
                ui: UiType::None,
                is_explicit: true,
            },
            Some(WebBind::default()),
            &harbor_style::ShortcutFlags::default(),
            None,
            |config, inputs, namespace| {
                let tag = format!(
                    "aiperf-eval-task:{}",
                    &inputs.source.normalized_package_digest.bare_hex()[..16]
                );
                state.set_image_build_outputs(vec![
                    (tag.clone(), reference.clone()),
                    (format!("{tag}-verifier"), verifier_reference.clone()),
                ])?;
                let provider = LocalProvider::Fake(state.clone());
                let mut anticipated = provider.ordinary_runtime_facts()?;
                anticipated.supports_agent_protocol = true;
                let preview = resolve_description(DescriptionInputs {
                    config,
                    task: inputs,
                    mechanism: anticipated.clone(),
                    namespace,
                    has_opaque_environment: false,
                    implementation_package_version: env!("CARGO_PKG_VERSION"),
                })?;
                let mut stdout = serde_json::to_vec(&AdapterEnvelope::new(
                    preview.trial.trial_id().as_str(),
                    "startup",
                    0,
                    "hello",
                    AdapterMessage::Ready {
                        protocol_version: 1,
                        capabilities: vec![ProtocolCapability::Driver],
                        implementation_digest: ArtifactDigest::from_bytes(
                            b"external-driver-transaction",
                        ),
                    },
                ))
                .unwrap();
                stdout.push(b'\n');
                stdout.extend(
                    serde_json::to_vec(&AdapterEnvelope::new(
                        preview.trial.trial_id().as_str(),
                        "external-driver-terminal",
                        1,
                        "external-driver-terminal",
                        AdapterMessage::TrialTerminalCandidate {
                            output: serde_json::json!({"private":"discard-me", "score":99}),
                        },
                    ))
                    .unwrap(),
                );
                stdout.push(b'\n');
                let argv = inputs
                    .imported
                    .package
                    .native_graph()
                    .unwrap()
                    .driver_adapter()
                    .unwrap()
                    .container_argv();
                state.set_agent_protocol_transcript(argv, stdout);
                assert_eq!(provider.ordinary_runtime_facts()?, anticipated);
                Ok(provider)
            },
        )
        .unwrap();
        assert_eq!(result, 0, "the observed terminal run completes unchanged");
        let (starts, stops, _) = state.agent_protocol_observations();
        assert_eq!(
            (starts, stops),
            (1, 0),
            "the framed driver exchange ran exactly once"
        );
    }

    #[test]
    #[cfg(unix)]
    fn terminal_shortcut_framed_preparation_reference_and_reporting_keep_one_provider() {
        use aiperf_core::digest::artifact_digest::ArtifactDigest;
        use aiperf_eval::execution::contracts::adapter_protocol::{
            AdapterEnvelope, AdapterMessage, HostEnvelope, HostMessage, ProtocolCapability,
        };
        use aiperf_eval::model::wire::dataset::{DatasetReleaseMember, DatasetTaskSource};
        use aiperf_eval::model::wire::task::runtime::TaskMechanismBackend;
        use aiperf_eval::runs::external_agent::product::description::{
            DescriptionInputs, resolve_description,
        };
        use aiperf_eval::runs::run_plan::{ownership::DirectRunOwner, terminal::TerminalPlanV1};
        use aiperf_eval::runs::trial::fake::{FakeContainerState, FakeScript};

        const TEST: &str = concat!(
            module_path!(),
            "::",
            stringify!(
                terminal_shortcut_framed_preparation_reference_and_reporting_keep_one_provider
            )
        );
        const REPEATED_START: &str = "BEGIN repeated terminal named-job dispatch\n";
        const REPEATED_END: &str = "END repeated terminal named-job dispatch\n";
        // Complete release metadata only: this old root is never selected or acquired.
        let unacquired_root = DatasetReleaseMember {
            ordinal: 2,
            name: "unacquired-root".into(),
            root_filter_name: None,
            source: DatasetTaskSource::Git {
                url: "https://example.invalid/unacquired-root.git".into(),
                commit: "a".repeat(40),
                path: ".".into(),
            },
        };
        let expected_fallback_warning = format!(
            "warning: repository-root filter names use resolved-source identity because this snapshot lacks \
             authored naming context; these may differ from Harbor's original download-directory \
             names. Exact fallback filter names (ordinal=name): 2={}\n",
            unacquired_root.filter_name()
        );
        for (mode, expected_answer) in [
            ("scored", "42"),
            ("scored", "wrong"),
            ("v2", "42"),
            ("v2-lock", "42"),
            ("v1-lock", "42"),
            ("v2-lock-reselect", "42"),
            ("v2-lock-prepare", "42"),
            ("v2-lock-excluded", "wrong"),
            ("prepare", "42"),
            ("prepare-web", "42"),
            ("eligible", "42"),
            ("excluded", "wrong"),
            ("bad-reference", "42"),
        ] {
            if let Some(captured) = crate::isolation::captured_child_output(
                TEST,
                &[
                    ("AIPERF_TERMINAL_SHORTCUT_CASE", Some(mode)),
                    ("AIPERF_TERMINAL_SHORTCUT_EXPECTED", Some(expected_answer)),
                ],
            ) {
                let stdout = String::from_utf8(captured.stdout).unwrap();
                if matches!(mode, "v2-lock" | "v2-lock-reselect") {
                    let stderr = String::from_utf8(captured.stderr).unwrap();
                    let repeated = stderr
                        .split_once(REPEATED_START)
                        .expect("repeated named-job dispatch start marker")
                        .1
                        .split_once(REPEATED_END)
                        .expect("repeated named-job dispatch end marker")
                        .0;
                    assert!(
                        repeated.contains(&expected_fallback_warning),
                        "{mode}: repeated named-job reuse must disclose the unacquired root fallback: {repeated}"
                    );
                }
                if mode == "prepare-web" {
                    // The refusal's assertions are the child's; the parent
                    // sees only that no prepared/run document was emitted.
                    assert!(
                        !stdout.contains("aiperf.eval.prepared/1")
                            && !stdout.contains("aiperf.eval.run-summary/1"),
                        "a refused run emits no result document: {stdout}"
                    );
                    continue;
                }
                let summaries = stdout
                    .lines()
                    .filter_map(|line| {
                        let start = line.find('{')?;
                        let value: serde_json::Value = serde_json::from_str(&line[start..]).ok()?;
                        matches!(
                            value["schema_version"].as_str(),
                            Some("aiperf.eval.run-summary/1" | "aiperf.eval.prepared/1")
                        )
                        .then_some(value)
                    })
                    .collect::<Vec<_>>();
                let prepared_only = matches!(
                    mode,
                    "prepare"
                        | "excluded"
                        | "bad-reference"
                        | "v2-lock-prepare"
                        | "v2-lock-excluded"
                );
                assert_eq!(
                    summaries.len(),
                    if prepared_only {
                        1
                    } else if mode == "v2-lock" {
                        7
                    } else {
                        3
                    },
                    "{mode}/{expected_answer}: {stdout}"
                );
                let summary = &summaries[0];
                for reused in summaries.iter().take(3).skip(1) {
                    let mut reused = reused.clone();
                    let qualification = reused
                        .as_object_mut()
                        .unwrap()
                        .remove("original_result_reuse")
                        .unwrap();
                    assert_eq!(reused, *summary);
                    assert_eq!(qualification["private_inputs"], "not_read_or_evaluated");
                    assert_eq!(qualification["provider_observation"], "not_performed");
                }
                if prepared_only {
                    assert_eq!(summary["schema_version"], "aiperf.eval.prepared/1");
                    assert_eq!(summary["model_executed"], false);
                    assert_eq!(
                        summary["excluded"],
                        mode != "prepare" && mode != "v2-lock-prepare"
                    );
                } else {
                    assert_eq!(summary["schema_version"], "aiperf.eval.run-summary/1");
                    assert_eq!(summary["scope"], "single_trial");
                    assert_eq!(
                        summary["reward"],
                        if expected_answer == "42" { 1.0 } else { 0.0 }
                    );
                    assert_eq!(summary["capture"], "missing");
                    assert_eq!(summary["model_metrics"], "absent");
                    assert!(summary.get("counters").is_none());
                    assert!(summary.get("ledger").is_none());
                    assert!(summary["external_terminal"].is_object());
                    let runtime: aiperf_eval::execution::contracts::terminal_identity::TerminalRuntimeV1 =
                        serde_json::from_value(summary["terminal_runtime"].clone()).unwrap();
                    assert_eq!(runtime.mechanism().backend, TaskMechanismBackend::Scripted);
                }
                assert!(!stdout.contains("discard-me"));
                assert!(!stdout.contains("binding-reread-canary"));
                continue;
            }
            let mode = std::env::var("AIPERF_TERMINAL_SHORTCUT_CASE").unwrap();
            let expected_answer = std::env::var("AIPERF_TERMINAL_SHORTCUT_EXPECTED").unwrap();
            let fixture = Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/inspect_terminal_v1"
            ));
            let job = tempfile::tempdir().unwrap();
            let repository = tempfile::tempdir().unwrap();
            terminal_fixture_git(repository.path(), &["init", "--quiet"]);
            for directory in ["first", "last"] {
                let target = repository.path().join(directory);
                for name in [
                    "adapters.toml",
                    "instruction.md",
                    "task.toml",
                    "environment/Dockerfile",
                    "environment/driver.py",
                    "environment/inspect_task.py",
                    "tests/test.sh",
                    "tools/inspect-version.txt",
                ] {
                    let path = target.join(name);
                    fs::create_dir_all(path.parent().unwrap()).unwrap();
                    fs::copy(fixture.join(name), path).unwrap();
                }
                fs::create_dir(target.join("solution")).unwrap();
                fs::write(
                    target.join("solution/solve.sh"),
                    if mode == "bad-reference" {
                        "write /work/inspect-answer.txt 0\n"
                    } else {
                        "write /work/inspect-answer.txt 42\n"
                    },
                )
                .unwrap();
            }
            terminal_fixture_git(repository.path(), &["add", "."]);
            terminal_fixture_git(
                repository.path(),
                &[
                    "commit",
                    "--quiet",
                    "-m",
                    "Original Inspect fixture with scripted reference",
                ],
            );
            let revision = terminal_fixture_git(repository.path(), &["rev-parse", "HEAD"]);
            let url = "https://example.invalid/terminal-shortcut.git";
            let registry = serde_json::to_vec(&serde_json::json!([{
                "name":"terminal-shortcut", "version":"1.0", "description":"original pinned Inspect package",
                "tasks":[
                    {"name":"unselected", "git_url":url, "git_commit_id":revision, "path":"first"},
                    {"name":"chosen", "git_url":url, "git_commit_id":revision, "path":"last"}
                ]
            }])).unwrap();
            let metadata = aiperf_eval::source::import::resolve_metadata_lock(
                &registry,
                "https://example.invalid/registry.git",
                &"a".repeat(40),
                "terminal-shortcut",
                "1.0",
            )
            .unwrap();
            let (lock, _) = aiperf_eval::source::import::acquire_dataset_lock(
                metadata,
                &std::collections::HashMap::from([(
                    url.to_owned(),
                    repository.path().to_str().unwrap().to_owned(),
                )]),
                &NativeSourceAcquirer,
                aiperf_eval::model::wire::import::HarborDatasetSourceLimits {
                    bytes: 1024 * 1024,
                    entries: 100,
                },
            )
            .unwrap();
            let selection = lock
                .select_ordinals(&["chosen".to_owned()], &[1], None)
                .unwrap();
            let expected_source =
                aiperf_eval::execution::task::source_identity::TaskSourceIdentity::from_v1(
                    &lock, &selection, 1,
                )
                .unwrap();
            struct RetainedResolver {
                use_local: bool,
                lock: Vec<u8>,
                calls: std::cell::Cell<usize>,
            }
            impl harbor_style::Resolver for RetainedResolver {
                fn resolve(
                    &self,
                    flags: &harbor_style::ShortcutFlags,
                    presentation: Option<&dyn super::super::presenter::EvalPresenter>,
                ) -> anyhow::Result<harbor_style::ResolvedDataset> {
                    self.calls.set(self.calls.get() + 1);
                    if self.use_local {
                        return harbor_style::Resolver::resolve(
                            &harbor_style::LocalResolver,
                            flags,
                            presentation,
                        );
                    }
                    Ok(harbor_style::ResolvedDataset {
                        lock_json: self.lock.clone(),
                        original_lock_json: None,
                        lock: aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock::from_json_bytes(&self.lock)?,
                        limits: aiperf_eval::model::wire::import::HarborDatasetSourceLimits { bytes: u64::MAX, entries:usize::MAX },
                        credentials: Default::default(),
                        visibility: aiperf_eval::capture::run_config::DatasetVisibility::Private,
                        known_issues: None,
                        sources: aiperf_eval::source::ResolvedSources::LockOnly,
                    })
                }
            }
            let cache = job.path().join("cache");
            let expected_files = if mode.starts_with("v2") {
                BTreeMap::from([(
                    "metrics/λ + original.py".to_owned(),
                    b"# original retained shared metric\n".to_vec(),
                )])
            } else {
                BTreeMap::new()
            };
            let (mut lock_bytes, expected_source) = if mode.starts_with("v2") {
                use aiperf_eval::model::wire::dataset::{
                    DatasetFile, DatasetProvenance, DatasetRelease,
                };
                use aiperf_eval::source::hub::config::HubConfig;
                use aiperf_eval::source::hub::{
                    HubClient, HubError,
                    transport::{HubRequest, HubResponse, HubTransport},
                };
                use sha2::{Digest, Sha256};
                use std::{collections::VecDeque, sync::Mutex};
                struct SharedFiles(Mutex<VecDeque<HubResponse>>);
                impl HubTransport for &SharedFiles {
                    fn send(&self, _: HubRequest) -> Result<HubResponse, HubError> {
                        Ok(self
                            .0
                            .lock()
                            .unwrap()
                            .pop_front()
                            .expect("unexpected warmup request"))
                    }
                }
                let fake = SharedFiles(Mutex::new(VecDeque::from([HubResponse {
                    status: 200,
                    body: expected_files.values().next().unwrap().clone(),
                    retry_after: None,
                    location: None,
                    upload_offset: None,
                }])));
                let hub = HubClient::with_transport(HubConfig::anonymous().unwrap(), &fake);
                let release = DatasetRelease::new(
                    "terminal-shortcut".into(),
                    "1.0".into(),
                    DatasetProvenance::Package {
                        service: hub.package_service().to_string(),
                        content_hash: "e".repeat(64),
                        revision: None,
                    },
                    ["unselected", "chosen"]
                        .into_iter()
                        .enumerate()
                        .map(|(ordinal, name)| DatasetReleaseMember {
                            ordinal: ordinal as u32,
                            name: name.into(),
                            root_filter_name: None,
                            source: DatasetTaskSource::Git {
                                url: url.into(),
                                commit: revision.clone(),
                                path: if ordinal == 0 {
                                    "first".into()
                                } else {
                                    "last".into()
                                },
                            },
                        })
                        .chain(
                            matches!(mode.as_str(), "v2-lock" | "v2-lock-reselect")
                                .then_some(unacquired_root.clone()),
                        )
                        .collect(),
                    expected_files
                        .iter()
                        .map(|(path, bytes)| DatasetFile {
                            path: path.clone(),
                            storage_path: "original/shared-metric.py".into(),
                            content_hash: format!("{:x}", Sha256::digest(bytes)),
                        })
                        .collect(),
                    vec![],
                )
                .unwrap();
                let ordinals: &[u32] = if matches!(mode.as_str(), "v2" | "v2-lock") {
                    &[1]
                } else {
                    &[0, 1]
                };
                let selection = release.select_ordinals(ordinals, None).unwrap();
                let acquired = aiperf_eval::source::selected::acquire(
                    &hub,
                    release,
                    selection,
                    &aiperf_eval::source::cache::CacheOptions {
                        root: cache.clone(),
                        offline: false,
                        allow_full_tree: true,
                    },
                    aiperf_eval::model::wire::import::HarborDatasetSourceLimits {
                        bytes: 1024 * 1024,
                        entries: 100,
                    },
                    &std::collections::HashMap::from([(
                        url.to_owned(),
                        repository.path().to_str().unwrap().to_owned(),
                    )]),
                    None,
                )
                .unwrap();
                assert!(fake.0.lock().unwrap().is_empty());
                assert_eq!(acquired.files, expected_files);
                assert!(acquired.lock.member(2).is_none());
                let effective = aiperf_eval::model::wire::dataset::DatasetLockV2::new(
                    acquired.lock.release().clone(),
                    acquired.lock.release().select_ordinals(&[1], None).unwrap(),
                    vec![acquired.lock.member(1).unwrap().clone()],
                )
                .unwrap();
                let source =
                    aiperf_eval::execution::task::source_identity::TaskSourceIdentity::from_v2(
                        &effective, 1,
                    )
                    .unwrap();
                (acquired.lock.to_json_bytes().unwrap(), source)
            } else {
                (serde_json::to_vec(&lock).unwrap(), expected_source)
            };
            let use_local = mode == "v1-lock" || mode.starts_with("v2-lock");
            if use_local {
                lock_bytes.extend_from_slice(b"\n  \t\n");
            }
            let original_lock_bytes = lock_bytes.clone();
            let input_lock = job.path().join("original-input.lock.json");
            fs::write(&input_lock, &lock_bytes).unwrap();
            let resolver = RetainedResolver {
                use_local,
                lock: lock_bytes,
                calls: std::cell::Cell::new(0),
            };
            let binding_path = job.path().join("binding.toml");
            fs::write(&binding_path, "version = 1\n[external_driver_binding]\nbase_url = \"http://keyless.example/v1\"\n").unwrap();

            let mapping = format!("{url}={}", repository.path().display());
            let mut argv = vec![
                "run",
                "-d",
                if mode == "v2" {
                    "terminal-shortcut@1.0"
                } else {
                    "terminal-shortcut"
                },
                "-a",
                "external",
                "--model-binding",
                binding_path.to_str().unwrap(),
                "-m",
                "fixture-model",
                "--url",
                "http://keyless.example/v1",
                "-i",
                if mode.starts_with("v2") {
                    "last"
                } else {
                    "chosen"
                },
                "--repository",
                mapping.as_str(),
                "--cache-dir",
                cache.to_str().unwrap(),
                "--min-free-bytes",
                "0",
                "--image-concurrency",
                "1",
                "--agent-timeout-multiplier",
                "2",
                "--verifier-timeout-multiplier",
                "2",
            ];
            if use_local {
                let dataset = argv.iter().position(|value| *value == "-d").unwrap();
                argv.drain(dataset..dataset + 2);
                if mode == "v2-lock" {
                    let include = argv.iter().position(|value| *value == "-i").unwrap();
                    argv.drain(include..include + 2);
                }
                argv.extend(["--dataset-lock", input_lock.to_str().unwrap()]);
                if mode != "v1-lock" {
                    argv.extend(["-l", "1"]);
                }
            }
            if !matches!(
                mode.as_str(),
                "scored" | "v2" | "v2-lock" | "v1-lock" | "v2-lock-reselect"
            ) {
                argv.push("--eligibility");
            }
            if mode == "prepare" || mode == "v2-lock-prepare" || mode == "prepare-web" {
                argv.push("--prepare-only");
            }
            if mode.starts_with("v2") {
                argv.push("--offline");
            }
            let flags = EvalRunFlags::try_parse_from(argv.clone()).unwrap().shortcut;
            let reference = format!("sha256:{}", "b".repeat(64));
            let verifier_reference = format!("sha256:{}", "c".repeat(64));
            let store_path = job.path().join("images.json");
            let images = BTreeMap::from([
                (
                    reference.clone(),
                    serde_json::json!(["agent", {"/work/inspect-answer.txt":"42"}]),
                ),
                (
                    verifier_reference.clone(),
                    serde_json::json!(["grader", {
                        "/tests/test.sh":"bundled verifier",
                        "/tests/fake-expect.json":serde_json::to_string(&serde_json::json!({"/work/inspect-answer.txt":expected_answer})).unwrap()
                    }]),
                ),
            ]);
            fs::write(&store_path, serde_json::to_vec(&serde_json::json!({"images":images,"tags":{},"workdirs":{reference.clone():"/",verifier_reference.clone():"/"}})).unwrap()).unwrap();
            let state = FakeContainerState::new(FakeScript {
                image_store: Some(store_path),
                ..Default::default()
            });
            let output = job.path().join("fresh-shortcut-output");
            let retained_entry = std::cell::RefCell::new(None);
            let retained_request_source = std::cell::RefCell::new(None);
            let retained_effective_lock = std::cell::RefCell::new(Vec::new());
            let terminal_calls = std::cell::Cell::new(0);
            let preparation_calls = std::cell::Cell::new(0);
            let result = harbor_style::dispatch(
                &flags,
                Presentation {
                    ui: UiType::None,
                    is_explicit: true,
                },
                (mode == "prepare-web").then(WebBind::default),
                Some(&output),
                &resolver,
                |prepared, presenter| {
                    *retained_request_source.borrow_mut() = prepared.request_source_json.clone();
                    *retained_effective_lock.borrow_mut() = prepared.dataset.lock_json.clone();
                    if use_local {
                        assert_eq!(
                            prepared.dataset.original_lock_json.as_deref(),
                            Some(original_lock_bytes.as_slice())
                        );
                        fs::write(&input_lock, b"authored-lock-reread-canary").unwrap();
                    }
                    let harbor_style::ResolvedShortcut::Native { config, .. } = &prepared.document
                    else {
                        panic!("external document")
                    };
                    let ledger_path = config
                        .sandbox
                        .as_ref()
                        .unwrap()
                        .image_ledger
                        .as_ref()
                        .unwrap()
                        .clone();
                    super::super::shortcut_pipeline::run_package_external_with_providers(
                        prepared,
                        presenter.as_ref(),
                        |tasks| {
                            preparation_calls.set(preparation_calls.get() + 1);
                            assert_eq!(tasks.len(), 1);
                            assert_eq!(tasks[0].manifest.ordinal, 1);
                            assert_eq!(
                                tasks[0].manifest.agent_timeout,
                                Some(std::time::Duration::from_secs(90))
                            );
                            let tag =
                                aiperf_eval::execution::task::image::task_image_tag(&tasks[0]);
                            state.set_image_build_outputs(vec![
                                (tag.clone(), reference.clone()),
                                (format!("{tag}-verifier"), verifier_reference.clone()),
                            ])?;
                            let provider = LocalProvider::Fake(state.clone());
                            assert!(!provider.ordinary_runtime_facts()?.supports_agent_protocol);
                            if mode.starts_with("v2") {
                                // Offline admission requires actual verified image-cache rows as well as sources.
                                fs::create_dir_all(ledger_path.parent().unwrap())?;
                                let outcomes = super::block_on_local(
                                    aiperf_eval::runs::trial::images::images_command(
                                        tasks,
                                        aiperf_eval::runs::trial::images::ImagesOptions {
                                            offline: false,
                                            concurrency: 1,
                                            min_free_bytes: 0,
                                            ..Default::default()
                                        },
                                        &ledger_path,
                                        &provider,
                                    ),
                                )??;
                                assert!(outcomes.iter().all(|outcome| matches!(
                                    outcome,
                                    aiperf_eval::runs::trial::images::TaskImageOutcome::Prepared { .. }
                                        | aiperf_eval::runs::trial::images::TaskImageOutcome::Reused { .. }
                                )));
                            }
                            Ok(provider)
                        },
                        |config, inputs, namespace| {
                            terminal_calls.set(terminal_calls.get() + 1);
                            assert_eq!(inputs.source, expected_source);
                            assert!(inputs.source.matches_imported(&inputs.imported));
                            let original_entry =
                                Some(inputs.prepared_images.as_ref().unwrap().entry().clone());
                            assert_eq!(original_entry.as_ref().unwrap().image_id, reference);
                            assert_eq!(
                                original_entry
                                    .as_ref()
                                    .unwrap()
                                    .verifier
                                    .as_ref()
                                    .unwrap()
                                    .image_id,
                                verifier_reference
                            );
                            *retained_entry.borrow_mut() = original_entry.clone();
                            let provider = LocalProvider::Fake(state.clone());
                            let mut anticipated = provider.ordinary_runtime_facts()?;
                            assert!(!anticipated.supports_agent_protocol);
                            anticipated.supports_agent_protocol = true;
                            let preview = resolve_description(DescriptionInputs {
                                config,
                                task: inputs,
                                mechanism: anticipated.clone(),
                                namespace,
                                has_opaque_environment: false,
                                implementation_package_version: env!("CARGO_PKG_VERSION"),
                            })?;
                            let mut stdout = serde_json::to_vec(&AdapterEnvelope::new(
                                preview.trial.trial_id().as_str(),
                                "startup",
                                0,
                                "hello",
                                AdapterMessage::Ready {
                                    protocol_version: 1,
                                    capabilities: vec![ProtocolCapability::Driver],
                                    implementation_digest: ArtifactDigest::from_bytes(
                                        b"external-driver-transaction",
                                    ),
                                },
                            ))
                            .unwrap();
                            stdout.push(b'\n');
                            stdout.extend(
                        serde_json::to_vec(&AdapterEnvelope::new(
                            preview.trial.trial_id().as_str(),
                            "external-driver-terminal",
                            1,
                            "external-driver-terminal",
                            AdapterMessage::TrialTerminalCandidate {
                                output: serde_json::json!({"private":"discard-me", "score":99}),
                            },
                        ))
                        .unwrap(),
                    );
                            stdout.push(b'\n');

                            let argv = inputs
                                .imported
                                .package
                                .native_graph()
                                .unwrap()
                                .driver_adapter()
                                .unwrap()
                                .container_argv();
                            assert_eq!(argv, ["/environment/driver.py"]);
                            state.set_agent_protocol_transcript(argv, stdout);
                            assert_eq!(provider.ordinary_runtime_facts()?, anticipated);
                            // Source, binding and any ledger were consumed before this callback: replacement must
                            // neither reacquire source nor reopen private binding authority.
                            fs::write(&binding_path, "binding-reread-canary").unwrap();
                            if original_entry.is_some() {
                                fs::write(&ledger_path, "ledger-reread-canary").unwrap();
                            }
                            if mode.starts_with("v2") {
                                fs::rename(&cache, job.path().join("retained-cache")).unwrap();
                            }
                            fs::rename(repository.path(), job.path().join("retained-source"))
                                .unwrap();
                            fs::create_dir(repository.path()).unwrap();
                            Ok(provider)
                        },
                        |_| panic!("terminal shortcut selected ordinary fallback"),
                        (mode == "prepare-web").then(WebBind::default),
                    )
                },
            );
            // The --web refusal on a no-execution (prepare-only) terminal
            // shortcut: a usage error BEFORE image preparation or any
            // execution effect — no preparation provider call, no build, no
            // job directory.
            if mode == "prepare-web" {
                let error = result.unwrap_err();
                assert!(
                    aiperf_core::terminal::output::is_usage_error(&error),
                    "{error:#}"
                );
                assert!(format!("{error:#}").contains("--web"), "{error:#}");
                assert_eq!(preparation_calls.get(), 0);
                assert_eq!(terminal_calls.get(), 0);
                assert!(state.image_build_requests().is_empty());
                assert!(!output.exists());
                continue;
            }
            let result = result.unwrap();
            assert_eq!(result, 0);
            assert_eq!(resolver.calls.get(), 1);
            assert_eq!(preparation_calls.get(), 1);
            assert_eq!(state.image_build_requests().len(), 2);
            assert_eq!(state.live_containers(), 0);
            let request_bytes = fs::read(output.join("request-source.json")).unwrap();
            assert_eq!(
                Some(request_bytes.as_slice()),
                retained_request_source.borrow().as_deref()
            );
            let source: serde_json::Value = serde_json::from_slice(&request_bytes).unwrap();
            let original = &source["origin"]["original_dataset_lock_json"];
            let effective = fs::read(output.join("dataset.lock.json")).unwrap();
            assert_eq!(effective, *retained_effective_lock.borrow());
            if use_local {
                assert_eq!(original.as_str().unwrap().as_bytes(), original_lock_bytes);
                if matches!(mode.as_str(), "v1-lock" | "v2-lock") {
                    assert_eq!(effective, original_lock_bytes);
                } else {
                    assert_ne!(effective, original_lock_bytes);
                    let original =
                        aiperf_eval::model::wire::dataset::DatasetLockV2::from_json_bytes(
                            &original_lock_bytes,
                        )
                        .unwrap();
                    let effective =
                        aiperf_eval::model::wire::dataset::DatasetLockV2::from_json_bytes(
                            &effective,
                        )
                        .unwrap();
                    assert_eq!(original.selection().ordinals(), &[0, 1]);
                    assert_eq!(effective.selection().ordinals(), &[1]);
                    assert_ne!(original.digest_sha256(), effective.digest_sha256());
                    assert_ne!(
                        original.selection().digest_sha256(),
                        effective.selection().digest_sha256()
                    );
                    assert_eq!(original.member(1), effective.member(1));
                }
            } else {
                assert!(original.is_null());
            }
            if matches!(
                mode.as_str(),
                "prepare" | "excluded" | "bad-reference" | "v2-lock-prepare" | "v2-lock-excluded"
            ) {
                assert_eq!(terminal_calls.get(), 0);
                assert!(
                    !LocalProvider::Fake(state.clone())
                        .ordinary_runtime_facts()
                        .unwrap()
                        .supports_agent_protocol
                );
                assert!(!output.join("plan.json").exists());
                assert!(output.join("dataset.lock.json").is_file());
                assert!(output.join("eval.yaml").is_file());
                let eligibility: aiperf_eval::runs::trial::eligibility::EligibilityDocument =
                    serde_json::from_slice(&fs::read(output.join("eligibility.json")).unwrap())
                        .unwrap();
                assert!(eligibility.complete);
                let timing = &eligibility.key.task_timing.as_ref().unwrap()[0];
                assert_eq!(timing.ordinal, 1);
                assert_eq!(
                    timing.agent_allowance.unwrap().duration(),
                    std::time::Duration::from_secs(180)
                );
                assert_eq!(
                    timing.verifier_allowance.duration(),
                    std::time::Duration::from_secs(60)
                );
                assert_eq!(
                    eligibility.counts.eligible,
                    usize::from(mode == "prepare" || mode == "v2-lock-prepare")
                );
                assert_eq!(
                    eligibility.tasks[0].verdict,
                    if mode == "prepare" || mode == "v2-lock-prepare" {
                        aiperf_eval::runs::trial::eligibility::EligibilityVerdict::Eligible {
                            reward: 1.0,
                        }
                    } else {
                        aiperf_eval::runs::trial::eligibility::EligibilityVerdict::Excluded {
                            reason:
                                aiperf_eval::runs::trial::eligibility::ExclusionReason::OracleFailed,
                            reward: Some(0.0),
                        }
                    }
                );
            } else {
                assert_eq!(terminal_calls.get(), 1);
                let owner = DirectRunOwner::acquire(&output).unwrap();
                let bytes = owner.plan_bytes().unwrap();
                let plan = TerminalPlanV1::from_slice(&bytes).unwrap();
                let archived =
                    aiperf_eval::runs::run_plan::terminal_inputs::read_terminal_input_archive(
                        owner.directory().unwrap(),
                        &bytes,
                    )
                    .unwrap()
                    .unwrap();
                let retained =
                    aiperf_eval::runs::run_plan::terminal_inputs::read_terminal_retained_context(
                        owner.directory().unwrap(),
                        &bytes,
                        aiperf_eval::model::wire::import::HarborDatasetSourceLimits {
                            bytes: 1024 * 1024,
                            entries: 100,
                        },
                    )
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    retained.request_source_json.as_deref(),
                    retained_request_source.borrow().as_deref()
                );
                assert!(archived.inputs.request_source_json.is_some());
                assert_eq!(retained.dataset_files.unwrap(), expected_files);
                let source = retained.source.unwrap();
                assert_eq!(source.report.source_digest, expected_source.source_digest);
                assert_eq!(
                    source.report.normalized_digest,
                    expected_source.normalized_package_digest
                );
                assert!(archived.inputs.retained_source.is_some());
                assert!(archived.inputs.dataset_context.is_some());
                if !mode.starts_with("v2") {
                    assert!(
                        aiperf_eval::runs::run_plan::terminal_inputs::read_terminal_dataset_context(
                            owner.directory().unwrap(),
                            &bytes,
                            aiperf_eval::model::wire::import::HarborDatasetSourceLimits {
                                bytes: 0,
                                entries: 0
                            },
                        )
                        .unwrap()
                        .unwrap()
                        .is_empty()
                    );
                }
                assert_eq!(plan.fields().input_archive.as_ref(), Some(&archived.inputs));
                assert!(output.join("eval.yaml").is_file());
                let retained_lock =
                    aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock::from_json_bytes(
                        &fs::read(output.join("dataset.lock.json")).unwrap(),
                    )
                    .unwrap();
                assert_eq!(retained_lock.digest_sha256(), expected_source.lock_sha256);
                assert!(!output.join("eligibility.json").exists());
                assert_eq!(
                    archived.inputs.reference_eligibility_json.is_some(),
                    mode == "eligible"
                );
                if mode == "eligible" {
                    let reference: aiperf_eval::runs::trial::eligibility::EligibilityDocument =
                        serde_json::from_slice(
                            &fs::read(output.join(
                                aiperf_eval::runs::run_plan::terminal_inputs::REFERENCE_ELIGIBILITY_FILE,
                            ))
                            .unwrap(),
                        )
                        .unwrap();
                    assert_eq!(reference.counts.eligible, 1);
                    assert_eq!(reference.tasks[0].ordinal, 1);
                    assert_eq!(
                        reference.key.oracle_budget,
                        aiperf_eval::runs::trial::eligibility::OracleBudgetPolicy::TaskAuthored
                    );
                }
                assert!(plan.fields().source == terminal_expected_source(&expected_source));
                let association: serde_json::Value =
                    serde_json::from_slice(&owner.read_terminal_association_bytes().unwrap())
                        .unwrap();
                assert_eq!(
                    association["image_ledger_entry"],
                    serde_json::to_value(retained_entry.into_inner()).unwrap()
                );
                assert_eq!(
                    association["plan_digest"],
                    serde_json::to_value(ArtifactDigest::from_bytes(&bytes)).unwrap()
                );
                let raw: serde_json::Value = serde_json::from_slice(
                    &fs::read(
                        output
                            .join(plan.fields().trial_key.directory().as_str())
                            .join("trial.json"),
                    )
                    .unwrap(),
                )
                .unwrap();
                assert_eq!(raw["image_id"], reference);
                assert_eq!(raw["verifier_image_id"], verifier_reference);
                for field in ["stop", "counters", "ledger", "trajectory"] {
                    assert_eq!(raw.get(field), Some(&serde_json::Value::Null));
                }
                let report = aiperf_eval::runs::reporting::reader::read_run_dir(&output).unwrap();
                let observed = &report.profiles
                    [&plan.fields().trial_key.repetition.endpoint_profile_id]
                    .tasks[0]
                    .repetitions[0];
                assert_eq!(
                    observed.reward,
                    Some(if expected_answer == "42" { 1.0 } else { 0.0 })
                );
                assert!(observed.stop.is_none());
                assert!(observed.counters.is_none());
                let (starts, stops, input) = state.agent_protocol_observations();
                assert_eq!((starts, stops), (1, 0));
                let frames = input
                    .split(|byte| *byte == b'\n')
                    .filter(|bytes| !bytes.is_empty())
                    .map(|bytes| serde_json::from_slice::<HostEnvelope>(bytes).unwrap())
                    .collect::<Vec<_>>();
                assert!(matches!(
                    frames.as_slice(),
                    [
                        HostEnvelope {
                            message: HostMessage::Hello { .. },
                            ..
                        },
                        HostEnvelope {
                            message: HostMessage::RequestTrialTerminal { .. },
                            ..
                        }
                    ]
                ));
                let result_path = output
                    .join(plan.fields().trial_key.directory().as_str())
                    .join("trial.json");
                let original_bytes = fs::read(&result_path).unwrap();
                let operations = state.log();
                let private_loads = super::super::task_environment::load_calls();
                drop(owner);
                let mut repeated_argv = argv.clone();
                repeated_argv.extend([
                    "--jobs-dir",
                    job.path().to_str().unwrap(),
                    "--job-name",
                    "fresh-shortcut-output",
                ]);
                let repeated = EvalRunFlags::try_parse_from(repeated_argv.clone())
                    .unwrap()
                    .shortcut;
                aiperf_core::terminal::output::emit_err(REPEATED_START).unwrap();
                assert_eq!(
                    harbor_style::dispatch(
                        &repeated,
                        Presentation {
                            ui: UiType::None,
                            is_explicit: true
                        },
                        None,
                        None,
                        &resolver,
                        |_, _| panic!(
                            "a repeated completed terminal cannot reach preparation or execution"
                        )
                    )
                    .unwrap(),
                    result
                );
                aiperf_core::terminal::output::emit_err(REPEATED_END).unwrap();
                assert_eq!(
                    fs::read(output.join("dataset.lock.json")).unwrap(),
                    effective
                );
                assert_eq!(
                    resume_run(&[output.to_str().unwrap().to_owned()]).unwrap(),
                    result
                );
                let mut prepare_argv = repeated_argv.clone();
                prepare_argv.push("--prepare-only");
                let binding = prepare_argv
                    .iter()
                    .position(|value| *value == "--model-binding")
                    .unwrap();
                prepare_argv[binding + 1] = "/never-read/terminal-binding.toml";
                let prepare = EvalRunFlags::try_parse_from(prepare_argv).unwrap().shortcut;
                let error = harbor_style::dispatch(
                    &prepare,
                    Presentation {
                        ui: UiType::None,
                        is_explicit: true,
                    },
                    None,
                    None,
                    &resolver,
                    |_, _| panic!("existing terminal prepare-only cannot reach preparation"),
                )
                .unwrap_err();
                assert!(
                    error
                        .to_string()
                        .contains("existing terminal job is immutable")
                );
                if mode == "v2-lock" {
                    use aiperf_eval::execution::contracts::terminal_result::TerminalCommandDisposition;
                    use aiperf_eval::execution::contracts::terminal_result::TerminalCompletionRecord;
                    use aiperf_eval::execution::contracts::terminal_result::TerminalTrialRecord;
                    use aiperf_eval::model::wire::trial::record::StageFailure;
                    use aiperf_eval::model::wire::trial::record::VerifyRecord;
                    use aiperf_eval::model::wire::trial::stage::TrialStage;
                    for (disposition, verification, expected) in [
                        (
                            TerminalCommandDisposition::Interrupted,
                            VerifyRecord::NotRun {},
                            130,
                        ),
                        (
                            TerminalCommandDisposition::InfrastructureFailed,
                            VerifyRecord::Failed(StageFailure {
                                stage: TrialStage::Verify,
                                reason: "original verifier failure control".into(),
                                admission: None,
                            }),
                            EXIT_INFRASTRUCTURE,
                        ),
                    ] {
                        let mut record: TerminalTrialRecord =
                            serde_json::from_slice(&original_bytes).unwrap();
                        record.completion = Some(TerminalCompletionRecord::new(disposition));
                        record.verification = verification;
                        record.reward = None;
                        record.validate().unwrap();
                        let recorded = serde_json::to_vec(&record).unwrap();
                        fs::write(&result_path, &recorded).unwrap();
                        assert_eq!(
                            harbor_style::dispatch(
                                &repeated,
                                Presentation {
                                    ui: UiType::None,
                                    is_explicit: true
                                },
                                None,
                                None,
                                &resolver,
                                |_, _| panic!(
                                    "original nonzero completion cannot restart execution"
                                )
                            )
                            .unwrap(),
                            expected
                        );
                        assert_eq!(
                            resume_run(&[output.to_str().unwrap().to_owned()]).unwrap(),
                            expected
                        );
                        assert_eq!(fs::read(&result_path).unwrap(), recorded);
                        assert_eq!(state.log(), operations);
                        assert_eq!(super::super::task_environment::load_calls(), private_loads);
                    }
                    fs::write(&result_path, &original_bytes).unwrap();
                    let mut selection_argv = repeated_argv.clone();
                    let limit = selection_argv
                        .iter()
                        .position(|value| *value == "-l")
                        .unwrap();
                    selection_argv[limit + 1] = "2";
                    let selection = EvalRunFlags::try_parse_from(selection_argv)
                        .unwrap()
                        .shortcut;
                    assert!(
                        harbor_style::dispatch(
                            &selection,
                            Presentation {
                                ui: UiType::None,
                                is_explicit: true
                            },
                            None,
                            None,
                            &resolver,
                            |_, _| panic!("changed input selection cannot restart execution")
                        )
                        .is_err()
                    );
                }
                if mode == "v2" {
                    let mut release_argv = repeated_argv.clone();
                    let dataset = release_argv
                        .iter()
                        .position(|value| *value == "-d")
                        .unwrap();
                    release_argv[dataset + 1] = "terminal-shortcut@2.0";
                    let release = EvalRunFlags::try_parse_from(release_argv).unwrap().shortcut;
                    let error = harbor_style::dispatch(
                        &release,
                        Presentation {
                            ui: UiType::None,
                            is_explicit: true,
                        },
                        None,
                        None,
                        &resolver,
                        |_, _| panic!("changed release cannot restart original execution"),
                    )
                    .unwrap_err();
                    assert!(
                        error
                            .to_string()
                            .contains("named terminal request sources differ")
                    );
                }
                let mut changed_argv = repeated_argv.clone();
                let model = changed_argv
                    .iter()
                    .position(|value| *value == "-m")
                    .unwrap();
                changed_argv[model + 1] = "different-model";
                let changed = EvalRunFlags::try_parse_from(changed_argv).unwrap().shortcut;
                assert!(
                    harbor_style::dispatch(
                        &changed,
                        Presentation {
                            ui: UiType::None,
                            is_explicit: true
                        },
                        None,
                        None,
                        &resolver,
                        |_, _| panic!(
                            "different requests cannot run under the original terminal name"
                        )
                    )
                    .is_err()
                );
                let mut changed_argv = repeated_argv;
                changed_argv.extend(["--agent-env", "DEMO=changed-private-literal"]);
                let changed = EvalRunFlags::try_parse_from(changed_argv).unwrap().shortcut;
                assert!(
                    harbor_style::dispatch(
                        &changed,
                        Presentation {
                            ui: UiType::None,
                            is_explicit: true
                        },
                        None,
                        None,
                        &resolver,
                        |_, _| panic!("private source mismatch cannot restart a terminal")
                    )
                    .is_err()
                );
                let missing = result_path.with_extension("retained");
                fs::rename(&result_path, &missing).unwrap();
                assert!(
                    harbor_style::dispatch(
                        &repeated,
                        Presentation {
                            ui: UiType::None,
                            is_explicit: true
                        },
                        None,
                        None,
                        &resolver,
                        |_, _| panic!(
                            "missing original results cannot rerun a possibly started Driver"
                        )
                    )
                    .is_err()
                );
                fs::rename(&missing, &result_path).unwrap();
                assert_eq!(fs::read(&result_path).unwrap(), original_bytes);
                assert_eq!(
                    fs::read(output.join("request-source.json")).unwrap(),
                    request_bytes
                );
                fs::write(
                    output.join("request-source.json"),
                    b"corrupt request-source canary",
                )
                .unwrap();
                assert!(
                    harbor_style::dispatch(
                        &repeated,
                        Presentation {
                            ui: UiType::None,
                            is_explicit: true
                        },
                        None,
                        None,
                        &resolver,
                        |_, _| panic!("corrupt original request cannot execute")
                    )
                    .is_err()
                );
                assert_eq!(state.log(), operations);
                assert_eq!(super::super::task_environment::load_calls(), private_loads);
                assert_eq!(resolver.calls.get(), 1);
            }
            return;
        }
    }
}

#[cfg(all(test, unix))]
mod interruption_tests {
    #[test]
    fn operator_shutdown_cancellation_maps_to_130_with_resume_guidance() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::operator_shutdown_cancellation_maps_to_130_with_resume_guidance"
            ),
            &[],
        ) {
            return;
        }
        let error = anyhow::Error::new(super::super::shutdown::OperatorShutdown::received());
        let message = super::cancellation_message(&error, std::path::Path::new("-jobs/a b'c"))
            .expect("the typed cancellation carries recovery guidance");
        assert_eq!(
            message,
            "aiperf: cancelled by operator shutdown signal; use aiperf eval resume -- '-jobs/a b'\\''c'\n"
        );
        let outcome = super::eval_run_interrupted(error, std::path::Path::new("-jobs/a b'c"));
        assert_eq!(outcome.unwrap(), 130);
        let other = anyhow::anyhow!("eval run plan digest mismatch");
        assert!(super::cancellation_message(&other, std::path::Path::new("jobs/x")).is_none());
        let propagated = super::eval_run_interrupted(other, std::path::Path::new("jobs/x"));
        assert_eq!(
            propagated.unwrap_err().to_string(),
            "eval run plan digest mismatch"
        );
    }
}

#[cfg(test)]
mod workdir_resolution_tests {
    #[test]
    fn lazy_resolution_goes_concurrent_only_with_pending_runtime_work() {
        use super::pre_plan_preparation_lanes as lanes;
        // Nothing pending, registry-metadata-only resolution, or no useful
        // parallelism keep the serial provider path.
        assert_eq!(lanes(0, false, 8), None);
        assert_eq!(lanes(0, true, 8), None);
        assert_eq!(lanes(3, false, 8), None);
        assert_eq!(lanes(1, true, 8), None);
        assert_eq!(lanes(5, true, 1), None);
        // Otherwise lanes are bounded by both docker_ops and the pending work.
        assert_eq!(lanes(3, true, 8), Some(3));
        assert_eq!(lanes(10, true, 4), Some(4));
        // A zero docker_ops still degrades to the serial path, never lane 0.
        assert_eq!(lanes(10, true, 0), None);
    }
}
