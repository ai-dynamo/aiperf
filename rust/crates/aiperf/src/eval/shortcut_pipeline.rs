// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Ordered preparation and execution of the admitted Harbor shortcut.

use std::path::Path;

use aiperf_core::clock::RealClock;
use aiperf_eval::capture::run_config::SandboxConfig;
use aiperf_eval::execution::task::harbor::BoundHarborTask;
use aiperf_eval::runs::scheduler::{
    EvalRunArtifacts, plan_document, resume_eval_run, run_eval_run_with_artifacts,
};
use aiperf_eval::runs::trial::images::{
    ImagesOptions, TaskImageOutcome, attach_ledger_images, images_command,
};
use anyhow::Context;

use super::harbor_style::{PreparedShortcut, ResolvedShortcut};
use super::presenter::EvalPresenter;
use super::progress::ProgressPhase;

/// Execute the admitted shortcut. `dispatch` created the presenter before
/// dataset resolution (the Resolve/Sources phases already ran there), so
/// acquisition is presented live; this stage owns everything from binding on.
///
/// `web` is the `--web` presentation request: suite executions attach the
/// web observation surface at their services-composition edge; the external
/// package route's TERMINAL arm attaches the single-trial live observation
/// in `run_terminal_inputs`, and its ordinary arm (a single-trial route
/// with no live adapter) refuses the flag there rather than silently
/// dropping it.
pub(super) fn run(
    mut prepared: PreparedShortcut,
    presenter: Box<dyn EvalPresenter>,
    web: Option<crate::common::web_bind::WebBind>,
) -> anyhow::Result<i32> {
    let presenter = presenter.as_ref();
    presenter.run_dir(&prepared.job.path);
    // The `eval run --upload` pre-run auth/ownership preflight (the oracle's
    // Harbor integration): a definitive login or ownership failure stops
    // the run before any trial; anything else degrades to the end-of-run
    // batch upload with the oracle's warning.
    if let Some(request) = &prepared.options.upload {
        super::summary::upload_preflight(request)?;
    }
    if prepared.resume {
        crate::logging::set_private_log_file(&prepared.job.path);
    } else {
        crate::logging::set_log_file_when_run_dir_created();
    }
    tracing::info!(run_dir = %prepared.job.path.display(), "eval run starting");
    tracing::debug!(
        catalog_known_issues = prepared.dataset.known_issues,
        "catalog advisory metadata; not an eligibility verdict"
    );
    if matches!(&prepared.document, ResolvedShortcut::Native { config, .. }
        if config.agent.model_binding.is_some())
    {
        // The external package route is single-trial; its terminal arm
        // attaches the live observation in `run_terminal_inputs`, and its
        // ordinary arm refuses the flag at its execution dispatch below.
        return run_package_external(prepared, presenter, web);
    }
    match prepared.document {
        ResolvedShortcut::Native { mut config, yaml } => {
            let mut tasks = if prepared.options.prepare_only {
                super::shortcut_sources::bind_preparation_acquired(
                    &config,
                    Path::new("/"),
                    super::shortcut_sources::acquire(
                        &mut prepared.dataset,
                        &config,
                        &prepared.options,
                    )?,
                )?
            } else {
                super::shortcut_sources::bind(&mut prepared.dataset, &config, &prepared.options)?
            };
            // `--offline` reaches the lazy per-trial path through the bound
            // task: its image acquisition is daemon-local only, and a miss is
            // an offline-labeled infrastructure failure, never a network
            // trial — the same guarantee the eager pool enforces up front.
            for task in &mut tasks {
                task.set_offline_images(prepared.options.offline);
            }
            let preflight = if prepared.options.prepare_only
                || prepared.resume
                || config.agent.kind == aiperf_eval::capture::run_config::AgentKind::External
            {
                None
            } else {
                presenter.phase(ProgressPhase::Preflight);
                let profile = config
                    .endpoint_profiles
                    .values()
                    .next()
                    .context("shortcut endpoint missing")?;
                let preset = config.agent.preset.context("shortcut preset missing")?;
                let report =
                    super::run::block_on_local(aiperf_eval::runs::preflight::probe_endpoint(
                        profile,
                        preset.id(),
                        RealClock::new(),
                    ))?;
                match report {
                    Ok(report) => {
                        let reasons = report.inconclusive_reasons();
                        if !reasons.is_empty() {
                            tracing::warn!(
                                reasons = %reasons.join("; "),
                                "non-scored endpoint probe is inconclusive or has unknown usage; scored execution is unchanged"
                            );
                        }
                        Some(report)
                    }
                    Err(error) => {
                        presenter.release();
                        let diagnostics = create_preflight_diagnostics_dir(
                            &prepared.options.cache_dir.join("preflight-failures"),
                        )?;
                        error.report().write(&diagnostics)?;
                        let _ = aiperf_core::terminal::output::emit_err(&format!(
                            "Protected preflight diagnostics: {}; requested job was not created\n",
                            diagnostics.display()
                        ));
                        return Err(error.into());
                    }
                }
            };
            let sandbox = config
                .sandbox
                .as_ref()
                .context("shortcut sandbox missing")?;
            // The default is Harbor-style per-trial image builds: without an
            // up-front images phase there is no ledger, so no pinned
            // prepared-image identity is claimed by the plan or report.
            // `--eager-images`/`--prepare-only` restore the bulk phase.
            let mut images_ready = true;
            let purpose = if prepared.options.prepare_only {
                super::run::TaskPreparationPurpose::WithoutAgent
            } else {
                super::run::TaskPreparationPurpose::Execution
            };
            tasks = super::run::prepare_bound_programs(&config, tasks, purpose, |bindings| {
                if prepared.options.eager_images {
                    if !prepare_images(bindings, sandbox, &prepared.options, presenter)? {
                        images_ready = false;
                        return Ok(());
                    }
                    attach_ledger_images(bindings.iter_mut(), sandbox)?;
                    super::run::resolve_task_workdirs(bindings, &super::run::local_provider()?)?;
                } else {
                    // Deferrable workdirs retain their trial-time observation;
                    // every selected independent verifier prepares before planning.
                    let docker_ops = config.run_or_default().concurrency.docker_ops as usize;
                    super::run::resolve_task_workdirs_concurrent(
                        bindings,
                        &super::run::local_provider()?,
                        docker_ops,
                    )?;
                }
                Ok(())
            })?;
            if !images_ready {
                return Ok(super::run::EXIT_INFRASTRUCTURE);
            }
            let eligibility = if prepared.options.eligibility {
                presenter.phase(ProgressPhase::Eligibility);
                let key = aiperf_eval::runs::trial::eligibility::EligibilityKey::for_tasks(
                    sandbox,
                    config.agent.limits.wall_time_seconds,
                    config.run.as_ref().and_then(|run| run.timeout_multipliers),
                    &tasks.iter().collect::<Vec<_>>(),
                )?;
                let output = prepared
                    .options
                    .cache_dir
                    .join("eligibility")
                    .join(format!("{}.json", key.digest()?));
                Some(run_eligibility(sandbox, key, &tasks, &output)?)
            } else {
                None
            };
            if prepared.options.prepare_only {
                presenter.release();
                create_job(&prepared.job.path)?;
                write_input(
                    &prepared.job.path.join("dataset.lock.json"),
                    &prepared.dataset.lock_json,
                )?;
                if let Some(request_source_json) = prepared.request_source_json.as_deref() {
                    write_input(
                        &prepared.job.path.join("request-source.json"),
                        request_source_json,
                    )?;
                }
                write_input(&prepared.job.path.join("eval.yaml"), yaml.as_bytes())?;
                if let Some(eligibility) = &eligibility {
                    write_eligibility_input(&prepared.job.path, eligibility)?;
                }
                aiperf_core::terminal::output::emit(&format!(
                    "{}\n",
                    serde_json::json!({
                        "schema_version": "aiperf.eval.prepared/1", "job_dir": prepared.job.path,
                        "tasks": tasks.len(), "model_executed": false,
                    })
                ))?;
                return Ok(0);
            }
            super::run::absolutize_dataset_paths(&mut config, &prepared.job.path)?;
            let ordered = tasks.iter().collect::<Vec<_>>();
            let plan = plan_document(*config.clone(), &ordered)?;
            let (_, tasks) = super::run::index_suite_members(tasks)?;
            let mut services = super::run::eval_run_services(&config)?;
            services.progress = presenter.progress();
            services.live = presenter.live();
            // `--web` attaches as in `run::run_eval_run`, for fresh runs and
            // named-job resumes alike; a bind failure refuses the run before
            // any execution effect.
            let _web_server = match web {
                Some(bind) => Some(super::run::attach_web_observation(
                    bind,
                    &prepared.job.path,
                    &plan,
                    &mut services,
                )?),
                None => None,
            };
            if prepared.resume
                && let Some(document) = &eligibility
            {
                let output = prepared.job.path.join("eligibility.json");
                if aiperf_eval::runs::trial::eligibility::read_existing(&output, &document.key)?
                    .is_none()
                {
                    write_eligibility_input(&prepared.job.path, document)?;
                }
            }
            // Owned from here through the report (see `run::run_eval_run`).
            let _owner = super::shutdown::own_shutdown();
            let outcome = if prepared.resume {
                let run_owner =
                    aiperf_eval::runs::scheduler::RunDirLock::acquire(&prepared.job.path)?;
                super::run::block_on_local(super::shutdown::cancel_on_shutdown(resume_eval_run(
                    &run_owner, tasks, services,
                )))
            } else {
                let artifacts = EvalRunArtifacts {
                    request_source_json: prepared.request_source_json,
                    config_yaml: yaml.into_bytes(),
                    dataset_lock_json: prepared.dataset.lock_json.clone(),
                    preflight,
                    eligibility,
                };
                super::run::block_on_local(super::shutdown::cancel_on_shutdown(
                    run_eval_run_with_artifacts(
                        &prepared.job.path,
                        plan,
                        tasks,
                        services,
                        artifacts,
                    ),
                ))
            }?;
            presenter.phase(ProgressPhase::Report);
            presenter.release();
            let outcome = match outcome {
                Ok(outcome) => outcome,
                Err(error) => return super::run::eval_run_interrupted(error, &prepared.job.path),
            };
            super::run::report_with_export(
                &outcome,
                prepared.options.export_harbor,
                prepared.options.upload.as_ref(),
            )
        }
        ResolvedShortcut::Oracle {
            tasks,
            selected_ordinals,
            repositories,
            sandbox,
            wall_time_seconds,
            timeout_multipliers,
            environment,
        } => {
            let mut tasks = super::shortcut_sources::bind_selected(
                &mut prepared.dataset,
                &tasks,
                selected_ordinals.as_deref(),
                &repositories,
                &prepared.options,
            )?;
            for task in &mut tasks {
                task.set_offline_images(prepared.options.offline);
            }
            let overlays = aiperf_eval::source::inputs::capture_compose_overlays(
                &sandbox.extra_docker_compose,
                prepared.dataset.limits,
            )?;
            let Some(tasks) = prepare_oracle_programs(
                tasks,
                &sandbox,
                &environment,
                timeout_multipliers,
                overlays,
                |bindings| {
                    // Image work consumes every actual selected ordinal before sealing.
                    if prepared.options.eager_images {
                        if !prepare_images(bindings, &sandbox, &prepared.options, presenter)? {
                            return Ok(false);
                        }
                        attach_ledger_images(bindings.iter_mut(), &sandbox)?;
                        super::run::resolve_task_workdirs(
                            bindings,
                            &super::run::local_provider()?,
                        )?;
                    } else {
                        // Lazy workdirs remain actual provision observations; Compose
                        // and independent verifier workdirs resolve before execution.
                        super::run::resolve_task_workdirs_concurrent(
                            bindings,
                            &super::run::local_provider()?,
                            prepared.options.image_concurrency as usize,
                        )?;
                    }
                    Ok(true)
                },
            )?
            else {
                return Ok(super::run::EXIT_INFRASTRUCTURE);
            };
            presenter.release();
            create_job(&prepared.job.path)?;
            write_input(
                &prepared.job.path.join("dataset.lock.json"),
                &prepared.dataset.lock_json,
            )?;
            if let Some(request_source_json) = prepared.request_source_json.as_deref() {
                write_input(
                    &prepared.job.path.join("request-source.json"),
                    request_source_json,
                )?;
            }
            if prepared.options.eligibility {
                let key = aiperf_eval::runs::trial::eligibility::EligibilityKey::for_tasks(
                    &sandbox,
                    wall_time_seconds,
                    timeout_multipliers,
                    &tasks.iter().collect::<Vec<_>>(),
                )?;
                run_eligibility(
                    &sandbox,
                    key,
                    &tasks,
                    &prepared.job.path.join("eligibility.json"),
                )?;
            }
            aiperf_core::terminal::output::emit(&format!(
                "{}\n",
                serde_json::json!({
                    "schema_version": "aiperf.eval.prepared/1", "job_dir": prepared.job.path,
                    "tasks": tasks.len(), "model_executed": false,
                    "eligibility": prepared.options.eligibility,
                })
            ))?;
            Ok(0)
        }
    }
}

fn prepare_oracle_programs(
    tasks: Vec<BoundHarborTask>,
    sandbox: &SandboxConfig,
    environment: &super::task_environment::OracleEnvironment,
    multipliers: Option<aiperf_eval::capture::run_config::TimeoutMultipliers>,
    overlays: Vec<aiperf_eval::model::wire::task::topology::ComposeOverlay>,
    images: impl FnOnce(&mut [BoundHarborTask]) -> anyhow::Result<bool>,
) -> anyhow::Result<Option<Vec<BoundHarborTask>>> {
    let mut lengths = Vec::with_capacity(tasks.len());
    let mut bindings = Vec::new();
    for task in tasks {
        let mut selected = task.into_program_bindings()?;
        for binding in &mut selected {
            binding.configure_compose(sandbox, overlays.clone())?;
            binding.resolve_environment_overrides(
                &environment.agent,
                &environment.verifier,
                |name| {
                    environment
                        .values
                        .get(name)
                        .map(|value| value.exposed().to_owned())
                        .or_else(|| std::env::var(name).ok())
                },
            )?;
            binding.bind_timeout_multipliers(multipliers)?;
        }
        lengths.push(selected.len());
        bindings.extend(selected);
    }
    if !images(&mut bindings)? {
        return Ok(None);
    }
    let mut bindings = bindings.into_iter();
    lengths
        .into_iter()
        .map(|length| {
            BoundHarborTask::from_prepared_bindings(bindings.by_ref().take(length).collect())
                .map_err(anyhow::Error::from)
        })
        .collect::<anyhow::Result<Vec<_>>>()
        .map(Some)
}

fn run_package_external(
    prepared: PreparedShortcut,
    presenter: &dyn EvalPresenter,
    web: Option<crate::common::web_bind::WebBind>,
) -> anyhow::Result<i32> {
    run_package_external_with_providers(
        prepared,
        presenter,
        |_| super::run::local_provider(),
        |config, _, _| super::run::task_provider(config),
        super::run::task_provider,
        web,
    )
}

/// Reuses one preparation recipe and defers terminal execution facts to its final namespace.
///
/// `web` is the `--web` presentation request: the terminal arm attaches the
/// single-trial live observation in `run_terminal_inputs`; every other
/// path through this route (the ordinary arm, and the no-execution
/// prepare-only arm) has nothing live to observe and refuses the flag
/// before its effects. An eligibility-excluded run executes nothing either,
/// so there the flag is left unused rather than refused late.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_package_external_with_providers(
    mut prepared: PreparedShortcut,
    presenter: &dyn EvalPresenter,
    create_preparation_provider: impl FnOnce(
        &[BoundHarborTask],
    )
        -> anyhow::Result<aiperf_eval::runs::trial::LocalProvider>,
    create_terminal_provider: impl FnOnce(
        &aiperf_eval::capture::run_config::EvalRunConfig,
        &aiperf_eval::runs::external_agent::product::TerminalTaskInputs,
        aiperf_eval::execution::contracts::resolved_trial::EvalRunId,
    )
        -> anyhow::Result<aiperf_eval::runs::trial::LocalProvider>,
    create_ordinary_provider: impl FnOnce(
        &aiperf_eval::capture::run_config::EvalRunConfig,
    )
        -> anyhow::Result<aiperf_eval::runs::trial::LocalProvider>,
    web: Option<crate::common::web_bind::WebBind>,
) -> anyhow::Result<i32> {
    let ResolvedShortcut::Native { config, yaml } = prepared.document else {
        anyhow::bail!("package external shortcut requires its admitted configuration");
    };
    anyhow::ensure!(
        !prepared.resume,
        "direct external named-job recovery is not implemented yet; the original job has not been executed again"
    );
    anyhow::ensure!(
        !prepared.options.export_harbor,
        "direct external export is not implemented yet; the requested export cannot be ignored"
    );
    if !prepared.options.prepare_only {
        aiperf_eval::execution::task::binding::validate_keyless_environment(
            config.agent.env.keys().map(String::as_str),
        )?;
    }
    let acquired =
        super::shortcut_sources::acquire(&mut prepared.dataset, &config, &prepared.options)?;
    let execution = if prepared.options.prepare_only {
        None
    } else {
        let endpoint = prepared
            .endpoint
            .context("admitted package external binding missing")?;
        anyhow::ensure!(
            acquired.len() == 1,
            "package external direct execution requires exactly one acquired member; eval run scheduling remains unimplemented"
        );
        let imported = match &acquired {
            super::shortcut_sources::AcquiredHarborMembers::V1 { members, .. }
            | super::shortcut_sources::AcquiredHarborMembers::V2 { members, .. } => {
                &members
                    .first()
                    .context("acquired singleton is missing")?
                    .imported
            }
        };
        Some((
            endpoint,
            aiperf_eval::execution::task::binding::admit_task(imported)?,
        ))
    };
    let mut environment = std::collections::BTreeMap::<String, Option<String>>::new();
    let mut lookup = |name: &str| {
        environment
            .entry(name.to_owned())
            .or_insert_with(|| std::env::var(name).ok())
            .clone()
    };
    let (mut tasks, terminal_input) = if acquired.has_terminal() {
        config.validate_terminal_product()?;
        let input = acquired.into_terminal()?;
        let mut task = BoundHarborTask::bind_terminal_preparation(
            &input.imported,
            input.source.clone(),
            None,
        )?;
        task.resolve_task_environment(&config, &mut lookup)?;
        task.bind_timeout_multipliers(config.run_or_default().timeout_multipliers)?;
        (vec![task], Some(input))
    } else {
        config.validate()?;
        let tasks = if prepared.options.prepare_only {
            super::shortcut_sources::bind_preparation_acquired(&config, Path::new("/"), acquired)?
        } else {
            super::shortcut_sources::bind_acquired(&config, acquired)?
        };
        (tasks, None)
    };
    // The ordinary package-external arm is a single-trial route with no
    // live observation adapter (the terminal arm attaches its own in
    // `run_terminal_inputs`), and a prepare-only run executes nothing (the
    // viewer would have nothing to observe): refuse --web after the input
    // classification that decides the arm, BEFORE image preparation or any
    // other preparation/execution effect.
    if terminal_input.is_none() || prepared.options.prepare_only {
        super::run::refuse_web_on_single_trial(web.is_some())?;
    }
    let sandbox = config
        .sandbox
        .as_ref()
        .context("shortcut sandbox missing")?;
    let preparation_lengths = if prepared.options.prepare_only {
        let mut lengths = Vec::with_capacity(tasks.len());
        let mut bindings = Vec::new();
        for task in tasks {
            let mut selected = task.into_program_bindings()?;
            for binding in selected.iter_mut().skip(1) {
                binding.resolve_task_environment(&config, &mut lookup)?;
                binding.bind_timeout_multipliers(config.run_or_default().timeout_multipliers)?;
            }
            lengths.push(selected.len());
            bindings.extend(selected);
        }
        tasks = bindings;
        Some(lengths)
    } else {
        None
    };
    // The external package arm branches before prepare_bound_programs, so its
    // execution-only policy check lands here, before provider creation.
    if !prepared.options.prepare_only {
        super::run::validate_execution_verification_policy(&config, &tasks)?;
    }
    // The preparation provider is created before the run's offline posture
    // binds the tasks: preparing images is the online remedy the offline
    // refusal names (an online run or `aiperf eval images`, which binds tasks
    // without the posture). The posture applies from image admission onward,
    // keeping every later pool and lazy per-trial acquisition daemon-local.
    let preparation_provider = create_preparation_provider(&tasks)?;
    for task in &mut tasks {
        task.set_offline_images(prepared.options.offline);
    }
    if !prepare_images_on(
        &tasks,
        sandbox,
        &prepared.options,
        presenter,
        &preparation_provider,
    )? {
        return Ok(super::run::EXIT_INFRASTRUCTURE);
    }
    let retained_images = if let Some(input) = &terminal_input {
        let metadata = aiperf_eval::execution::task::selection::separate_verifier_metadata(
            &input.imported.package,
        )?;
        let path = sandbox
            .image_ledger
            .as_ref()
            .context("shortcut image ledger missing")?;
        let ledger = aiperf_eval::runs::trial::images::ledger::ImageLedger::read(path, false)?;
        let selected = aiperf_eval::runs::trial::images::select_prepared_images(
            input.source.clone(),
            metadata.clone(),
            &ledger,
            None,
        )?;
        let entry = selected.entry().clone();
        selected.install(tasks.first_mut().context("preparation task missing")?)?;
        Some((metadata, entry))
    } else {
        attach_ledger_images(tasks.iter_mut(), sandbox)?;
        None
    };
    // Package external direct execution always prepares up front: its
    // executors bind recorded prepared-image identity and refuse an unauthored
    // (image-default) workdir, so nothing defers to trial time here.
    super::run::resolve_task_workdirs(&mut tasks, &preparation_provider)?;
    if let Some(lengths) = preparation_lengths {
        let mut bindings = tasks.into_iter();
        tasks = lengths
            .into_iter()
            .map(|length| {
                BoundHarborTask::from_prepared_bindings(bindings.by_ref().take(length).collect())
                    .map_err(anyhow::Error::from)
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
    }
    let eligibility = if prepared.options.eligibility {
        presenter.phase(ProgressPhase::Eligibility);
        let key = aiperf_eval::runs::trial::eligibility::EligibilityKey::for_tasks(
            sandbox,
            config.agent.limits.wall_time_seconds,
            config.run.as_ref().and_then(|run| run.timeout_multipliers),
            &tasks.iter().collect::<Vec<_>>(),
        )?;
        let output = prepared
            .options
            .cache_dir
            .join("eligibility")
            .join(format!("{}.json", key.digest()?));
        Some(run_eligibility_on(
            sandbox,
            key,
            &tasks,
            &output,
            &preparation_provider,
        )?)
    } else {
        None
    };
    let excluded = eligibility.as_ref().is_some_and(|document| {
        document.tasks.iter().any(|row| {
            !matches!(
                &row.verdict,
                aiperf_eval::runs::trial::eligibility::EligibilityVerdict::Eligible { .. }
            )
        })
    });
    if prepared.options.prepare_only || excluded {
        // Prepare-only was refused at the split above. An
        // eligibility-EXCLUDED run executes nothing, so no viewer attaches —
        // eligibility screening is an allowed pre-run phase and the excluded
        // outcome is the run's own result, never a late usage error after the
        // work.
        presenter.release();
        create_job(&prepared.job.path)?;
        write_input(
            &prepared.job.path.join("dataset.lock.json"),
            &prepared.dataset.lock_json,
        )?;
        if let Some(request_source_json) = prepared.request_source_json.as_deref() {
            write_input(
                &prepared.job.path.join("request-source.json"),
                request_source_json,
            )?;
        }
        write_input(&prepared.job.path.join("eval.yaml"), yaml.as_bytes())?;
        if let Some(eligibility) = &eligibility {
            write_eligibility_input(&prepared.job.path, eligibility)?;
        }
        aiperf_core::terminal::output::emit(&format!(
            "{}\n",
            serde_json::json!({
                "schema_version": "aiperf.eval.prepared/1", "job_dir": prepared.job.path,
                "tasks": tasks.len(), "model_executed": false,
                "eligibility": prepared.options.eligibility, "excluded": excluded,
            })
        ))?;
        return Ok(0);
    }
    presenter.release();
    let (endpoint, admission) = execution.context("external execution admission missing")?;
    if let Some(input) = terminal_input {
        let (metadata, entry) = retained_images.context("retained terminal images missing")?;
        let selected = aiperf_eval::runs::trial::images::select_prepared_image_entry(
            input.source.clone(),
            metadata,
            entry,
            None,
        )?;
        let input_files = aiperf_eval::runs::run_plan::terminal_inputs::TerminalInputFiles::new(
            yaml.into_bytes(),
            input.dataset_lock_json,
            eligibility
                .as_ref()
                .map(serde_json::to_vec_pretty)
                .transpose()?,
        )
        .with_request_source(
            prepared
                .request_source_json
                .context("original terminal request source is unavailable")?,
        )
        .with_source(&input.imported)?
        .with_dataset_files(&input.files)?;
        super::run::run_terminal_inputs(
            &config,
            &prepared.job.path,
            aiperf_eval::runs::external_agent::product::TerminalTaskInputs {
                imported: input.imported,
                source: input.source,
                prepared_images: Some(selected),
            },
            endpoint,
            Some(input_files),
            lookup,
            create_terminal_provider,
            web,
        )
    } else {
        let mut task = tasks.pop().context("bound external singleton missing")?;
        task.bind_keyless_endpoint(admission, &endpoint)?;
        super::run::run_external_bound_with_provider(
            &config,
            &prepared.job.path,
            task,
            create_ordinary_provider,
        )
    }
}

fn prepare_images(
    tasks: &[BoundHarborTask],
    sandbox: &SandboxConfig,
    options: &super::harbor_style::PipelineOptions,
    presenter: &dyn EvalPresenter,
) -> anyhow::Result<bool> {
    let provider = super::run::local_provider()?;
    prepare_images_on(tasks, sandbox, options, presenter, &provider)
}

fn prepare_images_on(
    tasks: &[BoundHarborTask],
    sandbox: &SandboxConfig,
    options: &super::harbor_style::PipelineOptions,
    presenter: &dyn EvalPresenter,
    provider: &aiperf_eval::runs::trial::LocalProvider,
) -> anyhow::Result<bool> {
    presenter.phase(ProgressPhase::Images);
    // The pool's cancellation source owns shutdown signals while it runs.
    let _owner = super::shutdown::own_shutdown();
    let ledger = sandbox
        .image_ledger
        .clone()
        .unwrap_or_else(|| options.cache_dir.join("images/as-published-v1.jsonl"));
    let image_options = ImagesOptions {
        offline: options.offline,
        concurrency: options.image_concurrency as usize,
        min_free_bytes: options.min_free_bytes,
        cancellation: super::shutdown::cancel_flag_on_shutdown(),
        progress: presenter.images(),
        ..ImagesOptions::default()
    };
    if let Err(error) =
        super::run::block_on_local(aiperf_eval::runs::trial::images::pool::preflight_images(
            tasks,
            &image_options,
            &ledger,
            provider,
        ))?
    {
        presenter.release();
        return preparation_failure(error.into());
    }
    if let Some(parent) = ledger.parent() {
        create_private_parents(parent)?;
    }
    let outcomes = match super::run::block_on_local(images_command(
        tasks,
        image_options,
        &ledger,
        provider,
    ))? {
        Ok(outcomes) => outcomes,
        Err(error) => {
            presenter.release();
            return preparation_failure(error);
        }
    };
    let diagnostics = preparation_diagnostics(&outcomes);
    if diagnostics.is_empty() {
        return Ok(true);
    }
    presenter.release();
    let _ = aiperf_core::terminal::output::emit_err(&diagnostics);
    Ok(false)
}

/// Render every unsuccessful outcome before the all-or-nothing pre-job barrier.
fn preparation_diagnostics(outcomes: &[TaskImageOutcome]) -> String {
    let mut diagnostics = String::new();
    for outcome in outcomes {
        match outcome {
            TaskImageOutcome::Failed {
                task,
                stage,
                reason,
                diagnostic_file,
                ..
            } => {
                diagnostics.push_str(&format!(
                    "aiperf: image preparation failed: task={task}, stage={stage}, reason={reason}\n"
                ));
                // The private evidence file is named, never its content.
                if let Some(file) = diagnostic_file {
                    diagnostics.push_str(&format!(
                        "aiperf: image preparation evidence: task={task}, file={file}\n"
                    ));
                }
            }
            TaskImageOutcome::Skipped { task } => diagnostics.push_str(&format!(
                "aiperf: image preparation skipped: task={task}, stage=admission, reason=disk watermark stopped preparation\n"
            )),
            TaskImageOutcome::Prepared { .. } | TaskImageOutcome::Reused { .. } => {}
        }
    }
    if !diagnostics.is_empty() {
        diagnostics.push_str(
            "aiperf: requested job was not created; resolve the image preparation failures above and retry\n",
        );
    }
    diagnostics
}

fn preparation_failure(error: anyhow::Error) -> anyhow::Result<bool> {
    preparation_failure_into(error, &mut std::io::stderr().lock())
}

/// Keep settled task diagnostics when a later admission refusal stops the pool.
fn preparation_failure_into(
    error: anyhow::Error,
    sink: &mut impl std::io::Write,
) -> anyhow::Result<bool> {
    if let Some(pool) =
        error.downcast_ref::<aiperf_eval::runs::trial::images::pool::ImagesPoolError>()
    {
        // The pool error has already decided this outcome — the caller maps
        // `Ok(false)` to the infrastructure exit code — so a stderr write that
        // cannot be delivered must not replace it with the runtime-failure 1
        let _ = aiperf_core::terminal::output::emit_into(
            sink,
            &preparation_diagnostics(pool.partial_outcomes()),
        );
        if matches!(
            pool.cause(),
            aiperf_eval::runs::trial::images::pool::ImagesPoolError::Disk { .. }
                | aiperf_eval::runs::trial::images::pool::ImagesPoolError::RegistryRateLimited
                | aiperf_eval::runs::trial::images::pool::ImagesPoolError::RegistryPreflightRateLimited
                | aiperf_eval::runs::trial::images::pool::ImagesPoolError::Shutdown
        ) {
            let _ = aiperf_core::terminal::output::emit_into(sink, &format!("aiperf: {error}\n"));
            return Ok(false);
        }
    }
    Err(error)
}

fn run_eligibility(
    sandbox: &SandboxConfig,
    key: aiperf_eval::runs::trial::eligibility::EligibilityKey,
    tasks: &[BoundHarborTask],
    output: &Path,
) -> anyhow::Result<aiperf_eval::runs::trial::eligibility::EligibilityDocument> {
    let provider = super::run::local_provider()?;
    run_eligibility_on(sandbox, key, tasks, output, &provider)
}

fn run_eligibility_on(
    sandbox: &SandboxConfig,
    key: aiperf_eval::runs::trial::eligibility::EligibilityKey,
    tasks: &[BoundHarborTask],
    output: &Path,
    provider: &aiperf_eval::runs::trial::LocalProvider,
) -> anyhow::Result<aiperf_eval::runs::trial::eligibility::EligibilityDocument> {
    if let Some(parent) = output.parent() {
        create_private_parents(parent)?;
    }
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    let result = super::run::block_on_local(super::shutdown::drain_on_shutdown(
        aiperf_eval::runs::trial::eligibility::eligibility_command(
            sandbox,
            key,
            tasks,
            output,
            provider,
            Some(&cancellation),
        ),
        &cancellation,
    ))??;
    if !result.complete {
        anyhow::bail!("reference eligibility did not complete; no model eval run was started");
    }
    Ok(result)
}

/// Create a fresh owner-private diagnostic directory under `root`.
///
/// The directory is user-facing and final, so it is created directly under the
/// visible name `<pid>-<ordinal>` rather than staged and renamed. The identity
/// comes from the shared collision-checked `staging_name` allocator (one
/// process-wide counter that fails closed on exhaustion): the exclusive `mkdir`
/// reports a name another process or a recycled process id already holds as
/// `AlreadyExists`, and the allocator advances to the next ordinal.
fn create_preflight_diagnostics_dir(root: &Path) -> anyhow::Result<std::path::PathBuf> {
    use std::os::unix::fs::DirBuilderExt;
    create_private_parents(root)?;
    let (_, identity) = aiperf_core::fsio::staging_name::create_staged("preflight", |candidate| {
        // Fail closed if the allocator's layout ever stops carrying a plain
        // `<pid>-<ordinal>` identity, rather than inventing a name.
        let identity = candidate
            .strip_prefix(".preflight.")
            .and_then(|rest| rest.strip_suffix(".tmp"))
            .filter(|_| aiperf_core::fsio::staging_name::is_staging_name(candidate, "preflight"))
            .ok_or_else(|| std::io::Error::other("unexpected staging identity layout"))?;
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(root.join(identity))?;
        Ok(identity.to_owned())
    })
    .with_context(|| format!("create preflight diagnostics under {}", root.display()))?;
    Ok(root.join(identity))
}

fn create_job(path: &Path) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        create_private_parents(parent)?;
    }
    use std::os::unix::fs::DirBuilderExt;
    std::fs::DirBuilder::new().mode(0o700).create(path)?;
    Ok(())
}

fn create_private_parents(path: &Path) -> anyhow::Result<()> {
    use std::os::unix::fs::DirBuilderExt;
    let absolute = std::path::absolute(path)?;
    let mut current = std::path::PathBuf::new();
    for component in absolute.components() {
        current.push(component.as_os_str());
        match std::fs::symlink_metadata(&current) {
            Ok(metadata) if metadata.is_dir() && !metadata.file_type().is_symlink() => {}
            Ok(_) => anyhow::bail!("shortcut artifact parent must be a real directory"),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                match std::fs::DirBuilder::new().mode(0o700).create(&current) {
                    Ok(()) => {}
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                        // A concurrent creator may win after our metadata check.
                        // Admit only the same real-directory result we require above.
                        let metadata = std::fs::symlink_metadata(&current)?;
                        if !metadata.is_dir() || metadata.file_type().is_symlink() {
                            anyhow::bail!("shortcut artifact parent must be a real directory");
                        }
                    }
                    Err(error) => return Err(error.into()),
                }
            }
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

fn write_eligibility_input(
    path: &Path,
    document: &aiperf_eval::runs::trial::eligibility::EligibilityDocument,
) -> anyhow::Result<()> {
    let directory = aiperf_core::fsio::artifact_file::open_run_directory(path)?;
    document.copy_program_evidence_at(&directory)?;
    aiperf_core::fsio::artifact_file::write_create_new_at(
        &directory,
        "eligibility.json",
        &serde_json::to_vec_pretty(document)?,
    )
}

fn write_input(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    if let Some(parent) = path.parent() {
        std::fs::File::open(parent)?.sync_all()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::{PermissionsExt, symlink};

    /// Failed-preflight diagnostics stay unique and owner-private with no random
    /// identity, including when several failures race in one cache.
    #[test]
    fn preflight_diagnostic_directories_are_unique_private_and_not_random_identities() {
        let cache = tempfile::tempdir().unwrap();
        let root = cache.path().join("preflight-failures");
        let created: Vec<std::path::PathBuf> = std::thread::scope(|scope| {
            (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        (0..8)
                            .map(|_| create_preflight_diagnostics_dir(&root).unwrap())
                            .collect::<Vec<_>>()
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .flat_map(|handle| handle.join().unwrap())
                .collect()
        });
        let distinct: std::collections::BTreeSet<_> = created.iter().collect();
        assert_eq!(distinct.len(), 64);
        for directory in &created {
            assert_eq!(directory.parent().unwrap(), root);
            let mode = std::fs::metadata(directory).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o700, "{}", directory.display());
            let name = directory.file_name().unwrap().to_string_lossy();
            let (process, ordinal) = name.split_once('-').expect("pid-ordinal name");
            assert_eq!(process, std::process::id().to_string());
            assert!(ordinal.parse::<u64>().is_ok(), "{name}");
            assert!(!name.starts_with('.'), "diagnostics must stay discoverable");
            assert!(uuid::Uuid::parse_str(&name).is_err(), "{name}");
        }
    }

    /// Diagnostic names another failure already holds at the exact forced
    /// ordinals are skipped; the visible final name is the first free one.
    #[test]
    fn preflight_diagnostics_skip_names_held_at_forced_ordinals() {
        use aiperf_core::fsio::staging_name::force_ordinals_from;
        let cache = tempfile::tempdir().unwrap();
        let root = cache.path().join("preflight-failures");
        std::fs::create_dir(&root).unwrap();
        let pid = std::process::id();
        for ordinal in 80..83 {
            let held = root.join(format!("{pid}-{ordinal}"));
            std::fs::create_dir(&held).unwrap();
            std::fs::write(held.join("preflight.json"), b"earlier").unwrap();
        }
        let forced = force_ordinals_from(80);
        let created = create_preflight_diagnostics_dir(&root).unwrap();
        assert_eq!(forced.next_ordinal(), 84, "three held names, one free");
        drop(forced);
        assert_eq!(created, root.join(format!("{pid}-83")));
        for ordinal in 80..83 {
            assert_eq!(
                std::fs::read(root.join(format!("{pid}-{ordinal}/preflight.json"))).unwrap(),
                b"earlier"
            );
        }
    }

    /// Exhausting the retry budget fails closed and adopts nothing.
    #[test]
    fn preflight_diagnostics_fail_closed_when_every_name_is_held() {
        use aiperf_core::fsio::staging_name::{MAX_STAGING_ATTEMPTS, force_ordinals_from};
        let cache = tempfile::tempdir().unwrap();
        let root = cache.path().join("preflight-failures");
        std::fs::create_dir(&root).unwrap();
        let pid = std::process::id();
        let attempts = u64::from(MAX_STAGING_ATTEMPTS);
        for ordinal in 0..attempts {
            std::fs::create_dir(root.join(format!("{pid}-{ordinal}"))).unwrap();
        }
        let forced = force_ordinals_from(0);
        let error = create_preflight_diagnostics_dir(&root).unwrap_err();
        assert_eq!(forced.next_ordinal(), attempts);
        drop(forced);
        assert!(
            format!("{error:#}").contains("no free staging name"),
            "{error:#}"
        );
        assert_eq!(std::fs::read_dir(&root).unwrap().count() as u64, attempts);
    }

    /// A pre-existing diagnostic directory is never adopted or reused.
    #[test]
    fn preflight_diagnostics_never_adopt_an_existing_directory() {
        let cache = tempfile::tempdir().unwrap();
        let root = cache.path().join("preflight-failures");
        let first = create_preflight_diagnostics_dir(&root).unwrap();
        std::fs::write(first.join("preflight.json"), b"first").unwrap();
        let second = create_preflight_diagnostics_dir(&root).unwrap();
        assert_ne!(first, second);
        assert_eq!(
            std::fs::read(first.join("preflight.json")).unwrap(),
            b"first"
        );
        assert!(std::fs::read_dir(&second).unwrap().next().is_none());
    }

    #[test]
    fn oracle_preparation_retains_each_original_private_and_timing_binding() {
        use aiperf_eval::execution::task::{
            harbor::OriginalHarborTask, source_identity::TaskSourceIdentity,
        };
        use aiperf_eval::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
        let source = tempfile::tempdir().unwrap();
        std::fs::create_dir(source.path().join("tests")).unwrap();
        std::fs::write(source.path().join("tests/test.sh"), "exit 0\n").unwrap();
        std::fs::write(source.path().join("instruction.md"), "Root\n").unwrap();
        let mut authored = "schema_version = '1.0'\n[environment]\ndocker_image = 'agent:original'\nworkdir = '/work'\n[environment.env]\nPRIVATE_ROOT = 'agent-original'\n".to_owned();
        for (ordinal, name) in ["one", "two"].into_iter().enumerate() {
            let directory = source.path().join("steps").join(name);
            std::fs::create_dir_all(&directory).unwrap();
            std::fs::write(directory.join("instruction.md"), format!("Step {name}\n")).unwrap();
            authored.push_str(&format!("[[steps]]\nname = '{name}'\n[steps.agent]\ntimeout_sec = {}\n[steps.agent.env]\nPRIVATE_STEP = '{name}'\n[steps.verifier]\ntimeout_sec = {}\nenvironment_mode = 'separate'\n[steps.verifier.env]\nPRIVATE_CHECK = '{name}-check'\n[steps.verifier.environment]\ndocker_image = 'checker:{name}'\nworkdir = '/checker-{name}'\n", ordinal + 2, ordinal + 5));
        }
        std::fs::write(source.path().join("task.toml"), authored).unwrap();
        let imported = HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(source.path().to_string_lossy()).unwrap())
            .unwrap();
        let identity = TaskSourceIdentity::from_package(&imported, "oracle-preparation");
        let root = OriginalHarborTask::materialize(imported)
            .unwrap()
            .bind_step(identity, 0, None)
            .unwrap();
        let sandbox = serde_json::from_value(
            serde_json::json!({"verify":"authored", "verifier_egress":"authored"}),
        )
        .unwrap();
        let environment =
            super::super::task_environment::OracleEnvironment::parse(&[], &[], None).unwrap();
        let mut observed = false;
        let prepared = prepare_oracle_programs(
            vec![root],
            &sandbox,
            &environment,
            Some(aiperf_eval::capture::run_config::TimeoutMultipliers {
                verifier: Some(2.0),
                ..Default::default()
            }),
            Vec::new(),
            |bindings| {
                observed = true;
                assert_eq!(bindings.len(), 2);
                assert!(bindings[0].original_step().is_followed_by(&bindings[1]));
                for (ordinal, binding) in bindings.iter().enumerate() {
                    let name = ["one", "two"][ordinal];
                    // Harbor owns Agent bindings in environment.env; the
                    // arbitrary steps.agent.env extra is intentionally ignored.
                    assert_eq!(
                        binding.agent_environment_values()["PRIVATE_ROOT"].exposed(),
                        "agent-original"
                    );
                    assert!(
                        !binding
                            .agent_environment_values()
                            .contains_key("PRIVATE_STEP")
                    );
                    assert!(
                        binding
                            .verifier_environment_values()
                            .values()
                            .any(|value| value.exposed() == format!("{name}-check"))
                    );
                    assert_eq!(
                        binding.verifier_timeout(),
                        Some(std::time::Duration::from_secs((ordinal as u64 + 5) * 2))
                    );
                    assert_eq!(
                        binding.verifier.as_ref().unwrap().workdir.as_deref(),
                        Some(format!("/checker-{name}").as_str())
                    );
                }
                Ok(true)
            },
        )
        .unwrap()
        .unwrap();
        assert!(observed);
        let retained = prepared[0].prepared_program().unwrap().bindings();
        assert_eq!(retained.len(), 2);
        assert!(retained[0].original_step().is_followed_by(&retained[1]));
        for (binding, name) in retained.iter().zip(["one", "two"]) {
            assert_eq!(
                binding.agent_environment_values()["PRIVATE_ROOT"].exposed(),
                "agent-original"
            );
            assert_eq!(
                binding.verifier_environment_values()["PRIVATE_CHECK"].exposed(),
                format!("{name}-check")
            );
        }
        assert_eq!(
            retained[0].manifest.agent_timeout,
            Some(std::time::Duration::from_secs(2))
        );
        assert_eq!(
            retained[1].manifest.agent_timeout,
            Some(std::time::Duration::from_secs(3))
        );
    }

    #[test]
    fn shortcut_eligibility_input_refuses_hash_only_or_detached_program_companions() {
        use aiperf_eval::model::wire::policy::{VerifierEgress, VerifyMode};
        use aiperf_eval::runs::trial::eligibility::{
            EligibilityCounts, EligibilityDocument, EligibilityKey, EligibilityTask,
            EligibilityVerdict, KnownIssuesBinding, OracleBudgetPolicy,
        };
        let source = tempfile::tempdir().unwrap();
        let job = tempfile::tempdir().unwrap();
        let held = aiperf_core::fsio::artifact_file::open_run_directory(source.path()).unwrap();
        let bytes = b"passive transport fixture, not an execution witness\n";
        aiperf_core::fsio::artifact_file::write_create_new_at(&held, "original.jsonl", bytes)
            .unwrap();
        let mut files =
            aiperf_eval::runs::trial::eligibility::program_evidence::ProgramEvidenceFiles::default(
            );
        let reference = files.retain(&held, "original.jsonl").unwrap();
        let key = EligibilityKey {
            lock_sha256: "a".repeat(64),
            image_ledger_sha256: None,
            verify: VerifyMode::InPlace,
            verifier_egress: VerifierEgress::None,
            verifier_version: aiperf_eval::runs::trial::eligibility::VERIFIER_VERSION.into(),
            oracle_budget: OracleBudgetPolicy::TaskAuthored,
            task_timing: Some(vec![
                aiperf_eval::model::wire::budget::ReferenceTaskTiming {
                    name: "transport".into(),
                    ordinal: 0,
                    agent_allowance: None,
                    verifier_allowance: std::time::Duration::from_secs(30).into(),
                },
            ]),
            program_timing: Some(
                aiperf_eval::model::wire::budget::ReferenceProgramTimingBinding {
                    sha256: "b".repeat(64),
                    encoded_sha256: "c".repeat(64),
                    encoded_length: 1,
                    programs: 1,
                    agent_multiplier_bits: None,
                },
            ),
        };
        let document = EligibilityDocument {
            schema: aiperf_eval::runs::trial::eligibility::ELIGIBILITY_SCHEMA.into(),
            key_sha256: key.digest().unwrap(),
            key: key.clone(),
            known_issues: KnownIssuesBinding {
                version: 1,
                sha256: "0".repeat(64),
                dataset: "transport".into(),
                applies: false,
            },
            tasks: vec![EligibilityTask {
                task: "transport".into(),
                ordinal: 0,
                image_id: None,
                solve: None,
                program: Some(reference.clone()),
                verdict: EligibilityVerdict::InfrastructureFailed {
                    stage: "oracle".into(),
                    reason: "transport only".into(),
                },
                known_issue: None,
            }],
            counts: EligibilityCounts {
                infrastructure_failed: 1,
                ..Default::default()
            },
            uv_unproven: Vec::new(),
            pending: Vec::new(),
            complete: false,
            program_files: files,
        };
        // A retained, hash-consistent byte stream alone is not original program
        // input/witness/journal/aggregation correspondence. No metadata may land.
        assert!(write_eligibility_input(job.path(), &document).is_err());
        assert!(!job.path().join("eligibility.json").exists());
        assert_eq!(
            std::fs::read(source.path().join("original.jsonl")).unwrap(),
            bytes
        );
        let missing = tempfile::tempdir().unwrap();
        let mut detached = document;
        detached.program_files = Default::default();
        assert!(write_eligibility_input(missing.path(), &detached).is_err());
        assert!(!missing.path().join("eligibility.json").exists());
    }

    #[test]
    fn preparation_barrier_renders_every_failure_and_retry_guidance() {
        let outcomes = vec![
            TaskImageOutcome::Failed {
                task: "astropy__astropy-8707".into(),
                stage: "facts".into(),
                reason: "facts probe failed".into(),
                diagnostic_file: None,
                diagnostic: None,
            },
            TaskImageOutcome::Failed {
                task: "second-task".into(),
                stage: "build".into(),
                reason: "build failed".into(),
                diagnostic_file: None,
                diagnostic: None,
            },
            TaskImageOutcome::Skipped {
                task: "third-task".into(),
            },
        ];
        let rendered = preparation_diagnostics(&outcomes);
        assert!(
            rendered.contains("task=astropy__astropy-8707, stage=facts, reason=facts probe failed")
        );
        assert!(rendered.contains("task=second-task, stage=build, reason=build failed"));
        assert!(rendered.contains("task=third-task, stage=admission"));
        assert!(rendered.contains("requested job was not created"));
        assert!(rendered.contains("retry"));
        assert_eq!(preparation_diagnostics(&[]), "");
    }

    #[test]
    fn partial_preparation_refusals_keep_every_settled_failure() {
        use aiperf_eval::runs::trial::images::pool::ImagesPoolError;
        for cause in [
            ImagesPoolError::RegistryRateLimited,
            ImagesPoolError::Disk {
                available: 0,
                watermark: 1,
                remaining: 2,
                required: 2,
                strict_required: 2,
                requirement_kind: "fixture",
                estimate_scope: "fixture",
            },
        ] {
            let cause_text = cause.to_string();
            let error = ImagesPoolError::Partial {
                cause: Box::new(cause),
                outcomes: vec![
                    TaskImageOutcome::Failed {
                        task: "alpha".into(),
                        stage: "build".into(),
                        reason: "ordinary failure".into(),
                        diagnostic_file: None,
                        diagnostic: None,
                    },
                    TaskImageOutcome::Failed {
                        task: "beta".into(),
                        stage: "facts".into(),
                        reason: "facts failure".into(),
                        diagnostic_file: None,
                        diagnostic: None,
                    },
                ],
            };
            let mut sink = Vec::new();
            assert!(!preparation_failure_into(error.into(), &mut sink).unwrap());
            let stderr = String::from_utf8(sink).unwrap();
            assert!(
                stderr.contains("task=alpha, stage=build, reason=ordinary failure"),
                "{stderr}"
            );
            assert!(
                stderr.contains("task=beta, stage=facts, reason=facts failure"),
                "{stderr}"
            );
            assert!(stderr.contains("requested job was not created"), "{stderr}");
            assert!(stderr.contains("retry"), "{stderr}");
            assert!(stderr.contains(&cause_text), "{stderr}");
        }
    }

    #[test]
    fn preparation_stop_is_infrastructure_but_integrity_errors_propagate() {
        assert!(
            !preparation_failure(
                aiperf_eval::runs::trial::images::pool::ImagesPoolError::Shutdown.into()
            )
            .unwrap()
        );
        assert!(preparation_failure(anyhow::anyhow!("invalid ledger")).is_err());
    }

    #[test]
    fn shortcut_job_and_inputs_are_private_create_new_and_symlink_parents_refuse() {
        let root = tempfile::tempdir().unwrap();
        let job = root.path().join("jobs/first");
        create_job(&job).unwrap();
        assert_eq!(
            std::fs::metadata(&job).unwrap().permissions().mode() & 0o777,
            0o700
        );
        let input = job.join("eval.yaml");
        write_input(&input, b"first").unwrap();
        assert_eq!(
            std::fs::metadata(&input).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert!(write_input(&input, b"second").is_err());
        assert_eq!(std::fs::read(&input).unwrap(), b"first");
        assert!(create_job(&job).is_err());
        let outside = tempfile::tempdir().unwrap();
        symlink(outside.path(), root.path().join("alias")).unwrap();
        assert!(create_job(&root.path().join("alias/blocked")).is_err());
        assert!(!outside.path().join("blocked").exists());
    }
}
