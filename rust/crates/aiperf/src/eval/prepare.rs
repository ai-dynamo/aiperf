// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval images` and `aiperf eval eligibility`: the two preparation steps an `eval run` configuration takes
//! before its first run.
//!
//! - `images <eval.yaml>` builds each selected task image as published, records uv, and
//!   appends the ledger at `sandbox.image_ledger` (resumable).
//! - `eligibility <eval.yaml> [-o FILE]` runs each task's reference solution
//!   through the trial lifecycle on the ledger's images and writes
//!   `eligibility.json` (cached by its key, checkpointed per task).
//!
//! Both read the same configuration `eval run` reads, re-acquire the same
//! lock and bind the same members.

use std::path::{Path, PathBuf};

use anyhow::Context as _;
use clap::Parser;

use aiperf_eval::capture::run_config::{DatasetConfig, EvalRunConfig};
use aiperf_eval::runs::trial::eligibility::eligibility_command;
use aiperf_eval::runs::trial::images::pool::ImagesPoolError;
use aiperf_eval::runs::trial::images::{ImagesOptions, TaskImageOutcome, images_command};

use super::read_bounded_eval_file;
#[cfg(not(unix))]
use super::run::bind_harbor_members;
use super::run::{EXIT_INFRASTRUCTURE, bind_with_images, block_on_local, local_provider};

/// The default disk watermark: 20 GiB free on the daemon's image storage.
const DEFAULT_MIN_FREE_BYTES: u64 = 20 * 1024 * 1024 * 1024;

#[derive(Debug, Parser)]
#[command(
    name = "images",
    about = "Prepare Docker images: build as published and record every selected task image into \
             sandbox.image_ledger (resumable)"
)]
struct EvalImagesFlags {
    /// An eval document selecting Docker and dataset.kind: harbor.
    config: PathBuf,
    /// Actual daemon free-space watermark for preflight and per-worker admission.
    #[arg(long, default_value_t = DEFAULT_MIN_FREE_BYTES)]
    min_free_bytes: u64,
    /// Independently owned image preparation workers (capped: each owns an OS
    /// thread, a runtime and Docker CLI processes).
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(1..=64))]
    concurrency: u32,
    /// Publish each selected task image to this registry repository and write
    /// the prepared-registry manifest, instead of the Docker image ledger.
    /// Kubernetes runs consume that manifest; it is the publication step they
    /// otherwise have no command for.
    #[arg(long, requires = "registry_credentials")]
    publish_repository: Option<String>,
    /// Explicit Docker auths document the publication authenticates with.
    /// Never a credential value: the path is read, the value stays out of argv.
    #[arg(long, requires = "publish_repository")]
    registry_credentials: Option<PathBuf>,
    /// The prepared-registry manifest `--publish` writes.
    #[arg(
        long,
        default_value = "prepared-images.json",
        requires = "publish_repository"
    )]
    prepared_images: PathBuf,
}

#[cfg(test)]
mod image_worker_admission_tests {
    use super::*;

    #[test]
    fn image_worker_width_is_validated_before_any_thread_or_config_io() {
        for width in [0, 65, u32::MAX] {
            let width = width.to_string();
            assert!(
                EvalImagesFlags::try_parse_from([
                    "images",
                    "fixture.yaml",
                    "--concurrency",
                    width.as_str(),
                ])
                .is_err()
            );
        }
        for width in [1, 64] {
            let argument = width.to_string();
            let flags = EvalImagesFlags::try_parse_from([
                "images",
                "fixture.yaml",
                "--concurrency",
                argument.as_str(),
            ])
            .unwrap();
            assert_eq!(flags.concurrency, width);
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "eligibility",
    about = "Run each selected task's reference solution in Docker through the trial lifecycle and \
             write eligibility.json"
)]
struct EvalEligibilityFlags {
    /// An eval document selecting Docker and dataset.kind: harbor or openlab.
    config: PathBuf,
    /// The eligibility document (Protected); reused when its key matches.
    #[arg(short = 'o', long, default_value = "eligibility.json")]
    output: PathBuf,
}

/// Reads and validates a Harbor `eval run` configuration; returns it with
/// the directory its relative paths resolve against.
///
/// `publishing` admits an explicit Kubernetes placement: publication is the one
/// preparation command that serves Kubernetes runs, because it is what produces
/// the prepared-registry manifest they consume. Every other preparation path
/// stays Docker-only.
fn load_task_config(path: &Path, publishing: bool) -> anyhow::Result<(EvalRunConfig, PathBuf)> {
    let bytes = read_bounded_eval_file(path, "eval configuration")?;
    let config: EvalRunConfig =
        serde_yaml::from_slice(&bytes).with_context(|| format!("parsing {}", path.display()))?;
    config.validate()?;
    if super::runtime_selection::is_kubernetes(&config) && !publishing {
        anyhow::bail!(
            "eval images and eval eligibility prepare Docker images; Kubernetes runs require an explicitly published sandbox.kubernetes.prepared_images manifest, not sandbox.image_ledger"
        );
    }
    if !matches!(
        config.dataset,
        DatasetConfig::Harbor { .. } | DatasetConfig::Openlab { .. }
    ) {
        anyhow::bail!("task image preparation needs dataset.kind: harbor or openlab");
    }
    let base = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_owned();
    Ok((config, base))
}

/// The `eval images` clap command for shell-completion generation.
pub(super) fn images_cli_command() -> clap::Command {
    <EvalImagesFlags as clap::CommandFactory>::command()
}

/// The `eval eligibility` clap command for shell-completion generation.
pub(super) fn eligibility_cli_command() -> clap::Command {
    <EvalEligibilityFlags as clap::CommandFactory>::command()
}

/// Dispatch the `eval images` subcommand.
pub fn images(args: &[String]) -> anyhow::Result<i32> {
    let flags = match EvalImagesFlags::try_parse_from(crate::common::clap_output::invocation_argv(
        "aiperf eval images",
        args,
    )) {
        Ok(flags) => flags,
        Err(error) => return Ok(crate::common::clap_output::clap_outcome(error)),
    };
    let publishing = flags.publish_repository.is_some();
    let (config, base) = load_task_config(&flags.config, publishing)?;
    if matches!(config.dataset, DatasetConfig::Openlab { .. }) {
        anyhow::bail!(
            "eval images does not prepare or publish Open Lab descriptor-pinned tasks; use `aiperf eval run` with the exact descriptor pin directly (online, or daemon-local with sandbox.offline_images: true)"
        );
    }
    config
        .sandbox
        .as_ref()
        .context("eval images needs a sandbox section")?;
    // The ledger is the Docker path's output; publication writes the
    // prepared-registry manifest instead, so a Kubernetes config — which has no
    // `sandbox.image_ledger` at all — never has to name one.
    let ledger = match publishing {
        true => None,
        false => Some(
            base.join(
                config
                    .sandbox
                    .as_ref()
                    .and_then(|sandbox| sandbox.image_ledger.as_ref())
                    .context(
                        "sandbox.image_ledger names the ledger `aiperf eval images` writes; set it",
                    )?,
            ),
        ),
    };
    // The images are built from the lock alone: no ledger image is attached.
    let tasks = match &config.dataset {
        #[cfg(unix)]
        _ => super::shortcut_sources::bind_preparation_acquired(
            &config,
            &base,
            super::run::acquire_harbor_members(&config, &base, None)?,
        )?,
        #[cfg(not(unix))]
        _ => bind_harbor_members(&config, &base, None)?,
    };
    let mut image_tasks = Vec::new();
    super::run::prepare_bound_programs(
        &config,
        tasks,
        super::run::TaskPreparationPurpose::WithoutAgent,
        |bindings| {
            image_tasks = bindings.to_vec();
            Ok(())
        },
    )?;
    let tasks = image_tasks;
    if let Some(repository) = &flags.publish_repository {
        // `requires = "registry_credentials"` makes this unreachable without one.
        let credentials = flags
            .registry_credentials
            .as_ref()
            .context("--publish-repository needs --registry-credentials")?;
        // A Kubernetes selection must publish for the platform its helper
        // declares, because admission requires the two to match; a Docker
        // selection has no such constraint and builds natively.
        let target_platform = config
            .sandbox
            .as_ref()
            .and_then(|sandbox| sandbox.kubernetes.as_ref())
            .map(|kubernetes| {
                (
                    kubernetes.helper.image.platform.os.clone(),
                    kubernetes.helper.image.platform.architecture.clone(),
                )
            });
        return publish_prepared_images(
            &tasks,
            repository,
            credentials,
            &flags.prepared_images,
            &base,
            target_platform,
        );
    }
    let options = ImagesOptions {
        min_free_bytes: flags.min_free_bytes,
        concurrency: flags.concurrency as usize,
        // First SIGINT/SIGTERM stops launches and cancels bounded pumps;
        // admitted workers drain and sweep before exit. None on setup failure
        // keeps the default termination disposition.
        cancellation: super::shutdown::cancel_flag_on_shutdown(),
        ..ImagesOptions::default()
    };
    // The publish branch returned above, so a ledger is always bound here.
    let ledger = ledger.context("the Docker ledger path is bound")?;
    let provider = local_provider()?;
    let (outcomes, is_stopped) =
        match block_on_local(images_command(&tasks, options, &ledger, &provider))? {
            Ok(outcomes) => (outcomes, false),
            Err(error) => {
                let Some(pool) = error.downcast_ref::<ImagesPoolError>() else {
                    return Err(error);
                };
                if !matches!(
                    pool.cause(),
                    ImagesPoolError::Disk { .. }
                        | ImagesPoolError::RegistryRateLimited
                        | ImagesPoolError::RegistryPreflightRateLimited
                        | ImagesPoolError::Shutdown
                ) {
                    return Err(error);
                }
                let _ = aiperf_core::terminal::output::emit_err(&format!("aiperf: {error}\n"));
                if pool.partial_outcomes().is_empty() {
                    return Ok(EXIT_INFRASTRUCTURE);
                }
                (pool.partial_outcomes().to_vec(), true)
            }
        };
    let count = |predicate: fn(&TaskImageOutcome) -> bool| {
        outcomes.iter().filter(|outcome| predicate(outcome)).count()
    };
    let failed = count(|outcome| matches!(outcome, TaskImageOutcome::Failed { .. }));
    let skipped = count(|outcome| matches!(outcome, TaskImageOutcome::Skipped { .. }));
    // Reused members count too: a resumed run over a complete ledger still
    // flags every unproven uv version before eligibility runs.
    let uv_unproven = count(|outcome| {
        matches!(
            outcome,
            TaskImageOutcome::Prepared {
                uv_is_proven: false,
                ..
            } | TaskImageOutcome::Reused {
                uv_is_proven: false,
                ..
            }
        )
    });
    // The exit code is decided from final fields (`is_stopped` and the counts
    // over the completed `outcomes`) independently of the summary write, so it
    // is decided first and a failed stdout delivery must not replace it with
    // the runtime-failure 1. A would-be-success 0 still becomes 1 on
    // a genuine write failure, because the `aiperf.eval.images/2` stdout JSON
    // is the machine contract and an undelivered one is not success.
    let text = format!(
        "{}\n",
        serde_json::to_string(&serde_json::json!({
            "schema_version": "aiperf.eval.images/2",
            "ledger": ledger,
            "tasks": outcomes,
            "counts": {
                "prepared": count(|outcome| matches!(outcome, TaskImageOutcome::Prepared { .. })),
                "reused": count(|outcome| matches!(outcome, TaskImageOutcome::Reused { .. })),
                "failed": failed,
                "skipped": skipped,
                "uv_unproven": uv_unproven,
            },
        }))?
    );
    let delivered = aiperf_core::terminal::output::emit(&text);
    if is_stopped || failed > 0 || skipped > 0 {
        return Ok(crate::common::clap_output::outcome_for_print(
            EXIT_INFRASTRUCTURE,
            delivered,
        ));
    }
    Ok(crate::common::clap_output::outcome_for_print(0, delivered))
}

/// Publishes every selected task image and writes the prepared-registry
/// manifest a Kubernetes run consumes.
///
/// This is the publication step `eval run` has no other command for: the
/// detached and foreground Kubernetes paths both read
/// `sandbox.kubernetes.prepared_images`, and only this command produces it.
/// It is resumable — an already-published reference is read back rather than
/// re-pushed — and it writes the manifest only from the entries it actually
/// retained, so a partial run never claims a task it did not publish.
fn publish_prepared_images(
    tasks: &[aiperf_eval::execution::task::harbor::BoundHarborTask],
    repository: &str,
    credentials: &Path,
    output: &Path,
    base: &Path,
    target_platform: Option<(String, String)>,
) -> anyhow::Result<i32> {
    let document = read_bounded_eval_file(credentials, "registry credentials")?;
    let client =
        aiperf_eval::runs::trial::images::registry_client::RegistryClient::from_docker_auths(
            &document,
        )
        .context("reading the registry credentials document")?;
    // The credential value lives only in this private directory, which is
    // removed when the command returns; it never becomes an argument.
    let scratch = tempfile::TempDir::new().context("creating the publication scratch directory")?;
    let docker_config = aiperf_eval::runs::trial::images::publish::credential_directory(
        &document,
        scratch.path(),
        &super::docker_cli_environment()?,
    )
    .context("writing the publication credential directory")?;

    let options = aiperf_eval::runs::trial::images::publish::PublishOptions {
        cancellation: super::shutdown::cancel_flag_on_shutdown(),
        target_platform,
        ..Default::default()
    };
    let provider = local_provider()?;
    let outcomes = block_on_local(aiperf_eval::runs::trial::images::publish::publish_command(
        tasks,
        &options,
        &provider,
        &client,
        repository,
        &docker_config,
    ))?
    .context("publishing task images")?;

    let mut entries = Vec::with_capacity(outcomes.len());
    let mut failures = Vec::new();
    let mut reused = 0usize;
    for outcome in outcomes {
        match outcome {
            aiperf_eval::runs::trial::images::publish::PublishOutcome::Reused(entry) => {
                reused += 1;
                entries.push(*entry);
            }
            aiperf_eval::runs::trial::images::publish::PublishOutcome::Published(entry) => {
                entries.push(*entry)
            }
            aiperf_eval::runs::trial::images::publish::PublishOutcome::Failed { task, reason } => {
                failures.push(serde_json::json!({ "task": task, "reason": reason }))
            }
        }
    }
    let retained = entries.len();
    let manifest = aiperf_eval::runs::trial::images::publish::prepared_images(entries);
    // A manifest with no entries is not a valid document, so a run that
    // published nothing writes none rather than an empty file a Kubernetes
    // run would then refuse.
    let path = if retained == 0 {
        None
    } else {
        let path = base.join(output);
        aiperf_eval::runs::trial::images::publish::write_prepared_images(&path, &manifest)
            .with_context(|| format!("writing {}", path.display()))?;
        Some(path)
    };
    let any_failed = !failures.is_empty();
    aiperf_core::terminal::output::emit(&format!(
        "{}\n",
        serde_json::to_string(&PublicationSummary {
            schema_version: PUBLICATION_SUMMARY_SCHEMA,
            repository: repository.to_owned(),
            prepared_images: path,
            counts: PublicationCounts {
                published: retained - reused,
                reused,
                failed: failures.len(),
                selected: tasks.len(),
            },
            failures,
        })?
    ))?;
    if any_failed {
        return Ok(EXIT_INFRASTRUCTURE);
    }
    Ok(0)
}

/// The publication summary's schema tag.
const PUBLICATION_SUMMARY_SCHEMA: &str = "aiperf.eval.publish/1";

/// What one publication command reports. Typed rather than an inline JSON
/// literal so its shape is pinned by a test: it is a versioned external
/// document, and a field silently appearing or vanishing is a contract change.
#[derive(serde::Serialize)]
struct PublicationSummary<'a> {
    schema_version: &'a str,
    repository: String,
    /// Absent when nothing was retained, so no empty manifest is written.
    prepared_images: Option<PathBuf>,
    counts: PublicationCounts,
    failures: Vec<serde_json::Value>,
}

/// The per-outcome tallies a publication reports.
#[derive(serde::Serialize)]
struct PublicationCounts {
    published: usize,
    reused: usize,
    failed: usize,
    selected: usize,
}

/// Dispatch the `eval eligibility` subcommand.
pub fn eligibility(args: &[String]) -> anyhow::Result<i32> {
    let flags = match EvalEligibilityFlags::try_parse_from(
        crate::common::clap_output::invocation_argv("aiperf eval eligibility", args),
    ) {
        Ok(flags) => flags,
        Err(error) => return Ok(crate::common::clap_output::clap_outcome(error)),
    };
    let (config, base) = load_task_config(&flags.config, false)?;
    let tasks = bind_with_images(
        &config,
        &base,
        super::run::TaskPreparationPurpose::WithoutAgent,
        None,
        #[cfg(unix)]
        None,
        #[cfg(unix)]
        None,
    )?;
    let provider = local_provider()?;
    let sandbox = config
        .sandbox
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("eval eligibility needs a sandbox section"))?;
    let key = aiperf_eval::runs::trial::eligibility::EligibilityKey::for_tasks(
        sandbox,
        config.agent.limits.wall_time_seconds,
        config.run.as_ref().and_then(|run| run.timeout_multipliers),
        &tasks.iter().collect::<Vec<_>>(),
    )?;
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    let document = block_on_local(super::shutdown::drain_on_shutdown(
        eligibility_command(
            sandbox,
            key,
            &tasks,
            &flags.output,
            &provider,
            Some(&cancellation),
        ),
        &cancellation,
    ))??;
    // The exit code is decided from the completed command's final `document`
    // independently of the summary write, so it is decided first and a failed
    // stdout delivery must not replace it with the runtime-failure 1.
    // A would-be-success 0 still becomes 1 on a genuine write
    // failure, because the `aiperf.eval.eligibility.summary/1` stdout JSON is
    // the machine contract and an undelivered one is not success.
    let text = format!(
        "{}\n",
        serde_json::to_string(&serde_json::json!({
            "schema_version": "aiperf.eval.eligibility.summary/1",
            "output": flags.output,
            "key_sha256": document.key_sha256,
            "counts": document.counts,
            "uv_unproven": document.uv_unproven,
            "pending": document.pending,
            "complete": document.complete,
        }))?
    );
    let delivered = aiperf_core::terminal::output::emit(&text);
    if !document.complete {
        return Ok(crate::common::clap_output::outcome_for_print(
            EXIT_INFRASTRUCTURE,
            delivered,
        ));
    }
    Ok(crate::common::clap_output::outcome_for_print(0, delivered))
}

#[cfg(test)]
mod publication_summary_tests {
    use super::*;

    /// The publication summary is a versioned external document. Pinning its
    /// exact key set here is what makes a field silently appearing or vanishing
    /// a test failure rather than something a reviewer has to notice.
    #[test]
    fn the_publication_summary_shape_is_pinned() {
        let summary = PublicationSummary {
            schema_version: PUBLICATION_SUMMARY_SCHEMA,
            repository: "registry.example/team/images".to_owned(),
            prepared_images: Some(PathBuf::from("prepared-images.json")),
            counts: PublicationCounts {
                published: 3,
                reused: 2,
                failed: 1,
                selected: 6,
            },
            failures: vec![serde_json::json!({"task": "t", "reason": "r"})],
        };
        let value = serde_json::to_value(&summary).expect("serializes");
        let object = value.as_object().expect("an object");
        let mut keys = object.keys().map(String::as_str).collect::<Vec<_>>();
        keys.sort_unstable();
        assert_eq!(
            keys,
            [
                "counts",
                "failures",
                "prepared_images",
                "repository",
                "schema_version",
            ]
        );
        assert_eq!(object["schema_version"], "aiperf.eval.publish/1");
        let counts = object["counts"].as_object().expect("counts");
        let mut count_keys = counts.keys().map(String::as_str).collect::<Vec<_>>();
        count_keys.sort_unstable();
        assert_eq!(count_keys, ["failed", "published", "reused", "selected"]);
    }

    #[test]
    fn a_publication_that_retained_nothing_reports_no_manifest() {
        let summary = PublicationSummary {
            schema_version: PUBLICATION_SUMMARY_SCHEMA,
            repository: "registry.example/team/images".to_owned(),
            prepared_images: None,
            counts: PublicationCounts {
                published: 0,
                reused: 0,
                failed: 1,
                selected: 1,
            },
            failures: Vec::new(),
        };
        let value = serde_json::to_value(&summary).expect("serializes");
        assert!(value["prepared_images"].is_null());
    }
}

#[cfg(test)]
mod openlab_preparation_tests {
    use super::*;

    #[test]
    fn openlab_images_refuses_ledger_and_standalone_publication_before_effects() {
        let root = tempfile::tempdir().unwrap();
        let overlay = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/openlab_overlay");
        let ledger_document = serde_json::json!({
            "schema": "aiperf.eval/1",
            "dataset": {"kind": "openlab", "overlay": overlay, "tasks": ["live-agent"]},
            "endpoint_profiles": {"m": {"urls": ["http://127.0.0.1:1/v1"], "model": "m", "streaming": true}},
            "agent": {"kind": "native", "preset": "aiperf-shell-v1", "limits": {"model_calls": 1}, "sampling": {"temperature": 0.0, "max_output_tokens": 64}},
            "sandbox": {"image_ledger": "images.jsonl"}
        });
        // Publication has no ledger, so the standalone variant drops `image_ledger`.
        let mut standalone_document = ledger_document.clone();
        standalone_document["sandbox"]
            .as_object_mut()
            .unwrap()
            .remove("image_ledger");
        let standalone_flags: Vec<String> = [
            "--publish-repository",
            "registry.example/openlab",
            "--registry-credentials",
            "missing-auths.json",
            "--prepared-images",
            "prepared.json",
        ]
        .map(String::from)
        .to_vec();

        for (case, document, flags) in [
            ("ledger", &ledger_document, Vec::new()),
            ("standalone", &standalone_document, standalone_flags),
        ] {
            let path = root.path().join(format!("eval-{case}.json"));
            std::fs::write(&path, serde_json::to_vec(document).unwrap()).unwrap();
            let mut args = vec![path.to_string_lossy().into_owned()];
            args.extend(flags);
            let message = images(&args).unwrap_err().to_string();
            assert!(
                message.contains("does not prepare or publish"),
                "{case}: {message}"
            );
            assert!(message.contains("aiperf eval run"), "{case}: {message}");
            assert!(
                !message.contains("prepared registry manifest"),
                "{case}: {message}"
            );
        }
        assert!(!root.path().join("images.jsonl").exists());
        assert!(!root.path().join("prepared.json").exists());
        assert!(!root.path().join("missing-auths.json").exists());
    }
}
