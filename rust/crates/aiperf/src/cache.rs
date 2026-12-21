// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Argument contract for portable prepared-input cache operations.
//!
//! This module intentionally owns only typed command parsing. Runtime lowering
//! and archive recovery remain responsible for loading an authored dataset once
//! and rebuilding endpoint-local state from a validated archive.

use std::path::PathBuf;

use aiperf_workloads::plan::CanonicalWorkloadKind;
use aiperf_workloads::precache::{ArchiveMember, PrecacheArchive};
use aiperf_workloads::static_validation::RunRole;
use anyhow::{Context, Result};
use clap::{Args, CommandFactory, FromArgMatches, Parser, Subcommand};
use {
    aiperf_engine::phase::precache::ARCHIVE_DATASET_SNAPSHOT_MEMBER,
    aiperf_engine::phase::precache::RuntimePreparedInputSnapshot,
    aiperf_engine::phase::precache::build_archive_config_provenance,
    aiperf_engine::phase::precache::check_archive_provenance_compatible,
    aiperf_engine::phase::precache::check_archive_provenance_schema_version,
};

#[derive(Debug, Parser)]
#[command(
    name = "cache",
    disable_help_subcommand = true,
    subcommand_required = true,
    arg_required_else_help = true
)]
struct CacheCli {
    #[command(subcommand)]
    command: CacheSubcommand,
}

/// The cache clap command for shell-completion generation.
pub(crate) fn cli_command() -> clap::Command {
    <CacheCli as clap::CommandFactory>::command()
}

#[derive(Debug, Subcommand)]
enum CacheSubcommand {
    /// Load and materialize a Config-v2 dataset into a portable archive.
    Create(CacheCreateArgs),
    /// Verify an archive and print its manifest without loading a dataset source.
    Inspect(CacheInspectArgs),
    /// Check a prepared-input archive against an execution config and report whether it can be restored.
    Restore(CacheRestoreArgs),
}

#[derive(Debug, Args, PartialEq, Eq)]
pub(crate) struct CacheCreateArgs {
    /// Config-v2 authoring used to load and materialize the source dataset.
    #[arg(short = 'f', long)]
    pub(crate) config: PathBuf,
    /// Destination portable `tar+zstd` prepared-input archive.
    #[arg(short, long)]
    pub(crate) output: PathBuf,
}

#[derive(Debug, Args, PartialEq, Eq)]
pub(crate) struct CacheInspectArgs {
    /// Existing portable `tar+zstd` prepared-input archive.
    #[arg(short, long)]
    pub(crate) archive: PathBuf,
}

#[derive(Debug, Args, PartialEq, Eq)]
pub(crate) struct CacheRestoreArgs {
    /// Existing portable `tar+zstd` prepared-input archive.
    #[arg(short, long)]
    pub(crate) archive: PathBuf,
    /// Config-v2 execution settings that must be checked against archive provenance.
    #[arg(short = 'f', long)]
    pub(crate) config: PathBuf,
}

/// One parsed prepared-input cache operation.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum CacheOperation {
    /// Create a new archive from a source configuration.
    Create(CacheCreateArgs),
    /// Verify and display a validated archive manifest.
    Inspect(CacheInspectArgs),
    /// Check archive integrity and config provenance without restoring anything.
    Restore(CacheRestoreArgs),
}

/// Parse `aiperf cache ...` arguments into a command-owned typed operation.
pub(crate) fn parse(args: &[String]) -> Result<CacheOperation, clap::Error> {
    let argv = crate::common::clap_output::invocation_argv("aiperf cache", args);
    let matches = CacheCli::command().try_get_matches_from(argv)?;
    let cli = CacheCli::from_arg_matches(&matches)?;
    Ok(match cli.command {
        CacheSubcommand::Create(args) => CacheOperation::Create(args),
        CacheSubcommand::Inspect(args) => CacheOperation::Inspect(args),
        CacheSubcommand::Restore(args) => CacheOperation::Restore(args),
    })
}

/// Run one native prepared-input cache operation.
///
/// Archive-only inspection intentionally stays in this command owner: it has
/// no need to compose a registry, download a corpus, or bind an endpoint.
/// Create and restore reuse the same Config-v2 materializer and native
/// runtime preparation registry as `aiperf profile`.
pub(crate) fn run(args: &[String]) -> Result<i32> {
    match parse(args) {
        Ok(CacheOperation::Inspect(args)) => inspect(args),
        Ok(CacheOperation::Create(args)) => create(args),
        Ok(CacheOperation::Restore(args)) => restore(args),
        Err(error) => Ok(crate::common::clap_output::clap_namespace_outcome(
            &cli_command(),
            &crate::common::clap_output::invocation_argv("aiperf cache", args),
            error,
        )),
    }
}

fn inspect(args: CacheInspectArgs) -> Result<i32> {
    let archive = PrecacheArchive::read(&args.archive)
        .with_context(|| format!("validate prepared-input archive {}", args.archive.display()))?;
    aiperf_core::terminal::output::emit(&format!(
        "{}\n",
        serde_json::to_string_pretty(archive.manifest())
            .context("serialize prepared-input archive manifest")?
    ))?;
    Ok(0)
}

/// Load and materialize a Config-v2 dataset exactly once, wrap it as a
/// [`RuntimePreparedInputSnapshot`], and write a portable `tar+zstd` archive.
///
/// This reuses the exact same Config-v2 materializer (`analyze_config_v2_path`)
/// and native application composition (`compose_stock_application`) as
/// `aiperf profile`, so a created archive reflects the same validated,
/// canonically lowered run a profile execution would have used.
fn create(args: CacheCreateArgs) -> Result<i32> {
    // Environment-substituted credentials are redacted from every diagnostic
    // below, from config load through static validation and materialization.
    let secrets = aiperf_workloads::resolve::options::config::template::SecretScope::enter();
    let analysis =
        match aiperf_workloads::resolve::config::analysis::analyze_config_v2_path(&args.config) {
            Ok(analysis) => analysis,
            Err(error) => {
                let error = secrets.scrub(error);
                let _ = aiperf_core::terminal::output::emit_err(&format!(
                    "aiperf: config invalid: {error:#}\n"
                ));
                return Ok(1);
            }
        };
    if analysis.has_sweep {
        let _ = aiperf_core::terminal::output::emit_err(
            "aiperf: cache create requires exactly one resolved run; the supplied config \
             declares a sweep
",
        );
        return Ok(1);
    }
    let run = analysis.request.run;
    let application = crate::execute_mode::compose_stock_application();
    if let Err(error) = application.validate_run_static(&run, RunRole::InitialPython) {
        let error = secrets.scrub(error);
        let _ = aiperf_core::terminal::output::emit_err(&format!(
            "aiperf: config invalid: {error:#}\n"
        ));
        return Ok(1);
    }
    let materialized = match application.materialize_prepared_input(&run) {
        Ok(materialized) => materialized,
        Err(error) => {
            let error = secrets.scrub(error);
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "aiperf: cache create failed: {error:#}\n"
            ));
            return Ok(1);
        }
    };
    let payload = materialized
        .snapshot
        .encode()
        .context("encode prepared-input snapshot")?;
    let mut provenance = build_archive_config_provenance(
        &run,
        &materialized.workload_id,
        &materialized.transport_id,
        &format!("{:?}", materialized.snapshot.kind()),
        materialized.tokenizer.as_ref(),
    );
    provenance["effective_random_seed"] = serde_json::json!(materialized.effective_random_seed);
    let manifest = PrecacheArchive::write(
        &args.output,
        provenance,
        [ArchiveMember::new(ARCHIVE_DATASET_SNAPSHOT_MEMBER, payload)],
    )
    .with_context(|| format!("write prepared-input archive {}", args.output.display()))?;
    aiperf_core::terminal::output::emit(&format!(
        "{}\n",
        serde_json::to_string_pretty(&manifest).context("serialize archive manifest")?
    ))?;
    Ok(0)
}

/// Validate a portable prepared-input archive against an execution config
/// without executing a benchmark.
///
/// This is a diagnostic complement to `aiperf profile --dataset-cache-archive
/// <archive>`, which performs the actual live restoration and execution. This
/// command checks integrity, static admission and provenance compatibility
/// without remote acquisition or loading/recomposing an execution dataset.
/// Static admission may still probe an existing untyped local file for format.
fn restore(args: CacheRestoreArgs) -> Result<i32> {
    let archive = match PrecacheArchive::read(&args.archive) {
        Ok(archive) => archive,
        Err(error) => {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "aiperf: prepared-input archive invalid: {}: {error:#}\n",
                args.archive.display()
            ));
            return Ok(1);
        }
    };
    let secrets = aiperf_workloads::resolve::options::config::template::SecretScope::enter();
    let analysis =
        match aiperf_workloads::resolve::config::analysis::analyze_config_v2_path(&args.config) {
            Ok(analysis) => analysis,
            Err(error) => {
                let error = secrets.scrub(error);
                let _ = aiperf_core::terminal::output::emit_err(&format!(
                    "aiperf: config invalid: {error:#}\n"
                ));
                return Ok(1);
            }
        };
    if analysis.has_sweep {
        let _ = aiperf_core::terminal::output::emit_err(
            "aiperf: cache restore requires exactly one resolved execution config; the \
             supplied config declares a sweep
",
        );
        return Ok(1);
    }
    let run = analysis.request.run;
    let application = crate::execute_mode::compose_stock_application();
    if let Err(error) = application.validate_run_static(&run, RunRole::InitialPython) {
        let error = secrets.scrub(error);
        let _ = aiperf_core::terminal::output::emit_err(&format!(
            "aiperf: execution config invalid: {error:#}\n"
        ));
        return Ok(1);
    }
    let selection = match application
        .product_registry()
        .validate_selection_for_run(&run)
    {
        Ok(selection) => selection,
        Err(error) => {
            let error = secrets.scrub(error);
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "aiperf: execution config invalid: {error:#}\n"
            ));
            return Ok(1);
        }
    };
    if let Err(mismatch) = check_archive_provenance_schema_version(archive.config_provenance()) {
        let _ = aiperf_core::terminal::output::emit_err(&format!(
            "aiperf: prepared-input archive incompatible: {mismatch}\n"
        ));
        return Ok(1);
    }
    let tokenizer = match application.tokenizer_for_run(&run) {
        Ok(tokenizer) => tokenizer,
        Err(error) => {
            let error = secrets.scrub(error);
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "aiperf: prepared-input archive tokenizer resolution failed: {error:#}\n"
            ));
            return Ok(1);
        }
    };
    if let Err(mismatch) = check_archive_provenance_compatible(
        archive.config_provenance(),
        &run,
        selection.workload_id(),
        selection.transport_id(),
        tokenizer.as_ref(),
    ) {
        let mismatch = secrets.scrub(anyhow::anyhow!("{mismatch}"));
        let _ = aiperf_core::terminal::output::emit_err(&format!(
            "aiperf: prepared-input archive incompatible: {mismatch:#}\n"
        ));
        return Ok(1);
    }
    let Some(payload) = archive.file(ARCHIVE_DATASET_SNAPSHOT_MEMBER) else {
        let _ = aiperf_core::terminal::output::emit_err(&format!(
            "aiperf: prepared-input archive is missing its dataset snapshot member {:?}\n",
            ARCHIVE_DATASET_SNAPSHOT_MEMBER
        ));
        return Ok(1);
    };
    let snapshot = match RuntimePreparedInputSnapshot::decode(payload) {
        Ok(snapshot) => snapshot,
        Err(error) => {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "aiperf: prepared-input archive dataset snapshot invalid: {error:#}\n"
            ));
            return Ok(1);
        }
    };
    if let Err(error) = aiperf_engine::phase::precache::check_archive_remote_source_binding(
        &run,
        snapshot.remote_provenance(),
    ) {
        let _ = aiperf_core::terminal::output::emit_err(&format!(
            "aiperf: prepared-input archive incompatible: {error:#}\n"
        ));
        return Ok(1);
    }
    if let Err(error) = check_snapshot_workload_compatible(
        &snapshot,
        selection.workload_id(),
        archive.config_provenance(),
    ) {
        let _ = aiperf_core::terminal::output::emit_err(&format!(
            "aiperf: prepared-input archive incompatible: {error:#}\n"
        ));
        return Ok(1);
    }
    aiperf_core::terminal::output::emit(&format!(
        "{}\n",
        serde_json::to_string_pretty(&serde_json::json!({
            "archive": args.archive,
            "compatible": true,
            "workload_kind": format!("{:?}", snapshot.kind()),
            "manifest": archive.manifest(),
        }))
        .context("serialize prepared-input archive restore receipt")?
    ))?;
    aiperf_core::terminal::output::emit(&format!(
        "aiperf: prepared-input archive is compatible; run `aiperf profile --dataset-cache-archive {} -f {}` to execute it\n",
        args.archive.display(),
        args.config.display()
    ))?;
    Ok(0)
}

fn check_snapshot_workload_compatible(
    snapshot: &RuntimePreparedInputSnapshot,
    workload_id: &str,
    provenance: &serde_json::Value,
) -> Result<()> {
    let kind = snapshot.kind();
    anyhow::ensure!(
        provenance
            .get("workload_kind")
            .and_then(serde_json::Value::as_str)
            == Some(format!("{kind:?}").as_str()),
        "manifest workload_kind does not match decoded snapshot kind {kind:?}"
    );
    let supported = match workload_id {
        "scheduled" => kind == CanonicalWorkloadKind::Scheduled,
        // The AgentX scheduled-shaped graph path has no restore binding.
        "graph" => kind == CanonicalWorkloadKind::Graph,
        "static_accuracy" => kind == CanonicalWorkloadKind::StaticAccuracy,
        #[cfg(feature = "streaming")]
        "shadow_replay" => kind == CanonicalWorkloadKind::ShadowReplay,
        _ => false,
    };
    anyhow::ensure!(
        supported,
        "snapshot kind {kind:?} cannot be restored for selected workload {workload_id:?}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use aiperf_engine::phase::execute::plan::NativeStaticAccuracyPlan;
    use aiperf_workloads::plan::CanonicalDatasetPlan;
    use aiperf_workloads::precache::{ArchiveMember, PrecacheArchive};
    use serde_json::json;
    use {
        aiperf_engine::phase::precache::RuntimePreparedInputSnapshot,
        aiperf_engine::phase::precache::build_archive_config_provenance,
    };

    type NativeDatasetPlan = CanonicalDatasetPlan<NativeStaticAccuracyPlan>;

    use super::{CacheOperation, check_snapshot_workload_compatible, cli_command, parse, run};

    #[test]
    fn restore_help_describes_the_compatibility_check_it_performs() {
        // `cache restore` checks an archive's integrity and config provenance
        // and prints a receipt; it never rehydrates the archive or executes a
        // run (`restore` below, and the receipt's own "run `aiperf profile
        // --dataset-cache-archive ...` to execute it" line). The subcommand
        // help must not promise a recovery it does not perform.
        let command = cli_command();
        let restore = command
            .get_subcommands()
            .find(|sub| sub.get_name() == "restore")
            .expect("cache restore subcommand");
        let about = restore
            .get_about()
            .map(ToString::to_string)
            .unwrap_or_default();
        assert!(
            about.contains("Check a prepared-input archive"),
            "restore help must describe the compatibility check: {about:?}"
        );
        assert!(
            !about.to_ascii_lowercase().contains("recover"),
            "restore help must not promise a recovery: {about:?}"
        );
    }

    #[test]
    fn create_requires_config_and_output() {
        let parsed = parse(&[
            "create".to_owned(),
            "--config".to_owned(),
            "run.yaml".to_owned(),
            "--output".to_owned(),
            "prepared.tar.zst".to_owned(),
        ])
        .expect("parse cache create");
        assert!(matches!(
            parsed,
            CacheOperation::Create(args)
                if args.config == Path::new("run.yaml")
                    && args.output == Path::new("prepared.tar.zst")
        ));

        assert!(
            parse(&[
                "create".to_owned(),
                "--config".to_owned(),
                "run.yaml".to_owned(),
            ])
            .is_err()
        );
    }

    #[test]
    fn inspect_requires_only_an_archive() {
        let parsed = parse(&[
            "inspect".to_owned(),
            "--archive".to_owned(),
            "prepared.tar.zst".to_owned(),
        ])
        .expect("parse cache inspect");
        assert!(matches!(
            parsed,
            CacheOperation::Inspect(args) if args.archive == Path::new("prepared.tar.zst")
        ));
    }

    #[test]
    fn restore_requires_archive_and_execution_config() {
        let parsed = parse(&[
            "restore".to_owned(),
            "--archive".to_owned(),
            "prepared.tar.zst".to_owned(),
            "--config".to_owned(),
            "execution.yaml".to_owned(),
        ])
        .expect("parse cache restore");
        assert!(matches!(
            parsed,
            CacheOperation::Restore(args)
                if args.archive == Path::new("prepared.tar.zst")
                    && args.config == Path::new("execution.yaml")
        ));

        assert!(
            parse(&[
                "restore".to_owned(),
                "--archive".to_owned(),
                "prepared.tar.zst".to_owned(),
            ])
            .is_err()
        );
    }

    #[test]
    fn parser_rejects_unknown_options() {
        assert!(
            parse(&[
                "inspect".to_owned(),
                "--archive".to_owned(),
                "prepared.tar.zst".to_owned(),
                "--network".to_owned(),
            ])
            .is_err()
        );
    }

    #[test]
    fn inspect_validates_a_real_native_archive_without_a_runtime() {
        let temporary = tempfile::tempdir().expect("create archive parent");
        let path = temporary.path().join("prepared.tar.zst");
        PrecacheArchive::write(
            &path,
            json!({"producer": "cache-cli-test"}),
            [ArchiveMember::new(
                "inputs/000000.bin",
                b"prepared".to_vec(),
            )],
        )
        .expect("write archive");

        assert_eq!(
            run(&[
                "inspect".to_owned(),
                "--archive".to_owned(),
                path.to_string_lossy().into_owned(),
            ])
            .expect("inspect archive"),
            0
        );
    }

    fn write_synthetic_config(path: &std::path::Path, model: &str) {
        std::fs::write(
            path,
            format!(
                concat!(
                    "schemaVersion: \"2.0\"\n",
                    "benchmark:\n",
                    "  model: {model}\n",
                    "  endpoint: {{url: http://localhost:8000, type: chat}}\n",
                    "  tokenizer: {{name: builtin}}\n",
                    "  dataset:\n",
                    "    type: synthetic\n",
                    "    prompts: {{isl: 8, osl: 4}}\n",
                    "  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n",
                ),
                model = model
            ),
        )
        .expect("write synthetic Config-v2 fixture");
    }

    #[test]
    fn create_then_inspect_round_trips_a_synthetic_dataset() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = directory.path().join("run.yaml");
        write_synthetic_config(&config, "mock-model");
        let archive = directory.path().join("prepared.tar.zst");

        assert_eq!(
            run(&[
                "create".to_owned(),
                "-f".to_owned(),
                config.to_string_lossy().into_owned(),
                "-o".to_owned(),
                archive.to_string_lossy().into_owned(),
            ])
            .expect("create prepared-input archive"),
            0
        );
        assert!(archive.exists(), "cache create must write the archive");

        assert_eq!(
            run(&[
                "inspect".to_owned(),
                "--archive".to_owned(),
                archive.to_string_lossy().into_owned(),
            ])
            .expect("inspect the created archive"),
            0
        );

        let opened = PrecacheArchive::read(&archive).expect("read created archive");
        assert_eq!(
            opened.config_provenance()["workload_id"],
            json!("scheduled")
        );
        assert_eq!(opened.config_provenance()["models"], json!(["mock-model"]));
        assert!(
            opened
                .file(super::ARCHIVE_DATASET_SNAPSHOT_MEMBER)
                .is_some(),
            "created archive must carry the runtime dataset snapshot member"
        );
    }

    #[test]
    fn restore_accepts_a_matching_archive_and_execution_config() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = directory.path().join("run.yaml");
        write_synthetic_config(&config, "mock-model");
        let archive = directory.path().join("prepared.tar.zst");
        run(&[
            "create".to_owned(),
            "-f".to_owned(),
            config.to_string_lossy().into_owned(),
            "-o".to_owned(),
            archive.to_string_lossy().into_owned(),
        ])
        .expect("create prepared-input archive");

        assert_eq!(
            run(&[
                "restore".to_owned(),
                "--archive".to_owned(),
                archive.to_string_lossy().into_owned(),
                "--config".to_owned(),
                config.to_string_lossy().into_owned(),
            ])
            .expect("restore compatible archive"),
            0
        );
    }

    #[test]
    fn restore_rejects_valid_snapshot_for_a_different_workload() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = directory.path().join("run.yaml");
        write_synthetic_config(&config, "mock-model");
        let run_config =
            aiperf_workloads::resolve::config::analysis::analyze_config_v2_path(&config)
                .expect("resolve scheduled config")
                .request
                .run;
        let archive = directory.path().join("graph.tar.zst");
        let input = aiperf_core::model::graph::input::GraphInputBundle {
            programs: Vec::new(),
            segments: std::sync::Arc::new(
                aiperf_core::segment_store::LayeredSegmentBuilder::new()
                    .freeze()
                    .expect("freeze empty segment store"),
            ),
            metadata: aiperf_core::model::graph::input::GraphInputMetadata {
                format: "fixture".into(),
                root_count: 0,
                node_count: 0,
                warning_facts: Vec::new(),
            },
            concurrent_windows: None,
        };
        let graph = aiperf_workloads::plan::GraphDatasetPlan {
            input: std::sync::Arc::new(input),
            remote_provenance: None,
            random_seed: Some(1),
            default_output_tokens: 16,
            bind_default_output_tokens: false,
            allow_dataset_wrap: false,
            t_star_window: aiperf_workloads::graph::tstar::TStarWindow::default(),
            cache_bust_target: aiperf_workloads::input::graph_input::CacheBustTarget::None,
            cache_bust_media_uuids: false,
            system_prompt: None,
            ignore_trace_delays: false,
            system_idle_gap_cap_seconds: None,
            trace_idle_gap_cap_seconds: None,
            replay_resume: false,
            playback_output: None,
            plan_fidelity_gate: false,
            catalog: None,
            lazy_recipe: None,
            loop_plan: None,
        };
        let snapshot = RuntimePreparedInputSnapshot::from_dataset_plan(&NativeDatasetPlan::Graph(
            Box::new(graph),
        ))
        .expect("encode valid graph snapshot");
        assert_eq!(format!("{:?}", snapshot.kind()), "Graph");
        let provenance = build_archive_config_provenance(
            &run_config,
            "scheduled",
            "http",
            "Graph",
            Some(&aiperf_core::protocol::protocol_dto::TokenizerSpec::default()),
        );
        PrecacheArchive::write(
            &archive,
            provenance.clone(),
            [ArchiveMember::new(
                super::ARCHIVE_DATASET_SNAPSHOT_MEMBER,
                snapshot.encode().expect("serialize valid graph snapshot"),
            )],
        )
        .expect("write valid archive with matching config provenance");
        assert!(
            aiperf_engine::phase::precache::check_archive_provenance_compatible(
                &provenance,
                &run_config,
                "scheduled",
                "http",
                Some(&aiperf_core::protocol::protocol_dto::TokenizerSpec::default()),
            )
            .is_ok(),
            "provenance alone must not detect the mismatched snapshot kind"
        );
        let opened = PrecacheArchive::read(&archive).expect("read valid archive");
        let decoded = RuntimePreparedInputSnapshot::decode(
            opened
                .file(super::ARCHIVE_DATASET_SNAPSHOT_MEMBER)
                .expect("snapshot member"),
        )
        .expect("decode valid graph snapshot");
        let mismatch =
            check_snapshot_workload_compatible(&decoded, "scheduled", opened.config_provenance())
                .expect_err("scheduled workload must refuse a graph snapshot");
        assert!(
            mismatch
                .to_string()
                .contains("snapshot kind Graph cannot be restored for selected workload")
        );
        assert_eq!(
            run(&[
                "restore".to_owned(),
                "--archive".to_owned(),
                archive.to_string_lossy().into_owned(),
                "--config".to_owned(),
                config.to_string_lossy().into_owned(),
            ])
            .expect("restore reports incompatibility without a receipt"),
            1
        );
    }

    #[test]
    fn restore_rejects_a_tampered_archive() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = directory.path().join("run.yaml");
        write_synthetic_config(&config, "mock-model");
        let archive = directory.path().join("prepared.tar.zst");
        run(&[
            "create".to_owned(),
            "-f".to_owned(),
            config.to_string_lossy().into_owned(),
            "-o".to_owned(),
            archive.to_string_lossy().into_owned(),
        ])
        .expect("create prepared-input archive");

        let mut bytes = std::fs::read(&archive).expect("read archive bytes");
        let last = bytes.len() - 1;
        bytes[last] ^= 0x80;
        std::fs::write(&archive, &bytes).expect("write tampered archive");

        assert_eq!(
            run(&[
                "restore".to_owned(),
                "--archive".to_owned(),
                archive.to_string_lossy().into_owned(),
                "--config".to_owned(),
                config.to_string_lossy().into_owned(),
            ])
            .expect("restore reports tampering as a clean failure, not a panic"),
            1
        );
    }

    #[test]
    fn restore_rejects_a_provenance_incompatible_execution_config() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = directory.path().join("run.yaml");
        write_synthetic_config(&config, "mock-model");
        let archive = directory.path().join("prepared.tar.zst");
        run(&[
            "create".to_owned(),
            "-f".to_owned(),
            config.to_string_lossy().into_owned(),
            "-o".to_owned(),
            archive.to_string_lossy().into_owned(),
        ])
        .expect("create prepared-input archive");

        let other_config = directory.path().join("other.yaml");
        write_synthetic_config(&other_config, "a-different-model");

        assert_eq!(
            run(&[
                "restore".to_owned(),
                "--archive".to_owned(),
                archive.to_string_lossy().into_owned(),
                "--config".to_owned(),
                other_config.to_string_lossy().into_owned(),
            ])
            .expect("restore reports provenance mismatch as a clean failure, not a panic"),
            1
        );
    }
}
