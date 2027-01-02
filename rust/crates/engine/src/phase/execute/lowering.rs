// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native published-corpus restoration and portable snapshot I/O.
//!
//! Transport-neutral lowering lives in `aiperf_workloads::lowering`; this module
//! retains only the engine runtime snapshot and publication boundaries.

use std::path::Path;
use std::sync::Arc;

use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::config::model::runtime::PREPARED_CORPUS_PATH_ENV;
use aiperf_workloads::dataset::synthesis::generator::SyntheticMediaGeneratorFactory;
use aiperf_workloads::input::online_tokenizer::{
    OnlineTokenizerSourceResolver, lower_workload_tokenizer,
};
use aiperf_workloads::lowering::{
    self, GraphWorkloadConfigV2, LoweringContext, ScheduledWorkloadConfigV2,
};
use anyhow::{Context, Result, bail, ensure};

use crate::phase::execute::plan::{NativeDatasetPlan, NativeWorkloadPlan};

/// Native token-only graph input cannot be sent to a message/text dialect.
#[derive(Debug)]
pub struct NativeAgenticEndpointUnsupported;
impl std::fmt::Display for NativeAgenticEndpointUnsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("native agentic token-only graph requires a token-native endpoint; chat/text endpoints would discard its prompt IDs")
    }
}
impl std::error::Error for NativeAgenticEndpointUnsupported {}

pub fn validate_native_agentic_endpoint(
    context: &LoweringContext,
    workload: &GraphWorkloadConfigV2,
) -> Result<()> {
    #[derive(serde::Deserialize)]
    struct Identity {
        format: Option<String>,
    }
    // Check the actual source about to be lowered/restored, not a separate run
    // projection whose equality would otherwise be an unchecked assumption.
    let identity: Identity = serde_json::from_str(workload.dataset.get())?;
    if matches!(
        identity.format.as_deref(),
        Some("agentic_mooncake" | "applied_compute_agentic")
    ) {
        let endpoint = context.default_endpoint_profile()?;
        if !context
            .endpoints()
            .resolve_factory(&endpoint.endpoint_id)?
            .descriptor()
            .requires_raw_token_ids
        {
            return Err(NativeAgenticEndpointUnsupported.into());
        }
    }
    Ok(())
}

/// Lower graph input with native token-only endpoint admission.
pub fn lower_graph(
    run: &BenchmarkRun,
    context: &LoweringContext,
    workload: &GraphWorkloadConfigV2,
    tokenizers: &dyn OnlineTokenizerSourceResolver,
) -> Result<NativeWorkloadPlan> {
    validate_native_agentic_endpoint(context, workload)?;
    lowering::lower_graph(run, context, workload, tokenizers)
}

pub fn lower_scheduled_with_published_corpus(
    run: &BenchmarkRun,
    context: &LoweringContext,
    workload: &ScheduledWorkloadConfigV2,
    tokenizers: &dyn OnlineTokenizerSourceResolver,
    media_generator_factory: Arc<dyn SyntheticMediaGeneratorFactory>,
    timing: Option<&aiperf_workloads::dataset::dataset_timing::DatasetLoadTimingRecorder>,
) -> Result<NativeWorkloadPlan> {
    if run
        .cfg
        .runtime
        .as_ref()
        .is_some_and(|runtime| runtime.prepared_corpus_base_url.is_some())
    {
        let started = std::time::Instant::now();
        // Keep acquisition and early validation in their own phase so a failed
        // read publishes its work without nesting preparation in corpus_restore.
        let read = timing.map(|timing| timing.span("corpus_read"));
        let snapshot = context
            .source_overrides()
            .prepared_corpus_snapshot::<crate::phase::precache::RuntimePreparedInputSnapshot>(
        )?;
        snapshot.validate_corpus()?;
        drop(read);
        let (prepared_endpoint, endpoint_id, primary_model_name, tokenizer) = {
            let _prepare = timing.map(|timing| timing.span("endpoint_prepare"));
            lowering::prepare_scheduled_endpoint_and_tokenizer(
                run,
                context,
                &workload.tokenizer,
                tokenizers,
                lowering::PreparationDiagnostics::Native,
            )?
        };
        let dataset = {
            let _restore = timing.map(|timing| timing.span("corpus_restore"));
            snapshot.restore_scheduled_corpus(lowering::scheduled_corpus_request(
                run, workload, &tokenizer,
            )?)?
        };
        let plan = lowering::bind_restored_scheduled_dataset(
            run,
            context,
            workload,
            prepared_endpoint,
            endpoint_id,
            primary_model_name,
            tokenizer,
            dataset,
            timing,
        )?;
        tracing::info!(
            restore_and_bind_seconds = started.elapsed().as_secs_f64(),
            "worker scheduled corpus restored and bound"
        );
        return Ok(plan);
    }
    let Some(path) = aiperf_core::env::read_raw_os(PREPARED_CORPUS_PATH_ENV) else {
        return lowering::lower_scheduled_with_timing(
            run,
            context,
            workload,
            tokenizers,
            media_generator_factory,
            timing,
        );
    };
    // Only materialize_prepared_input is a producer. Execution with an explicit
    // publication path must never recover from a missing/invalid artifact by
    // reopening the authored source. Match the URL arm: read failures publish
    // corpus_read, while preparation and restore retain separate boundaries.
    let read = timing.map(|timing| timing.span("corpus_read"));
    let snapshot = read_published_corpus(Path::new(&path))?;
    snapshot.validate_corpus()?;
    drop(read);
    let (prepared_endpoint, endpoint_id, primary_model_name, tokenizer) = {
        let _prepare = timing.map(|timing| timing.span("endpoint_prepare"));
        lowering::prepare_scheduled_endpoint_and_tokenizer(
            run,
            context,
            &workload.tokenizer,
            tokenizers,
            lowering::PreparationDiagnostics::Native,
        )?
    };
    let dataset = {
        let _restore = timing.map(|timing| timing.span("corpus_restore"));
        snapshot.restore_scheduled_corpus(lowering::scheduled_corpus_request(
            run, workload, &tokenizer,
        )?)?
    };
    lowering::bind_restored_scheduled_dataset(
        run,
        context,
        workload,
        prepared_endpoint,
        endpoint_id,
        primary_model_name,
        tokenizer,
        dataset,
        timing,
    )
}

pub fn lower_graph_with_published_corpus(
    run: &BenchmarkRun,
    context: &LoweringContext,
    workload: &GraphWorkloadConfigV2,
    tokenizers: &dyn OnlineTokenizerSourceResolver,
) -> Result<NativeWorkloadPlan> {
    validate_native_agentic_endpoint(context, workload)?;
    let has_prepared_corpus_url = run
        .cfg
        .runtime
        .as_ref()
        .is_some_and(|runtime| runtime.prepared_corpus_base_url.is_some());
    let has_prepared_corpus = has_prepared_corpus_url
        || aiperf_core::env::read_raw_os(PREPARED_CORPUS_PATH_ENV).is_some();
    if lowering::dag_agentic::wants_dag_agentic(run, workload)? {
        // Never fall back to a graph restore or lowering for an agentic run.
        if has_prepared_corpus {
            return Err(lowering::dag_agentic::refuse_prepared_corpus(
                "a prepared corpus",
            ));
        }
        return lowering::dag_agentic::lower_dag_agentic(run, context, workload, tokenizers)
            .map(|(plan, _)| plan);
    }
    // A published corpus is restored without its loop plan, so a loop run
    // lowers its own input in its one centralized process.
    if has_prepared_corpus {
        lowering::refuse_graph_loop_route(run, workload, "a prepared corpus")?;
    }
    if has_prepared_corpus_url {
        let started = std::time::Instant::now();
        ensure!(
            !workload.recorded_agent_default,
            "prepared corpus cannot omit recorded-agent-default provenance validation"
        );
        // This branch bypasses `lower_graph`, which owns the load record on the
        // authored-load path, so it owns the one record for the restore it
        // performs. `lower_legacy_agentic_with_tokenizer` owns its own.
        let mut publisher = lowering::DatasetLoadTimingPublisher::new(run);
        // A load that failed still spent the time it spent, so the record is
        // written before any failure is propagated. Both the corpus restore and
        // the bind run inside the fallible body for that reason.
        let outcome = (|| -> Result<NativeWorkloadPlan> {
            // Cover snapshot acquisition and validation with a dedicated phase,
            // leaving tokenizer resolution outside corpus_restore.
            let read = publisher
                .recorder()
                .map(|timing| timing.span("corpus_read"));
            let snapshot = context
                .source_overrides()
                .prepared_corpus_snapshot::<crate::phase::precache::RuntimePreparedInputSnapshot>(
            )?;
            snapshot.validate_corpus()?;
            drop(read);
            let tokenizer = {
                let _resolve =
                    (!lowering::selects_trajectory_weka_lowering(run, workload)?).then(|| {
                        publisher
                            .recorder()
                            .map(|timing| timing.span("tokenizer_resolve"))
                    });
                lower_workload_tokenizer(
                    run,
                    context.endpoints(),
                    context.endpoint_profiles_slice(),
                    &workload.tokenizer,
                    tokenizers,
                )?
            };
            let dataset = {
                let _restore = publisher
                    .recorder()
                    .map(|timing| timing.span("corpus_restore"));
                snapshot.restore_graph_corpus(lowering::graph_corpus_request(
                    run, workload, &tokenizer,
                )?)?
            };
            bind_published_graph_corpus(
                run,
                context,
                workload,
                tokenizer,
                dataset,
                publisher.recorder(),
            )
        })();
        match &outcome {
            Ok(_) => publisher.succeeded(),
            Err(error) => publisher.note_failure(error),
        }
        // Publish now, at the end of the restore envelope, before the log line.
        drop(publisher);
        let plan = outcome?;
        tracing::info!(
            restore_and_bind_seconds = started.elapsed().as_secs_f64(),
            "worker graph corpus restored and bound"
        );
        return Ok(plan);
    }
    let Some(path) = aiperf_core::env::read_raw_os(PREPARED_CORPUS_PATH_ENV) else {
        return if lowering::selects_trajectory_weka_lowering(run, workload)? {
            lowering::lower_legacy_agentic(run, context, workload, tokenizers)
        } else {
            lowering::lower_graph(run, context, workload, tokenizers)
        };
    };
    ensure!(
        !workload.recorded_agent_default,
        "prepared corpus cannot omit recorded-agent-default provenance validation"
    );
    let mut publisher = lowering::DatasetLoadTimingPublisher::new(run);
    // Same shape as the URL arm above: the restore and the bind both run inside
    // the fallible body so a failed restore publishes its record too.
    let outcome = (|| -> Result<NativeWorkloadPlan> {
        // Match the URL arm, including dedicated read-phase failure records.
        let read = publisher
            .recorder()
            .map(|timing| timing.span("corpus_read"));
        let snapshot = read_published_corpus(Path::new(&path))?;
        snapshot.validate_corpus()?;
        drop(read);
        let tokenizer = {
            let _resolve =
                (!lowering::selects_trajectory_weka_lowering(run, workload)?).then(|| {
                    publisher
                        .recorder()
                        .map(|timing| timing.span("tokenizer_resolve"))
                });
            lower_workload_tokenizer(
                run,
                context.endpoints(),
                context.endpoint_profiles_slice(),
                &workload.tokenizer,
                tokenizers,
            )?
        };
        let dataset = {
            let _restore = publisher
                .recorder()
                .map(|timing| timing.span("corpus_restore"));
            snapshot
                .restore_graph_corpus(lowering::graph_corpus_request(run, workload, &tokenizer)?)?
        };
        bind_published_graph_corpus(
            run,
            context,
            workload,
            tokenizer,
            dataset,
            publisher.recorder(),
        )
    })();
    match &outcome {
        Ok(_) => publisher.succeeded(),
        Err(error) => publisher.note_failure(error),
    }
    outcome
}

/// Bind a graph-family corpus restored from a published archive.
///
/// Only the legacy WEKA binding performs a resident-endpoint bind, so only it
/// records `resident_bind`. Snapshot acquisition and early validation record
/// `corpus_read` separately. The non-legacy restore records `tokenizer_resolve`
/// before `corpus_restore` when it establishes the single spec used for request
/// validation and binding; no second resolver span or source-load phase runs.
pub fn bind_published_graph_corpus(
    run: &BenchmarkRun,
    context: &LoweringContext,
    workload: &GraphWorkloadConfigV2,
    tokenizer: aiperf_core::protocol::protocol_dto::TokenizerSpec,
    dataset: NativeDatasetPlan,
    timing: Option<&aiperf_workloads::dataset::dataset_timing::DatasetLoadTimingRecorder>,
) -> Result<NativeWorkloadPlan> {
    if lowering::selects_trajectory_weka_lowering(run, workload)? {
        let NativeDatasetPlan::PreparedLinear(prepared) = dataset else {
            bail!("WEKA publication does not contain an agentic dataset");
        };
        let _bind = timing.map(|timing| timing.span("resident_bind"));
        lowering::bind_agentic_replay_dataset(run, context, workload, tokenizer, prepared)
    } else {
        let NativeDatasetPlan::Graph(graph) = &dataset else {
            bail!("graph publication does not contain a graph dataset");
        };
        // Publication restoration must revalidate fresh endpoint references.
        // Keep this outside the ordinary cache binder: env-unset cache behavior
        // is deliberately unchanged.
        lowering::validate_graph_endpoint_profile_references(&graph.input, context)?;
        lowering::bind_restored_graph_dataset(run, context, workload, tokenizer, dataset)
    }
}

/// Publish the prepared dataset as a portable archive when a path is configured.
///
/// This is the producer for whole-corpus distribution. The archive is exactly the
/// validated lowering this run would have executed, encoded once, so a worker
/// that restores it executes the same corpus without reconstructing it.
///
/// Written through a private temporary file and renamed, so a reader never
/// observes a partially written corpus.
pub fn publish_prepared_corpus_if_requested(
    plan: &crate::phase::execute::plan::NativeWorkloadPlan,
    request: [u8; 32],
) -> Result<()> {
    let Some(path) = aiperf_core::env::read_raw_os(PREPARED_CORPUS_PATH_ENV) else {
        return Ok(());
    };
    let path = std::path::PathBuf::from(path);
    let crate::phase::execute::plan::NativeDatasetPlan::PreparedLinear(input) = &plan.dataset
    else {
        return Ok(());
    };
    ensure!(
        aiperf_workloads::phase_decision::agentic_replay::warmup_handoff_is_sealable(
            &input.warmup_handoff
        ),
        "prepared corpus publication cannot serialize a live warmup handoff"
    );
    // The runtime snapshot seals the strict resolved descriptor AND dataset
    // payload under one version and one digest; no sibling can be mixed in.
    let bytes = crate::phase::precache::RuntimePreparedInputSnapshot::from_scheduled_corpus_plan(
        plan, request,
    )?
    .encode()?;
    publish_prepared_corpus_bytes(&path, &bytes)
}

pub fn publish_prepared_corpus_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut temporary = tempfile::Builder::new()
        .prefix(".aiperf-prepared-")
        .suffix(".part")
        .tempfile_in(parent)
        .context("creating private prepared corpus staging file")?;
    aiperf_workloads::precache::compress_delivery_snapshot(bytes, temporary.as_file_mut())
        .context("compressing prepared corpus archive")?;
    temporary
        .as_file()
        .sync_all()
        .context("syncing prepared corpus archive")?;
    let compressed_bytes = temporary.as_file().metadata()?.len();
    temporary
        .persist(path)
        .map_err(|error| error.error)
        .context("publishing prepared corpus archive")?;
    tracing::info!(
        path = %path.display(),
        bytes = compressed_bytes,
        decoded_bytes = bytes.len(),
        "published prepared corpus archive"
    );
    Ok(())
}

#[cfg(any(test, feature = "test-util"))]
pub fn read_published_scheduled_corpus(
    path: &Path,
    request: [u8; 32],
) -> Result<aiperf_workloads::input::dataset_input::PreparedDatasetInput> {
    read_published_corpus(path)?
        .restore_scheduled_corpus(request)
        .context("restoring published corpus and resolved metadata")
}

pub fn read_published_corpus(
    path: &Path,
) -> Result<crate::phase::precache::RuntimePreparedInputSnapshot> {
    let file = aiperf_core::fsio::artifact_file::open_no_follow(path)
        .context("opening published prepared corpus")?;
    let byte_len = file
        .metadata()
        .context("stat published prepared corpus")?
        .len();
    let bytes = aiperf_core::fsio::artifact_file::read_open_file_bounded(file, byte_len)
        .context("reading published prepared corpus")?;
    let decoded = aiperf_workloads::precache::decompress_delivery_snapshot(&bytes)
        .context("decompressing published prepared corpus")?;
    crate::phase::precache::RuntimePreparedInputSnapshot::decode(&decoded)
        .context("decoding published corpus and resolved metadata")
}
