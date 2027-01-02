// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Time-free preparation: one Config-v2 resolver, bounded acquisition, and
//! the refusals the simulated workload cannot honour.
//!
//! Nothing here reads a clock or connects to an inference endpoint. The
//! document is resolved through the same sequence `aiperf profile --config`
//! uses, with no ambient `AIPERF_*` overlay and no endpoint or model
//! auto-detection; the caller's typed overrides are the only CLI-layer input.
//!
//! Generic Config-v2 `${VAR}` references are isolated by the public `prepare`
//! entrypoint. Authored fallbacks remain available, and host values cannot enter
//! the resolved run, its artifacts or its diagnostics *through that expansion*.
//!
//! That isolation is scoped to generic references. Typed `AIPERF_*` reads still
//! happen on this path: a few are hosted choices (the Hugging Face route
//! selector), and the rest are inherited from the shared execute-request
//! projection and the worker-width policy, so they run on every preparation —
//! `AIPERF_WORKER_GROUP_ID`/`_COUNT`, `AIPERF_WORKER_CPU_UTILIZATION_FACTOR`,
//! `AIPERF_WORKER_MAX_WORKERS_CAP`, the `AIPERF_SERVER_METRICS_*` collection
//! settings and `AIPERF_DATASET_MAX_DECODED_BYTES`. Most name the variable and
//! never echo its value, but not all: the Hugging Face route selector, the
//! worker CPU-utilization factor and the worker-count cap all interpolate the
//! rejected raw value into their error. This module therefore claims no blanket
//! "no ambient read" and no blanket value redaction; the operator-facing
//! guarantee is that document expansion never resolves from the host process.

use std::{num::NonZeroU32, path::Path};

use crate::resolve::config::analysis::read_config_v2_bounded;
use crate::resolve::config::materialize::resolve_config_v2_partial;
use crate::resolve::options::canonical_options::runtime::RuntimeOp;
use crate::resolve::options::canonical_plan::{
    CanonicalDetector, CanonicalOverlay, DetectedValue, DetectionResult, DetectionTarget,
    DocumentSection, PartialCanonicalPlan, PartialCanonicalRun, PhaseOverlay, PhaseSelector,
    RuntimeOverlay, SelectedPhaseOverlay, default_endpoint,
};
use aiperf_core::config::authoring::value::AuthoredValue;
use aiperf_core::config::model::config::BenchmarkConfig;
use aiperf_core::config::model::dataset::{CacheBustTarget, Dataset, is_h_cua_perf_format};
use aiperf_core::config::model::phase::{PhaseKind, semantic_phase_role};
use aiperf_core::config::model::replay_engine::ReplayEngine as ConfigReplayEngine;
use aiperf_core::config::model::tokenizer::is_placeholder_model_name;
use aiperf_core::config::model::transport::Transport;
use aiperf_core::config::model::workload_kind::{
    WorkloadKind, dataset_format_token, has_profiling_fixed_schedule, workload_kind,
};
use aiperf_core::protocol::runner_v2::RunRequestV2;

use crate::hosted::{
    AuthoredRun, BoxError, ConfigSource, EmbedError, EngineReason, HostEnvironment, IdentityMix,
    MediaKind, ModelKey, PhaseRole, PhaseSummary, PreparationSummary, PreparedWorkload, Provenance,
    ReplayEngine, WorkloadFamily,
};

/// Resolve, classify, acquire and refuse. Reads no clock and applies no
/// ambient `AIPERF_*` overlay.
///
/// `pub(super)`: only `hosted::api::prepare` may call this, because that
/// wrapper also isolates generic Config-v2 environment references. Calling
/// this directly would skip that isolation while still looking like the
/// public entrypoint.
pub(super) fn prepare(
    run: AuthoredRun<'_>,
    env: &HostEnvironment,
) -> Result<PreparedWorkload, EmbedError> {
    // The whole preparation runs inside one credential scope, like every live
    // Config-v2 path. Parse, preflight, plan construction, preparation,
    // post-resolution refusals and acquisition are all covered, so an authored
    // credential cannot reach a raised error's text or source chain.
    aiperf_core::rng::with_runtime_rng_backend(crate::hosted::reactor::HOSTED_RNG_BACKEND, || {
        crate::resolve::options::config::template::with_secret_scrubbing(|| {
            prepare_inner(run, env).map_err(anyhow::Error::new)
        })
    })
    .map_err(|error| match error.downcast::<EmbedError>() {
        Ok(error) => error,
        Err(error) => authoring(error),
    })
}

fn prepare_inner(
    run: AuthoredRun<'_>,
    env: &HostEnvironment,
) -> Result<PreparedWorkload, EmbedError> {
    let source = match run.config {
        ConfigSource::Text(text) => text.to_owned(),
        ConfigSource::Path(path) => read_config_v2_bounded(path).map_err(authoring)?,
    };
    let document = crate::resolve::config::render::render_config_v2_source_with_records(
        &source, None, true, None,
    )
    .map_err(authoring)?;
    let partial = crate::resolve::config::normalize::parse_config_v2_normalized(document)
        .map_err(authoring)?;
    let ignored_fields: Vec<String> = partial
        .yaml_operations
        .iter()
        .filter_map(|(path, overlay)| {
            use crate::resolve::options::{
                canonical_options::endpoint::EndpointOp, canonical_plan::EndpointOverlay,
            };
            // Copy only static authoring labels, never credential or body values.
            matches!(
                overlay,
                CanonicalOverlay::Endpoint(
                    EndpointOverlay::Urls(_)
                        | EndpointOverlay::Headers(_)
                        | EndpointOverlay::Extra(_)
                        | EndpointOverlay::CliExtra(_)
                        | EndpointOverlay::Template { .. }
                        | EndpointOverlay::SageMaker(_)
                        | EndpointOverlay::Field(
                            EndpointOp::ApiKey(_)
                                | EndpointOp::AuthType(_)
                                | EndpointOp::AwsRegion(_)
                                | EndpointOp::AwsProfile(_)
                                | EndpointOp::AwsService(_)
                        )
                ) | CanonicalOverlay::Transport(_)
            )
            .then_some((*path).to_owned())
        })
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    refuse_authored_workload(&partial)?;
    refuse_unapplied_overrides(&run.overrides)?;
    let overrides = run.overrides.clone();
    let builtin = match &env.tokenizer {
        crate::hosted::TokenizerPolicy::AsAuthored => None,
        crate::hosted::TokenizerPolicy::OfflineBuiltin { encoding } => {
            let parsed = encoding
                .parse::<aiperf_core::tokenizers::TiktokenEncoding>()
                .map_err(|_| {
                    unsupported(
                        "tokenizer policy",
                        format!(
                            "OfflineBuiltin encoding {encoding:?} is not a named built-in \
                             encoding; the resolved tokenizer must not silently differ from the \
                             authored one"
                        ),
                    )
                })?;
            Some(parsed.as_str().to_owned())
        }
    };

    let prepared = resolve_config_v2_partial(
        partial,
        |plan| {
            apply_overrides(plan, &overrides)?;
            if let Some(name) = &builtin {
                plan.apply_flag(
                    "--tokenizer",
                    CanonicalOverlay::TokenizerName(AuthoredValue::Explicit(Some(name.clone()))),
                );
                plan.apply_flag(
                    "--tokenizer-revision",
                    CanonicalOverlay::TokenizerRevision("main".into()),
                );
                plan.apply_flag(
                    "--tokenizer-trust-remote-code",
                    CanonicalOverlay::TokenizerTrustRemoteCode(false),
                );
                plan.apply_flag(
                    "--tokenizer-server-url",
                    CanonicalOverlay::TokenizerServerUrl(AuthoredValue::Explicit(None)),
                );
            }
            Ok(())
        },
        |plan, primary_model| {
            plan.prepare(
                &mut EmbedDetector::new(primary_model),
                crate::planning::planning_catalog()?,
            )
        },
    )
    .map_err(authoring)?;
    let mut request = prepared.into_request();

    // The resolved typed run is authoritative: refuse again on what the plan
    // actually selected, not only on what the document spelled. A format that
    // was spelled here is refused by its normalized name; a file format that was
    // omitted is auto-detected only in the builders, which refuse the selected
    // name before the loader runs. Resolver-routed media is refused where it
    // resolves.
    refuse_resolved_run(&request)?;
    let replay_engine = resolve_replay_engine(&mut request)?;
    // Static admission never acquires remote data: an untyped remote graph
    // fails before credential checks, the offline cache precheck, or lowering.
    #[cfg(feature = "remote-datasets")]
    crate::input::execution_input::ensure_remote_graph_formats_prepared(&request.run)
        .map_err(authoring)?;

    let mut summary = summarize(
        &request,
        replay_engine,
        run.overrides.corpus_block_tokens,
        &env.tokenizer,
    )?;
    // An unallowed ambient credential that a network acquisition would send is
    // refused before any acquisition or lowering. A cache-only run sends none.
    crate::hosted::credentials::refuse_credential_transmission(&request.run.cfg, env)?;
    // A graph workload refuses a conflicting ambient partition before any
    // acquisition, so a missing authored file cannot outrank it.
    if summary.family == WorkloadFamily::Graph {
        crate::hosted::graph_hosted::runtime::validate_worker_group_environment()?;
    }
    check_offline_acquisition(&request.run.cfg, env)?;
    // The hosted composition is always one worker group, scheduled or graph.
    // The scheduled source would otherwise inherit `AIPERF_WORKER_GROUP_*`
    // through `ModuloWorkerGroupPartition::from_env` and silently simulate a
    // shard of the corpus. Acquisition errors keep their precedence above.
    crate::hosted::graph_hosted::runtime::validate_worker_group_environment()?;
    summary.ignored_fields = ignored_fields;
    if !summary.media_kinds.is_empty() {
        return Err(crate::hosted::media::missing_image_geometry());
    }
    // Lower the resolved run once, tokenize against the same plan, and build the
    // execution body from it. `corpus` is the single owner of that lowering; there
    // is no second authority and nothing is re-derived from the request.
    let plan = crate::hosted::corpus::lower(&request.run, env).map_err(|error| {
        if let Some(admission) =
            error.downcast_ref::<crate::input::graph_input::agentic::AgenticAdmissionError>()
        {
            unsupported("agentic dataset replay policy", admission.to_string())
        } else if let Some(refusal) =
            error.downcast_ref::<crate::hosted::corpus::OfflineAcquisitionRefusal>()
        {
            acquisition_error(refusal.0.clone())
        } else {
            authoring(error)
        }
    })?;
    let prompts = crate::hosted::corpus::tokenize(&plan, &request.run, &mut summary)?;
    let body = crate::hosted::corpus::factory(plan, prompts)?;
    Ok(PreparedWorkload::from_preparation(summary, request, body))
}

// ---------- refusals ----------

pub fn unsupported(what: impl Into<String>, why: impl Into<String>) -> EmbedError {
    EmbedError::Unsupported {
        what: what.into(),
        why: why.into(),
    }
}

/// Refuse an authored workload before the typed plan exists, so a refused
/// workload never needs the plugins its preparation would compose.
pub fn refuse_authored_workload(partial: &PartialCanonicalRun) -> Result<(), EmbedError> {
    use crate::resolve::options::{
        canonical_options::endpoint::EndpointOp, canonical_plan::EndpointOverlay,
    };
    // These are real transport policies, not the workload's post-send
    // cancellation control. A hosted client path has no byte-progress events
    // or native total-request timer, so an authored positive deadline cannot
    // silently become an unenforced limit. Explicit zero disables the policy.
    if let Some(field) = partial.yaml_authored(|overlay| match overlay {
        CanonicalOverlay::Endpoint(EndpointOverlay::Field(EndpointOp::TimeoutSeconds(
            AuthoredValue::Explicit(value),
        ))) if *value > 0.0 => Some("benchmark.endpoint.timeout"),
        CanonicalOverlay::Endpoint(EndpointOverlay::Field(EndpointOp::ReadIdleTimeout(
            AuthoredValue::Explicit(value),
        ))) if *value > 0.0 => Some("benchmark.endpoint.readIdleTimeout"),
        _ => None,
    }) {
        return Err(unsupported(
            field,
            "hosted execution does not simulate total-request or response-byte idle deadlines; \
             use an explicitly disabled (zero) transport deadline or workload cancellation",
        ));
    }
    if partial
        .yaml_authored(|overlay| {
            matches!(
                overlay,
                CanonicalOverlay::Document(DocumentSection::Agent(_))
            )
            .then_some(())
        })
        .is_some()
    {
        return Err(unsupported(
            "workload agent",
            "benchmark.agent selects the live-agent workload; its tool loops branch on model \
             response content, which a simulated engine does not produce",
        ));
    }
    if partial
        .yaml_authored(|overlay| matches!(overlay, CanonicalOverlay::Accuracy(_)).then_some(()))
        .is_some()
    {
        return Err(unsupported(
            "workload static_accuracy",
            "benchmark.accuracy grades model response content, which a simulated engine does not \
             produce",
        ));
    }
    if partial
        .yaml_authored(|overlay| {
            matches!(
                overlay,
                CanonicalOverlay::Document(DocumentSection::DatasetStreams(_))
            )
            .then_some(())
        })
        .is_some()
    {
        return Err(unsupported(
            "workload shadow_replay",
            "benchmark.dataset_streams selects ShadowReplay, which builds its own real clock and \
             I/O reactor to read live source partitions; a virtual clock cannot host it",
        ));
    }
    if partial
        .yaml_authored(|overlay| {
            matches!(
                overlay,
                CanonicalOverlay::Document(DocumentSection::ShadowReplay(_))
            )
            .then_some(())
        })
        .is_some()
    {
        return Err(unsupported(
            "workload shadow_replay",
            "benchmark.shadow_replay builds its own real clock and I/O reactor to read live \
             source partitions; a virtual clock cannot host it",
        ));
    }
    if let Some(transport) = partial.yaml_authored(|overlay| match overlay {
        CanonicalOverlay::Transport(AuthoredValue::Explicit(transport)) => Some(transport.clone()),
        _ => None,
    }) {
        refuse_transport(&transport)?;
    }
    refuse_distributed_authored(partial)?;
    if let Some(datasets) = partial.yaml_datasets().map_err(authoring)? {
        for dataset in datasets {
            refuse_dataset(&dataset)?;
        }
    }
    Ok(())
}

pub fn refuse_transport(transport: &Transport) -> Result<(), EmbedError> {
    match transport {
        Transport::DryRun(config) if config.latency_model.as_deref() == Some("recorded") => {
            Err(unsupported(
                "benchmark.transport.latency_model recorded",
                "recorded latency fields would let recorded timing masquerade as simulated \
                 timing; the simulation owns physical time",
            ))
        }
        _ => Ok(()),
    }
}

pub fn refuse_distributed_authored(partial: &PartialCanonicalRun) -> Result<(), EmbedError> {
    if let Some(workers) = partial.yaml_authored(|overlay| match overlay {
        CanonicalOverlay::RuntimeField(RuntimeOverlay::Field(RuntimeOp::Workers(workers))) => {
            Some(*workers)
        }
        _ => None,
    }) && workers.is_some_and(|workers| workers > 1)
    {
        return Err(unsupported(
            "benchmark.runtime.workers",
            "a simulated deployment runs one worker; a virtual clock cannot reproduce \
             multi-worker interleaving",
        ));
    }
    if let Some(worker_groups) = partial.yaml_authored(|overlay| match overlay {
        CanonicalOverlay::RuntimeField(RuntimeOverlay::Field(RuntimeOp::WorkerGroups(groups))) => {
            Some(*groups)
        }
        _ => None,
    }) && worker_groups > 1
    {
        return Err(unsupported(
            "benchmark.runtime.worker_groups",
            "a simulated deployment is one worker group; distributed runs are refused",
        ));
    }
    Ok(())
}

pub fn refuse_dataset(dataset: &Dataset) -> Result<(), EmbedError> {
    // Only an authored name is visible here: an omitted file `format` is
    // auto-detected later, in the builders, which refuse the selected name
    // before the loader runs. One source of truth: the helper in `crate::hosted`.
    match dataset_format_token(dataset) {
        Some(format) => match crate::hosted::selected_format_media_refusal(format) {
            Some(error) => Err(error),
            None => Ok(()),
        },
        None => Ok(()),
    }
}

/// The resolved run's own classification and transport, checked after the plan
/// has had the final word.
pub fn refuse_resolved_run(request: &RunRequestV2) -> Result<(), EmbedError> {
    let cfg = &request.run.cfg;
    match workload_kind(cfg) {
        WorkloadKind::Scheduled | WorkloadKind::Graph => {}
        WorkloadKind::Agent => {
            return Err(unsupported(
                "workload agent",
                "benchmark.agent selects the live-agent workload; a simulated engine produces no \
                 model response content",
            ));
        }
        WorkloadKind::StaticAccuracy => {
            return Err(unsupported(
                "workload static_accuracy",
                "benchmark.accuracy grades model response content, which a simulated engine does \
                 not produce",
            ));
        }
        WorkloadKind::ShadowReplay => {
            return Err(unsupported(
                "workload shadow_replay",
                "ShadowReplay builds its own real clock and I/O reactor; a virtual clock cannot \
                 host it",
            ));
        }
    }
    if let Some(transport) = &cfg.transport {
        refuse_transport(transport)?;
    }
    for dataset in cfg.datasets.as_deref().unwrap_or_default() {
        refuse_dataset(dataset)?;
    }
    if let Some(workers) = cfg.runtime.as_ref().and_then(|runtime| runtime.workers)
        && workers > 1
    {
        return Err(unsupported(
            "benchmark.runtime.workers",
            "a simulated deployment runs one worker; a virtual clock cannot reproduce \
             multi-worker interleaving",
        ));
    }
    if let Some(worker_groups) = cfg.runtime.as_ref().map(|runtime| runtime.worker_groups)
        && worker_groups > 1
    {
        return Err(unsupported(
            "benchmark.runtime.worker_groups",
            "a simulated deployment is one worker group; distributed runs are refused",
        ));
    }
    Ok(())
}

pub fn refuse_unapplied_overrides(
    overrides: &crate::hosted::RunOverrides,
) -> Result<(), EmbedError> {
    if overrides.shard.is_some() {
        return Err(EmbedError::NotImplemented {
            operation: "shard selection",
        });
    }
    Ok(())
}

// ---------- overlays ----------

pub fn apply_overrides(
    plan: &mut PartialCanonicalPlan,
    overrides: &crate::hosted::RunOverrides,
) -> anyhow::Result<()> {
    if let Some(seed) = overrides.random_seed {
        plan.apply_flag(
            "--random-seed",
            CanonicalOverlay::RandomSeed(AuthoredValue::Explicit(Some(seed))),
        );
    }
    if let Some(width) = overrides.corpus_block_tokens {
        use crate::resolve::options::canonical_plan::{
            DatasetOverlay, DatasetSelector, SelectedDatasetOverlay,
        };
        plan.apply_flag(
            "--corpus-block-tokens",
            CanonicalOverlay::Dataset(SelectedDatasetOverlay {
                selector: DatasetSelector::Only,
                overlay: DatasetOverlay::PromptBlockSize(width.get()),
            }),
        );
    }
    if let Some(concurrency) = overrides.concurrency {
        let concurrency = u32::try_from(concurrency.get()).map_err(|_| {
            anyhow::anyhow!(
                "concurrency {} exceeds the authored phase's u32 range",
                concurrency
            )
        })?;
        plan.apply_flag(
            "--concurrency",
            CanonicalOverlay::Phase(SelectedPhaseOverlay {
                selector: PhaseSelector::Role(
                    aiperf_core::config::model::phase::PhaseRole::Profiling,
                ),
                overlay: PhaseOverlay::Concurrency(concurrency),
            }),
        );
    }
    Ok(())
}

// ---------- replay engine ----------

/// Select the replay engine of a `weka_trace` or `dag_jsonl` workload once and
/// write it into the run, so runtime and validation read the decision instead
/// of re-deriving it. `dag_jsonl` resolves to the trajectory engine under
/// agentic timing (an authored `agentic_replay` phase or a scenario that locks
/// it, such as `agentperf-v2`) and to the graph engine otherwise.
pub fn resolve_replay_engine(
    request: &mut RunRequestV2,
) -> Result<Option<(ReplayEngine, EngineReason)>, EmbedError> {
    let cfg = &request.run.cfg;
    let format = cfg
        .datasets
        .as_deref()
        .and_then(|datasets| datasets.first())
        .and_then(dataset_format_token);
    if !matches!(format, Some("weka_trace" | "dag_jsonl")) {
        return Ok(None);
    }
    let explicit = cfg
        .replay_engine
        .as_deref()
        .is_some_and(|value| !value.trim().is_empty());
    let fixed_schedule = has_profiling_fixed_schedule(cfg);
    let engine = aiperf_core::config::model::workload_kind::resolve_replay_engine(cfg)
        .map_err(|error| unsupported("benchmark.replay_engine", error))?;
    request.run.cfg.replay_engine = Some(engine.as_str().to_owned());
    // `EngineReason::ScenarioPin` has no producer today: no scenario pins the
    // replay engine, so an explicit engine is always an authored or CLI one.
    let reason = if explicit {
        EngineReason::Explicit
    } else if fixed_schedule {
        EngineReason::FixedScheduleReroute
    } else {
        EngineReason::Default
    };
    Ok(Some((
        match engine {
            ConfigReplayEngine::Trajectory => ReplayEngine::Trajectory,
            ConfigReplayEngine::Graph => ReplayEngine::Graph,
        },
        reason,
    )))
}

// ---------- acquisition ----------

/// The Hugging Face dataset cache an offline preparation resolves against.
///
/// An explicit `cache_dir` is already the caller's final dataset root and is
/// preserved verbatim. Only the automatically selected default is namespaced
/// by Hub authority, matching native online dataset downloads. Tokenizer
/// discovery deliberately keeps using
/// [`aiperf_core::tokenizers::hugging_face_hub_cache`] instead.
fn hugging_face_dataset_hub_cache(env: &HostEnvironment) -> Option<std::path::PathBuf> {
    match &env.cache_dir {
        Some(root) => Some(root.clone()),
        None => crate::dataset::huggingface::automatic_hf_hub_cache_path(&env.hf_endpoint).ok(),
    }
}

/// The acquisition policy the dataset load runs under.
///
/// `offline` makes the load itself cache-only, against the hub cache the
/// precheck verified, so the precheck is not the only guard: a route it did
/// not foresee fails closed instead of fetching.
pub fn acquisition_policy(env: &HostEnvironment) -> crate::dataset::loader::AcquisitionPolicy {
    if env.offline {
        crate::dataset::loader::AcquisitionPolicy::CacheOnly {
            hf_endpoint: env.hf_endpoint.clone(),
            hf_hub_cache: hugging_face_dataset_hub_cache(env),
            remote_cache_dir: env.cache_dir.clone(),
        }
    } else {
        // Hosted acquisition never attaches the ambient `.netrc` credential:
        // the remote `--input-file` lane would otherwise consult it
        // unconditionally, and no `CredentialSource` lets a host allow it.
        crate::dataset::loader::AcquisitionPolicy::Network {
            hf_endpoint: env.hf_endpoint.clone(),
            remote_cache_dir: env.cache_dir.clone(),
            ambient_netrc: false,
        }
    }
}

/// The first public Hub dataset whose acquisition remains outside the
/// policy-carrying remote-file resolver. Remote file graph inputs use the same
/// cache-only/root policy as linear file inputs; public Hub graphs do not.
pub fn offline_graph_acquisition(cfg: &BenchmarkConfig) -> Option<String> {
    cfg.datasets
        .as_deref()
        .unwrap_or_default()
        .iter()
        .find_map(|dataset| match dataset {
            Dataset::File(_) => None,
            Dataset::Public(public) => matches!(
                public
                    .source
                    .get("type")
                    .and_then(serde_json::Value::as_str),
                Some("hugging_face" | "hugging_face_file")
            )
            .then(|| format!("Hugging Face public dataset {:?}", public.name)),
            Dataset::Synthetic(_) | Dataset::AgentTasks(_) => None,
        })
}

/// Cache-only acquisition when the host sets `offline`: a miss fails closed
/// and names the artifact.
pub fn check_offline_acquisition(
    cfg: &BenchmarkConfig,
    env: &HostEnvironment,
) -> Result<(), EmbedError> {
    if !env.offline {
        return Ok(());
    }
    check_tokenizer(cfg, env)?;
    check_datasets(cfg, env)?;
    Ok(())
}

pub fn check_tokenizer(cfg: &BenchmarkConfig, env: &HostEnvironment) -> Result<(), EmbedError> {
    let Some(tokenizer) = cfg.tokenizer.as_ref() else {
        return Ok(());
    };
    let name = tokenizer.name.as_deref().unwrap_or("builtin");
    // The built-in encodings are compiled in; only a Hugging Face identity or
    // a local path is acquired.
    if name
        .parse::<aiperf_core::tokenizers::TiktokenEncoding>()
        .is_ok()
    {
        return Ok(());
    }
    if aiperf_core::tokenizers::is_local_tokenizer_path(name) {
        if !Path::new(name).exists() {
            return Err(acquisition_error(format!(
                "offline mode: tokenizer {name:?} is not present"
            )));
        }
        return Ok(());
    }
    let cache = env
        .cache_dir
        .clone()
        .or_else(aiperf_core::tokenizers::hugging_face_hub_cache);
    let Some(cache) = cache else {
        return Err(acquisition_error(format!(
            "offline mode: tokenizer {name:?} (revision {:?}) has no resolvable Hugging Face cache",
            tokenizer.revision
        )));
    };
    // Resolve the authored revision, not just the repository: a cached
    // `main` must not satisfy a run that pinned another commit.
    aiperf_core::tokenizers::offline_snapshot_in_cache(&cache, name, &tokenizer.revision).map_err(
        |error| acquisition_error(format!("offline mode: {error} (cache {})", cache.display())),
    )?;
    Ok(())
}

pub fn check_datasets(cfg: &BenchmarkConfig, env: &HostEnvironment) -> Result<(), EmbedError> {
    for dataset in cfg.datasets.as_deref().unwrap_or_default() {
        match dataset {
            Dataset::File(file) => {
                let Some(path) = file.path.as_deref() else {
                    // Inline records are already in the document.
                    continue;
                };
                let path = Path::new(path);
                if crate::dataset::remote_ref::is_remote_ref_path(path) {
                    let Some(raw) = path.to_str() else {
                        return Err(acquisition_error(
                            "offline mode: a remote dataset reference must be UTF-8".to_owned(),
                        ));
                    };
                    production_remote_precheck(
                        raw,
                        file.format.as_deref(),
                        crate::input::dataset_input::has_authored_profiling_stop_in_config(cfg),
                        env,
                    )?;
                } else if !path.exists() {
                    return Err(acquisition_error(format!(
                        "offline mode: dataset file {} is not present",
                        path.display()
                    )));
                }
            }
            Dataset::Public(public) => {
                check_public_dataset(public, env)?;
            }
            Dataset::Synthetic(_) | Dataset::AgentTasks(_) => {}
        }
    }
    Ok(())
}

#[cfg(feature = "remote-datasets")]
pub fn production_remote_precheck(
    reference: &str,
    format: Option<&str>,
    authored_profiling_stop: bool,
    env: &HostEnvironment,
) -> Result<(), EmbedError> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| {
            acquisition_error(format!("creating the offline resolver runtime: {error}"))
        })?;
    runtime
        .block_on(crate::dataset::remote::resolve_input_file_with_constraints(
            reference,
            format,
            crate::dataset::remote::ResolveConstraints {
                offline: true,
                authored_profiling_stop,
                cache_root: env.cache_dir.as_deref(),
                hf_endpoint: Some(&env.hf_endpoint),
                ..Default::default()
            },
        ))
        .map_err(|error| acquisition_error(error.to_string()))?;
    Ok(())
}

#[cfg(not(feature = "remote-datasets"))]
pub fn production_remote_precheck(
    _reference: &str,
    _format: Option<&str>,
    _authored_profiling_stop: bool,
    _env: &HostEnvironment,
) -> Result<(), EmbedError> {
    Err(acquisition_error(
        "remote dataset references require the `remote-datasets` feature".to_owned(),
    ))
}

pub fn check_public_dataset(
    public: &aiperf_core::config::model::dataset::PublicDataset,
    env: &HostEnvironment,
) -> Result<(), EmbedError> {
    let source = &public.source;
    // An absent or unrecognized source type cannot be proven cached. Failing
    // closed is the point of offline mode; passing it through would attempt a
    // network acquisition later.
    let Some(source_type) = source.get("type").and_then(serde_json::Value::as_str) else {
        return Err(acquisition_error(format!(
            "offline mode: public dataset {:?} (format {:?}) names no acquisition source type",
            public.name, public.format
        )));
    };
    match source_type {
        "hugging_face" => {
            let Some(repository) = source.get("dataset").and_then(serde_json::Value::as_str) else {
                return Err(acquisition_error(format!(
                    "offline mode: public dataset {:?} Hugging Face source names no repository",
                    public.name
                )));
            };
            let cache = hugging_face_dataset_hub_cache(env).ok_or_else(|| {
                acquisition_error(format!(
                    "offline mode: dataset {repository:?} has no resolvable Hugging Face cache"
                ))
            })?;
            crate::dataset::huggingface::cached_revision_files(
                &env.hf_endpoint,
                &cache,
                &crate::dataset::fetch::HttpDatasetFetcher::default(),
                &crate::dataset::loader::DatasetSource::HuggingFace {
                    dataset: repository.to_owned(),
                    config: source
                        .get("subset")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("")
                        .to_owned(),
                    split: source
                        .get("split")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("")
                        .to_owned(),
                    max_rows: None,
                    revision: source
                        .get("revision")
                        .and_then(serde_json::Value::as_str)
                        .map(str::to_owned),
                },
            )
            .map_err(|error| acquisition_error(error.to_string()))?;
            Ok(())
        }
        "url" => {
            let url = source
                .get("url")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("<unnamed>");
            // The authored URL can carry userinfo or credential query
            // parameters; the diagnostic names only its redacted form.
            let url = aiperf_core::model::exchange::redact::redact_url(url);
            Err(acquisition_error(format!(
                "offline mode: URL dataset {url:?} cannot be acquired; fetch it and pass a local \
                 file instead"
            )))
        }
        other => Err(acquisition_error(format!(
            "offline mode: public dataset {:?} uses acquisition source type {other:?}, which \
             cannot be proven cached",
            public.name
        ))),
    }
}

// ---------- summary ----------

pub fn resolved_family(
    kind: WorkloadKind,
    weka: Option<(ReplayEngine, EngineReason)>,
) -> WorkloadFamily {
    match weka {
        Some((ReplayEngine::Trajectory, _)) => WorkloadFamily::Scheduled,
        Some((ReplayEngine::Graph, _)) => WorkloadFamily::Graph,
        None => match kind {
            WorkloadKind::Graph => WorkloadFamily::Graph,
            _ => WorkloadFamily::Scheduled,
        },
    }
}

#[cfg(test)]
mod family_tests {
    use super::*;
    #[test]
    fn resolved_replay_engine_controls_both_family_directions() {
        assert_eq!(
            resolved_family(
                WorkloadKind::Graph,
                Some((ReplayEngine::Trajectory, EngineReason::Default))
            ),
            WorkloadFamily::Scheduled
        );
        assert_eq!(
            resolved_family(
                WorkloadKind::Graph,
                Some((ReplayEngine::Graph, EngineReason::Explicit))
            ),
            WorkloadFamily::Graph
        );
    }
}

#[cfg(test)]
mod offline_url_refusal_tests {
    use super::*;

    /// The offline precheck refuses a URL public dataset by name, but the
    /// authored URL can carry userinfo and credential query parameters: the
    /// diagnostic must name the source without echoing either.
    #[test]
    fn offline_url_refusal_redacts_url_credentials() {
        let public: aiperf_core::config::model::dataset::PublicDataset =
            serde_json::from_value(serde_json::json!({
                "name": "sharegpt",
                "format": "sharegpt",
                "source": {
                    "type": "url",
                    "url": "https://alice:hunter2@data.example/corpus.json?token=s3cret&api_key=k3y"
                },
                "options": {},
                "sampling": "sequential"
            }))
            .expect("decode a URL public dataset");
        let error = check_public_dataset(&public, &HostEnvironment::default())
            .expect_err("an offline URL public dataset is refused");
        let rendered = format!("{error} {error:?}");
        assert!(
            rendered.contains("data.example") && rendered.contains("cannot be acquired"),
            "the refusal must still name the source: {rendered}"
        );
        for secret in ["alice", "hunter2", "s3cret", "k3y"] {
            assert!(
                !rendered.contains(secret),
                "credential {secret:?} leaked into the offline refusal: {rendered}"
            );
        }
    }
}

/// Inspect authored inventory even for shapes that execution must refuse.
#[cfg(any(test, feature = "test-util"))]
#[expect(
    clippy::unwrap_used,
    reason = "test-util fixture: callers pass authored Config v2 sources that parse and resolve"
)]
pub fn authored_summary_for_test(source: &str) -> PreparationSummary {
    let partial = crate::resolve::config::render::parse_config_v2_partial_source(source).unwrap();
    let request = resolve_config_v2_partial(
        partial,
        |_| Ok(()),
        |plan, primary_model| {
            plan.prepare(
                &mut EmbedDetector::new(primary_model),
                crate::planning::planning_catalog()?,
            )
        },
    )
    .unwrap()
    .into_request();
    summarize(
        &request,
        None,
        None,
        &crate::hosted::TokenizerPolicy::AsAuthored,
    )
    .unwrap()
}

pub fn summarize(
    request: &RunRequestV2,
    replay_engine: Option<(ReplayEngine, EngineReason)>,
    corpus_block_tokens: Option<NonZeroU32>,
    tokenizer_policy: &crate::hosted::TokenizerPolicy,
) -> Result<PreparationSummary, EmbedError> {
    let cfg = &request.run.cfg;
    let family = resolved_family(workload_kind(cfg), replay_engine);
    let phases = cfg
        .phases
        .as_deref()
        .unwrap_or_default()
        .iter()
        .map(|phase| PhaseSummary {
            name: phase.common.name.clone(),
            role: match semantic_phase_role(
                &phase.common.name,
                phase.common.kind,
                phase.common.exclude_from_results,
            ) {
                aiperf_core::config::model::phase::PhaseRole::Warmup => PhaseRole::Warmup,
                aiperf_core::config::model::phase::PhaseRole::Profiling => PhaseRole::Profiling,
            },
            kind: phase_kind_name(&phase.kind).to_owned(),
        })
        .collect();
    let models = cfg
        .models
        .as_ref()
        .map(|models| {
            models
                .items
                .iter()
                .map(|item| ModelKey::new(item.name.as_str()))
                .collect()
        })
        .unwrap_or_default();
    let tokenizer = cfg
        .tokenizer
        .as_ref()
        .and_then(|tokenizer| tokenizer.name.clone())
        .or_else(|| {
            cfg.models
                .as_ref()
                .and_then(|models| models.items.first())
                .map(|model| {
                    if is_placeholder_model_name(&model.name) {
                        "builtin".to_owned()
                    } else {
                        model.name.clone()
                    }
                })
        })
        .unwrap_or_else(|| "builtin".to_owned());
    // The policy is a labelled substitution, never a silent one.
    let tokenizer = match tokenizer_policy {
        crate::hosted::TokenizerPolicy::AsAuthored => tokenizer,
        crate::hosted::TokenizerPolicy::OfflineBuiltin { encoding: _ } => {
            format!("{tokenizer} (OfflineBuiltin)")
        }
    };
    let requests = authored_request_population(cfg)?;
    let sessions = cfg
        .datasets
        .as_deref()
        .and_then(|datasets| datasets.first())
        .and_then(|dataset| match dataset {
            Dataset::Synthetic(synthetic) => synthetic.num_conversations,
            _ => None,
        })
        .map(u64::from)
        .unwrap_or(0);
    // Only authored scalar lengths are counts. A distribution or a trace whose
    // lengths are read at load time is not guessed; the lowering unit fills
    // these after it prepares the request population.
    let (prompt_tokens, requested_output_tokens) = match (
        requests,
        cfg.datasets
            .as_deref()
            .and_then(|datasets| datasets.first()),
    ) {
        (Some(requests), Some(Dataset::Synthetic(synthetic))) => (
            authored_scalar(&synthetic.prompts.isl).map_or(0, |isl| requests.saturating_mul(isl)),
            synthetic
                .prompts
                .osl
                .as_ref()
                .and_then(authored_scalar)
                .map_or(0, |osl| requests.saturating_mul(osl)),
        ),
        _ => (0, 0),
    };
    Ok(PreparationSummary {
        family,
        replay_engine,
        loop_replay: None,
        phases,
        sessions,
        requests,
        prompt_tokens,
        requested_output_tokens,
        prompt_identity: IdentityMix::default(),
        corpus_block_tokens,
        models,
        media_kinds: authored_media_kinds(cfg),
        cache_salted_requests: authored_cache_salted_requests(cfg, requests),
        hints: Default::default(),
        tokenizer,
        provenance: Provenance {
            aiperf_revision: option_env!("AIPERF_GIT_SHA")
                .unwrap_or("unknown")
                .to_owned(),
            dataset_revisions: Vec::new(),
            seed: request.run.random_seed.unwrap_or(0),
        },
        ignored_fields: Vec::new(),
    })
}

/// The media kinds the authored datasets declare. Encoder geometry and the
/// placeholder spans themselves are produced by the lowering unit; the kind
/// is authored, so the engine can be checked against it before a request
/// exists.
/// # Labelled limitation
///
/// The file/public image-bearing set names `h_cua_perf`; it is not derived
/// from loader metadata. `mmvu` is video and is refused before this inventory. The loader trait exposes only
/// `declares_hf_media()`, which conflates image, video and audio columns, so
/// using it here would label an audio corpus as `Image`. Consequence: a new
/// image-bearing format is not detected, and the media refusal would not fire for it,
/// until this list is updated. The synthetic side is authored
/// (`synthetic.images`) and does not drift.
pub fn authored_media_kinds(cfg: &BenchmarkConfig) -> Vec<MediaKind> {
    let mut has_image = false;
    for dataset in cfg.datasets.as_deref().unwrap_or_default() {
        has_image |= match dataset {
            Dataset::Synthetic(synthetic) => synthetic.images.is_some(),
            // The registry selects a loader by the normalized name, so an
            // authored `H_CUA_PERF` or `h-cua-perf` selects this loader and must
            // be inventoried the same way.
            Dataset::File(file) => file.format.as_deref().is_some_and(is_h_cua_perf_format),
            Dataset::Public(public) => is_h_cua_perf_format(&public.format),
            Dataset::AgentTasks(_) => false,
        };
    }
    let mut kinds = Vec::new();
    if has_image {
        kinds.push(MediaKind::Image);
    }
    kinds
}

/// The prepared requests that carry an authored cache-separation identity.
///
/// AIPerf's only authored per-request cache identity is the cache-bust marker
/// policy: a target other than `none` makes every scheduled request carry a
/// marker. The count is the authored finite request population; an
/// open-ended phase has no count until the lowering unit prepares its
/// schedule.
pub fn authored_cache_salted_requests(cfg: &BenchmarkConfig, requests: Option<u64>) -> u64 {
    if !authored_cache_bust(cfg) {
        return 0;
    }
    requests.unwrap_or(0)
}

pub fn authored_cache_bust(cfg: &BenchmarkConfig) -> bool {
    cfg.datasets
        .as_deref()
        .unwrap_or_default()
        .iter()
        .any(|dataset| {
            let cache_bust = match dataset {
                Dataset::Synthetic(synthetic) => synthetic.prompts.cache_bust.as_ref(),
                Dataset::File(file) => file.cache_bust.as_ref(),
                Dataset::Public(public) => public.cache_bust.as_ref(),
                Dataset::AgentTasks(_) => None,
            };
            cache_bust.is_some_and(|cache_bust| cache_bust.target != CacheBustTarget::None)
        })
}

/// An authored scalar length. A parametric distribution has no single count,
/// so it is `None` rather than a mean presented as a count.
pub fn authored_scalar(value: &aiperf_core::config::model::dataset::Distribution) -> Option<u64> {
    let value = value.value?;
    (value.is_finite() && value >= 0.0 && value.fract() == 0.0 && value <= u64::MAX as f64)
        .then_some(value as u64)
}

/// The authored request population, or `None` when any phase is open-ended.
pub fn authored_request_population(cfg: &BenchmarkConfig) -> Result<Option<u64>, EmbedError> {
    let Some(phases) = cfg.phases.as_deref().filter(|phases| !phases.is_empty()) else {
        return Ok(None);
    };
    let mut total = 0_u64;
    let mut bounded = true;
    for phase in phases {
        if let Some(requests) = phase.common.requests {
            total = total.checked_add(requests).ok_or_else(|| {
                unsupported(
                    "phases.requests",
                    "the sum of authored phase request counts exceeds u64::MAX",
                )
            })?;
        } else {
            bounded = false;
        }
    }
    Ok(bounded.then_some(total))
}

pub fn phase_kind_name(kind: &PhaseKind) -> &'static str {
    match kind {
        PhaseKind::Concurrency { .. } => "concurrency",
        PhaseKind::Poisson { .. } => "poisson",
        PhaseKind::Gamma { .. } => "gamma",
        PhaseKind::NeymanScott { .. } => "neyman_scott",
        PhaseKind::BartlettLewis { .. } => "bartlett_lewis",
        PhaseKind::Cox { .. } => "cox",
        PhaseKind::Constant { .. } => "constant",
        PhaseKind::UserCentric { .. } => "user_centric",
        PhaseKind::FixedSchedule { .. } => "fixed_schedule",
        PhaseKind::SourcePaced { .. } => "source_paced",
    }
}

// ---------- detector ----------

/// Fills only authored-or-static values. It never probes a served-model list,
/// selects a model, or resolves an endpoint over the network.
pub struct EmbedDetector {
    pub tokenizer_name: String,
}

impl EmbedDetector {
    fn new(primary_model: Option<String>) -> Self {
        let tokenizer_name = match primary_model {
            Some(model) if is_placeholder_model_name(&model) => "builtin".to_owned(),
            Some(model) => model,
            None => "builtin".to_owned(),
        };
        Self { tokenizer_name }
    }
}

impl CanonicalDetector for EmbedDetector {
    fn detect(&mut self, target: &DetectionTarget) -> anyhow::Result<DetectionResult> {
        let (value, detail): (DetectedValue, String) = match target {
            DetectionTarget::EndpointUrls => (
                DetectedValue::EndpointUrls(default_endpoint().urls),
                "static Config-v2 default endpoint; simulated preparation never dials it"
                    .to_owned(),
            ),
            DetectionTarget::TokenizerName => (
                DetectedValue::TokenizerName(Some(self.tokenizer_name.clone())),
                "derived from the authored primary model".to_owned(),
            ),
            DetectionTarget::Transport { url } => {
                let id = crate::planning::transport_for_url(url)?;
                (
                    DetectedValue::Transport(transport_from_id(id)?),
                    format!("endpoint URL scheme selects the {id} transport"),
                )
            }
            DetectionTarget::GpuTelemetryEnabled | DetectionTarget::ServerMetricsEnabled => (
                DetectedValue::Enabled(false),
                "a simulated run collects no host telemetry".to_owned(),
            ),
            DetectionTarget::PhaseKind { .. } => (
                DetectedValue::PhaseKind(PhaseKind::Concurrency { concurrency: 1 }),
                "default concurrency phase".to_owned(),
            ),
        };
        Ok(DetectionResult { value, detail })
    }

    fn launching_command(&mut self) -> String {
        String::new()
    }
}

pub fn transport_from_id(id: &str) -> anyhow::Result<Transport> {
    match id {
        "http" => Ok(Transport::Http),
        "grpc" => Ok(Transport::Grpc),
        "websocket" => Ok(Transport::Websocket(Default::default())),
        other => anyhow::bail!(
            "the endpoint URL scheme selects the {other:?} transport, which has no \
             URL-derived default configuration; author benchmark.transport.type: {other} \
             explicitly"
        ),
    }
}

// ---------- errors ----------

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct PreparationMessage(String);

pub fn preparatory_error(message: String) -> BoxError {
    Box::new(PreparationMessage(message))
}

pub fn authoring(error: anyhow::Error) -> EmbedError {
    EmbedError::Authoring(preparatory_error(format!("{error:#}")))
}

pub fn acquisition_error(message: String) -> EmbedError {
    EmbedError::Dataset(preparatory_error(message))
}
