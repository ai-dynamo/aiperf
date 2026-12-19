// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Builders that turn an authored synthetic, file or public dataset spec into a
//! composed dataset through the dataset-format registry.

use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::rng::RuntimeRandomGenerator;
use anyhow::{Context, Result, anyhow, bail, ensure};
use std::sync::Arc;
use {
    crate::dataset::Dataset, crate::dataset::DatasetSource, crate::dataset::LoadConfig,
    crate::dataset::PrefetchMediaResolver, crate::dataset::model::ModelId,
};
use {
    crate::dataset::loaders::compose::ComposeConfig,
    crate::dataset::loaders::compose::MAX_CONVERSATIONS_KEY,
    crate::dataset::loaders::compose::ModelSelector,
    crate::dataset::loaders::compose::ModelSelectorFactory,
    crate::dataset::loaders::compose::RandomModelSelectorFactory,
    crate::dataset::loaders::compose::RoundRobinModelSelectorFactory,
    crate::dataset::loaders::compose::TracePromptStoragePolicy,
};
use {
    crate::dataset::synthesis::CorpusPromptGeneratorFactory,
    crate::dataset::synthesis::PromptGeneratorFactory,
    crate::dataset::synthesis::TraceSynthesisConfig,
    crate::dataset::synthesis::prompt_budget::CacheBustMarkerOverhead,
};
use {
    crate::dataset::synthesis::generator::SourceImageSampling,
    crate::dataset::synthesis::generator::SyntheticAudioConfig,
    crate::dataset::synthesis::generator::SyntheticAudioFormat,
    crate::dataset::synthesis::generator::SyntheticDatasetConfig,
    crate::dataset::synthesis::generator::SyntheticImageConfig,
    crate::dataset::synthesis::generator::SyntheticImageFormat,
    crate::dataset::synthesis::generator::SyntheticImageSource,
    crate::dataset::synthesis::generator::SyntheticMediaGeneratorFactory,
    crate::dataset::synthesis::generator::SyntheticPrefixConfig,
    crate::dataset::synthesis::generator::SyntheticPromptConfig,
    crate::dataset::synthesis::generator::SyntheticRankingsConfig,
    crate::dataset::synthesis::generator::SyntheticVideoAudioConfig,
    crate::dataset::synthesis::generator::SyntheticVideoConfig,
    crate::dataset::synthesis::generator::SyntheticVideoFormat,
    crate::dataset::synthesis::generator::SyntheticVideoPattern,
};
use {
    crate::input::dataset_input::DistributionSpec, crate::input::dataset_input::FileDatasetSpec,
    crate::input::dataset_input::PromptSelectionSpec,
    crate::input::dataset_input::PublicDatasetSourceSpec,
    crate::input::dataset_input::PublicDatasetSpec,
    crate::input::dataset_input::SequenceDistributionEntrySpec,
    crate::input::dataset_input::SourceImageSamplingSpec,
    crate::input::dataset_input::SyntheticAudioFormatSpec,
    crate::input::dataset_input::SyntheticAudioSpec,
    crate::input::dataset_input::SyntheticDatasetSpec,
    crate::input::dataset_input::SyntheticImageFormatSpec,
    crate::input::dataset_input::SyntheticImageSpec,
    crate::input::dataset_input::SyntheticPrefixPromptsSpec,
    crate::input::dataset_input::SyntheticPromptsSpec,
    crate::input::dataset_input::SyntheticVideoFormatSpec,
    crate::input::dataset_input::SyntheticVideoPatternSpec,
    crate::input::dataset_input::SyntheticVideoSpec,
    crate::input::dataset_input::TraceSynthesisSpec,
};
use {
    aiperf_core::protocol::protocol_dto::ModelSelectionStrategy,
    aiperf_core::protocol::protocol_dto::ModelsSpec,
};
use {
    aiperf_core::rng::ConfiguredRandomGenerator, aiperf_core::rng::EmpiricalPoint,
    aiperf_core::rng::PeakEntry, aiperf_core::rng::RngRoot, aiperf_core::rng::SamplingDistribution,
    aiperf_core::rng::SequenceLengthDistribution, aiperf_core::rng::SequenceLengthPair,
};

/// Caller-owned inputs for the original synthetic dataset builder.
pub struct SyntheticDatasetBuildContext<'a> {
    pub cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    pub dataset_formats: &'a crate::dataset::loaders::LoaderRegistry,
    pub models: &'a ModelsSpec,
    pub rng_root: RngRoot,
    pub tokenizer: &'a dyn TextTokenizer,
    pub rankings: bool,
    pub media_generator_factory: Arc<dyn SyntheticMediaGeneratorFactory>,
    pub prompt_budget: crate::dataset::synthesis::prompt_budget::PromptBudget,
    pub requires_raw_token_ids: bool,
    pub token_context_policy: aiperf_core::endpoints::TokenContextPolicy,
    /// Opt-in product-path phase timing; `None` on every measured run.
    pub load_timing: Option<&'a crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
}

pub struct FileDatasetBuildContext<'a> {
    pub dataset_formats: &'a crate::dataset::loaders::LoaderRegistry,
    pub models: &'a ModelsSpec,
    pub run_rng_root: RngRoot,
    pub tokenizer: &'a dyn TextTokenizer,
    pub trace_prompt_storage: Arc<dyn TracePromptStoragePolicy>,
    /// Render trace message wires inline at composition time (single stored
    /// copy of prompt bytes), set when the run's endpoint has a shape lowerer.
    pub inline_message_lowerer: Option<Arc<dyn aiperf_core::endpoints::TurnMessageLowerer>>,
    /// Optional media policy installed after native prefetch selection.
    pub media_resolver: Option<Arc<dyn crate::dataset::MediaResolver>>,
    pub requires_raw_token_ids: bool,
    pub requires_inline_media: bool,
    pub token_context_policy: aiperf_core::endpoints::TokenContextPolicy,
    pub consumes_system_message: bool,
    /// Endpoint-level extra request fields visible to the selected loader,
    /// including Baseten's per-turn collision guard.
    pub endpoint_extra: Option<&'a serde_json::Map<String, serde_json::Value>>,
    /// Trace rows outside this window are dropped before sessions are grouped.
    pub trace_window: crate::dataset::TraceWindow,
    /// Opt-in product-path phase timing; `None` on every measured run.
    pub load_timing: Option<&'a crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
}

pub async fn build_synthetic_dataset(
    spec: &SyntheticDatasetSpec,
    context: SyntheticDatasetBuildContext<'_>,
) -> Result<Dataset> {
    let SyntheticDatasetBuildContext {
        cancellation,
        dataset_formats,
        models,
        rng_root,
        tokenizer,
        rankings,
        media_generator_factory,
        prompt_budget,
        requires_raw_token_ids,
        token_context_policy,
        load_timing,
    } = context;
    let mut compose = compose_config(models, rng_root)?;
    compose.cancellation = cancellation;
    compose.prompt_budget = prompt_budget;
    compose.check_cancellation()?;
    tracing::debug!(entries = spec.entries, "Building synthetic dataset");
    compose.verbatim_system_prompt = spec.system_prompt.clone();
    compose.media_generator_factory = media_generator_factory;
    compose.requires_raw_token_ids = requires_raw_token_ids;
    compose.token_context_policy = token_context_policy;
    match token_context_policy {
        aiperf_core::endpoints::TokenContextPolicy::Independent => {
            compose.default_context_mode =
                crate::dataset::model::ConversationContextMode::MessageArrayWithResponses;
        }
        aiperf_core::endpoints::TokenContextPolicy::CumulativeCaptured => {
            compose.default_context_mode =
                crate::dataset::model::ConversationContextMode::DeltasWithoutResponses;
        }
        aiperf_core::endpoints::TokenContextPolicy::None => {}
    }
    // Precedence lives in `ComposeConfig::resolve_context_mode`, not in the
    // order of these assignments.
    compose.authored_context_mode = spec.context_mode;
    compose.prompt_generator = synthetic_prompt_generator(spec.prompts.as_ref())?;
    if let Some(prompts) = &spec.prompts {
        compose.output_length_distribution = prompts
            .osl
            .as_ref()
            .map(distribution)
            .transpose()?
            .filter(|value| value.expected_value() > 0.0);
        compose.sequence_length_distribution = prompts
            .sequence_distribution
            .as_deref()
            .map(sequence_length_distribution)
            .transpose()?;
        if let Some(authored_ratio) = prompts.random_range_ratio {
            ensure!(
                prompts.sequence_distribution.is_none(),
                "random_range_ratio cannot be combined with sequence_distribution"
            );
            let input_mean = fixed_range_mean(
                prompts.isl.as_ref(),
                "random_range_ratio requires an explicitly authored fixed ISL",
            )?;
            let output_mean = fixed_range_mean(
                prompts.osl.as_ref(),
                "random_range_ratio requires an explicitly authored fixed OSL",
            )?;
            let special_tokens = i64::try_from(tokenizer.num_special_tokens_to_add())?;
            let policy = crate::dataset::synthesis::random_range::RandomRangePlan::new(
                prompts.random_corpus_style,
                input_mean,
                output_mean,
                crate::dataset::synthesis::random_range::RandomRangeRatio::from_input(
                    authored_ratio,
                    prompts.random_corpus_style,
                )?,
                special_tokens,
            )?;
            policy.validate_minimum_input(
                spec.prefix_prompts
                    .as_ref()
                    .and_then(|prefixes| prefixes.length)
                    .unwrap_or(0),
            )?;
            // The oracle preseeds the reference stream only for the RANDOM
            // corpus (composer/synthetic.py); every other corpus
            // live-draws each turn on the derived
            // `models.range_ratio.distribution` PCG64 stream
            // (common/models/sequence_distribution.py).
            if prompts.corpus.as_deref() == Some("random") {
                let vocab_size = tokenizer
                    .vocab_size()
                    .filter(|size| *size > 0)
                    .ok_or_else(|| anyhow!("random_range_ratio requires a tokenizer vocabulary"))?;
                let seed = rng_root
                    .seed()
                    .unwrap_or_else(|| rng_root.derive_seed_or_entropy("dataset.random_range"));
                let seeded = policy.preseed(
                    spec.entries,
                    seed,
                    vocab_size,
                    compose.cancellation.as_ref(),
                )?;
                compose.prompt_generator = Arc::new(
                    CorpusPromptGeneratorFactory::random_reference_plan(seeded.clone()),
                );
                compose.random_range_plan = Some(
                    crate::dataset::synthesis::random_range::RandomRangeDraws::Preseeded(seeded),
                );
            } else {
                compose.random_range_plan =
                    Some(crate::dataset::synthesis::random_range::RandomRangeDraws::Live(policy));
            }
            compose.sequence_length_distribution = None;
        }
    }
    let mut synthetic = synthetic_config(spec)?;
    if spec
        .prompts
        .as_ref()
        .is_some_and(|prompts| prompts.random_range_ratio.is_none())
        && let Some(prompts) = synthetic.prompts.as_mut()
    {
        prompts.input_token_subtraction = tokenizer.num_special_tokens_to_add();
    }
    budget_cache_bust_marker(spec, tokenizer, &mut compose.prompt_budget, &mut synthetic)?;
    compose.synthetic_config = Some(synthetic);
    let mut load = LoadConfig::new(DatasetSource::Inline(if rankings {
        serde_json::json!({"__aiperf_synthetic_rankings": true})
    } else {
        serde_json::json!({"__aiperf_synthetic": true})
    }));
    load.sampling_strategy = Some(spec.sampling.clone());
    let (dataset, _selected_format) = dataset_formats
        .build_dataset_with_format_timed(
            Some(if rankings {
                "synthetic_rankings"
            } else {
                "synthetic"
            }),
            &load,
            &compose,
            tokenizer,
            load_timing,
        )
        .await?;
    tokenizer.warm_encode_path();
    Ok(dataset.with_token_context_policy(token_context_policy))
}

pub fn fixed_range_mean(spec: Option<&DistributionSpec>, missing: &str) -> Result<i64> {
    let value = match spec.ok_or_else(|| anyhow!(missing.to_string()))? {
        DistributionSpec::Fixed(value) => value.value,
        DistributionSpec::Normal(value) if value.stddev == 0.0 => value.mean,
        DistributionSpec::Normal(_) => {
            bail!("random_range_ratio cannot be combined with non-zero sequence stddev")
        }
        _ => bail!("random_range_ratio requires fixed ISL and OSL distributions"),
    };
    ensure!(
        value.is_finite() && value >= 0.0 && value <= i64::MAX as f64,
        "random_range_ratio mean must be finite, non-negative, and representable"
    );
    Ok(value as i64)
}

pub fn prompt_generator_factory(corpus: &str) -> Result<Arc<dyn PromptGeneratorFactory>> {
    let factory: Arc<dyn PromptGeneratorFactory> = match corpus {
        "sonnet" => Arc::new(CorpusPromptGeneratorFactory::sonnet()),
        "coding" => Arc::new(CorpusPromptGeneratorFactory::coding()),
        "random" => Arc::new(CorpusPromptGeneratorFactory::random()),
        other => bail!("unknown prompt corpus {other:?}; expected sonnet, coding, or random"),
    };
    Ok(factory)
}

pub fn synthetic_prompt_generator(
    prompts: Option<&SyntheticPromptsSpec>,
) -> Result<Arc<dyn PromptGeneratorFactory>> {
    match prompts.and_then(|prompts| prompts.corpus.as_deref()) {
        Some("random") => Ok(Arc::new(CorpusPromptGeneratorFactory::random_with_style(
            prompts.map_or(
                aiperf_core::config::model::random_range::RandomCorpusStyle::default(),
                |prompts| prompts.random_corpus_style,
            ),
        ))),
        corpus => prompt_generator_factory(corpus.unwrap_or("sonnet")),
    }
}

pub fn authored_prompt_generator(
    prompts: Option<&PromptSelectionSpec>,
) -> Result<Option<Arc<dyn PromptGeneratorFactory>>> {
    prompts
        .and_then(|prompts| prompts.corpus.as_deref())
        .map(prompt_generator_factory)
        .transpose()
}

pub fn compose_config(models: &ModelsSpec, rng_root: RngRoot) -> Result<ComposeConfig> {
    let mut compose = ComposeConfig::new(models.items[0].name.clone(), rng_root);
    compose.models = models
        .items
        .iter()
        .map(|item| ModelId::from(item.name.as_str()))
        .collect();
    compose.model_selector = model_selector(models, rng_root)?;
    Ok(compose)
}

/// Warn when Baseten-only replay fields are set on another selected loader.
///
/// Matches the pinned oracle's `_warn_ignored_baseten_only_fields`: once per
/// incompatible selected loader, after structural detection has identified it.
/// The options are ignored by that loader; this is not a hard refusal.
fn warn_ignored_baseten_only_replay_options(load: &LoadConfig, selected_format: &str) {
    if selected_format == "baseten_trace" {
        return;
    }
    let ignored: Vec<&str> = [
        "trace_session_sample_ratio",
        "replay_speedup",
        "max_idle_gap_cap_seconds",
        "open_loop_replay",
        "open_loop_strict",
        "omit_kv_hints",
        "force_min_tokens",
    ]
    .into_iter()
    .filter(|key| load.options.get(*key).is_some_and(|value| !value.is_null()))
    .collect();
    if ignored.is_empty() {
        return;
    }
    tracing::warn!(
        "Dataset '{}' resolved to {selected_format}, which ignores the baseten_trace-only replay option(s): {}.",
        load.source.redacted_label(),
        ignored.join(", ")
    );
}

/// Accept existing authored-file reuse and the single-turn think-time no-op
/// without admitting trace transformations that these loaders cannot apply.
fn is_authored_synthesis_noop(format: &str, spec: &TraceSynthesisSpec) -> bool {
    let wrap_only = matches!(format, "single_turn" | "multi_turn" | "random_pool")
        && spec.allow_dataset_wrap == Some(true)
        && (!spec.use_think_time_only || format == "single_turn");
    let think_time_only =
        format == "single_turn" && spec.use_think_time_only && spec.allow_dataset_wrap.is_none();
    (wrap_only || think_time_only)
        && spec.corpus.is_none()
        && spec.speedup_ratio == 1.0
        && spec.prefix_len_multiplier == 1.0
        && spec.prefix_root_multiplier == 1
        && spec.prompt_len_multiplier == 1.0
        && spec.output_len_multiplier == 1.0
        && spec.max_isl.is_none()
        && spec.max_osl.is_none()
        && spec.max_context_length.is_none()
        && spec.idle_gap_cap_seconds.is_none()
        && spec
            .trajectory_start_min_ratio
            .is_none_or(|ratio| ratio == 0.0)
        && spec
            .trajectory_start_max_ratio
            .is_none_or(|ratio| ratio == 0.0)
        && spec.t_star_random_seed == 0
        && spec.dataset_sampling_strategy.is_none()
        && spec.cache_bust_target.is_none()
}

/// Build a file dataset, discarding the loader's selected format.
///
/// A convenience over [`build_file_dataset_with_format`] for callers that do not
/// need the detected format. Gated with this crate's fixture surface: its only
/// callers are downstream tests, and a dependency's `#[cfg(test)]` items are not
/// visible outside its own test build, so `test-support` is what makes it
/// reachable. Production builds never see it.
#[cfg(any(test, feature = "test-util"))]
pub async fn build_file_dataset(
    spec: &FileDatasetSpec,
    context: FileDatasetBuildContext<'_>,
) -> Result<Dataset> {
    build_file_dataset_with_format(spec, context)
        .await
        .map(|(dataset, _)| dataset)
}

/// Carry the loader's selected format alongside the built dataset without
/// reopening an auto-detected source after loading it.
pub async fn build_file_dataset_with_format(
    spec: &FileDatasetSpec,
    context: FileDatasetBuildContext<'_>,
) -> Result<(Dataset, String)> {
    let FileDatasetBuildContext {
        endpoint_extra,
        dataset_formats,
        models,
        run_rng_root,
        tokenizer,
        trace_prompt_storage,
        inline_message_lowerer,
        media_resolver,
        requires_raw_token_ids,
        requires_inline_media,
        token_context_policy,
        consumes_system_message,
        trace_window,
        load_timing,
    } = context;
    ensure!(
        spec.path.is_some() ^ spec.records.is_some(),
        "file dataset requires exactly one of path or records"
    );
    let rng_root = spec
        .random_seed
        .map(|seed| RngRoot::new(Some(seed)))
        .unwrap_or(run_rng_root);
    let mut compose = compose_config(models, rng_root)?;
    compose.verbatim_system_prompt = spec.system_prompt.clone();
    compose.inline_message_lowerer = inline_message_lowerer;
    compose.requires_raw_token_ids = requires_raw_token_ids;
    compose.token_context_policy = token_context_policy;
    match token_context_policy {
        aiperf_core::endpoints::TokenContextPolicy::Independent => {
            compose.default_context_mode =
                crate::dataset::model::ConversationContextMode::MessageArrayWithResponses;
        }
        aiperf_core::endpoints::TokenContextPolicy::CumulativeCaptured => {
            compose.default_context_mode =
                crate::dataset::model::ConversationContextMode::DeltasWithoutResponses;
        }
        aiperf_core::endpoints::TokenContextPolicy::None => {}
    }
    compose.authored_context_mode = spec.context_mode;
    compose.hoist_leading_system_message = consumes_system_message;
    compose.output_length_distribution = spec.osl.as_ref().map(distribution).transpose()?;
    let mut format_options = spec.options.clone();
    if let Some(block_size) = spec.block_size {
        format_options
            .entry("block_size".to_owned())
            .or_insert_with(|| serde_json::Value::from(block_size));
    }
    compose.format_options = format_options;
    compose.trace_prompt_storage = trace_prompt_storage;
    // A caller-owned resolver is the hosted boundary: it never performs I/O, so
    // a loader that reads media itself would bypass it. Remember the fact before
    // the resolver moves into the composition.
    let hosted_media_boundary = media_resolver.is_some();
    if !hosted_media_boundary && (spec.prefetch_media_urls || requires_inline_media) {
        // Fetch remote image URLs once, now, before any credits are issued.
        // Endpoints whose descriptor requires inline media always take this
        // path (the oracle gates the same conversion on
        // endpoint_meta.requires_inline_media); prefetch_media_urls remains
        // the opt-in for every other endpoint.
        //
        // Skip it entirely when the caller owns the resolver: it replaces this
        // one two lines later, and constructing the native resolver starts its
        // worker thread and HTTP client for nothing.
        compose.media_resolver = Arc::new(PrefetchMediaResolver::new());
    }
    // A caller-owned resolver is the hosted boundary: it never performs I/O, so
    // a loader that reads media itself would bypass it. Remember the fact before
    // the resolver moves into the composition.
    let hosted_media_boundary = media_resolver.is_some();
    if let Some(resolver) = media_resolver {
        // A caller-owned hosted policy wins over every native resolver choice.
        compose.media_resolver = resolver;
    }
    if let Some(generator) = authored_prompt_generator(spec.prompts.as_ref())? {
        compose.prompt_generator = generator;
    }
    let source = match (&spec.path, &spec.records) {
        // Remote references are materialized by the input adapter before this
        // builder runs. Every loader below sees one local path.
        (Some(path), None) => DatasetSource::Path(path.clone()),
        // Exact per-row byte carriage: the authored records text reaches the
        // format's typed row decode unmodified, so numeric-domain refusals
        // stay honest instead of rounding through `f64` first.
        (None, Some(records)) => crate::input::graph_input::recorded_inline_source(records),
        _ => bail!("a file dataset requires exactly one of path or records"),
    };
    // File `entries` is never a source-row cap: the oracle's `FileDataset.entries`
    // only sizes random-pool composition (`dataset/composer/custom.py`),
    // and fixed-schedule phases replay the whole trace whatever `--request-count`
    // backfilled into it (`timing/phase/runner.py`).
    let mut load = LoadConfig::new(source).with_trace_window(trace_window);
    load.endpoint_extra = endpoint_extra
        .map(|extra| extra.keys().cloned().collect())
        .unwrap_or_default();
    load.sampling_strategy = Some(spec.sampling.clone());
    let mut options = spec.options.clone();
    if let Some(block_size) = spec.block_size {
        options
            .entry("block_size".to_owned())
            .or_insert_with(|| serde_json::Value::from(block_size));
    }
    load.options = options;
    if let Some(synthesis) = &spec.synthesis {
        load.max_input_tokens = synthesis.max_isl;
        load.max_output_tokens = synthesis.max_osl;
    }
    // An empty format means `--custom-dataset-type` was not supplied; defer to
    // structural auto-detection. A non-empty
    // format is an explicit, honored loader selection.
    let explicit_format = (!spec.format.is_empty()).then_some(spec.format.as_str());
    load.validate()?;
    let formats = dataset_formats;
    let selected = {
        let _detect = load_timing.map(|timing| timing.span("detect_format"));
        match explicit_format {
            Some(name) => formats.get(name)?,
            None => {
                let source_label = load.source.redacted_label();
                // An omitted format requires probing the source; a probe failure or
                // an ambiguity must name the explicit-format remedy.
                //
                // The probe error is attached as the `source` rather than flattened
                // into the message: `DatasetError::Io`'s `Display` is the class label
                // only and the underlying `io::Error` is its `source()`,
                // so rendering it inline here printed a bare "dataset I/O error" and
                // dropped the decoder framing a corrupt `.gz` corpus fails with. The
                // CLI walks `Error::chain()` (`error_report.rs`), so the cause reaches
                // the user only if it stays in the chain.
                let probe = formats.probe(&load.source).with_context(|| {
                    format!(
                        "cannot auto-detect the dataset format of {source_label}: the \
                         source could not be probed; the source must be readable, or \
                         specify the dataset format explicitly \
                         (--custom-dataset-type or the Config `format:` field)"
                    )
                })?;
                formats.detect(&probe, &source_label)?
            }
        }
    };
    if let Some(synthesis) = &spec.synthesis {
        ensure!(
            synthesis.allow_dataset_wrap != Some(false)
                || !matches!(
                    selected.name.as_str(),
                    "single_turn" | "multi_turn" | "random_pool"
                ),
            "--no-allow-dataset-wrap (synthesis.allow_dataset_wrap=false) is not supported \
             with {}: authored dataset conversations may be reused. Remove the flag or \
             use a trace replay format that supports disabling reuse.",
            selected.name
        );
        // baseten_trace replays recorded prompts verbatim over a distinct
        // composer, so it rejects the fields that would desync the forwarded
        // hash_ids KV hints and keeps output-length synthesis plus the
        // isl/osl caps. Mirrors baseten_trace.py's own rejection check, which
        // only guards speedup_ratio and the three prefix/prompt multipliers.
        if selected.name == "baseten_trace" {
            ensure!(
                synthesis.speedup_ratio == 1.0
                    && synthesis.prefix_len_multiplier == 1.0
                    && synthesis.prefix_root_multiplier == 1
                    && synthesis.prompt_len_multiplier == 1.0,
                "trace synthesis is not supported by the baseten_trace loader \
                 beyond output_len_multiplier and max_isl/max_osl: it replays \
                 recorded prompts verbatim, so hash-reshaping synthesis cannot \
                 change the sent prompt and would desync the forwarded hash_ids \
                 KV hints"
            );
            compose.max_output_tokens = synthesis.max_osl;
            // `output_len_multiplier` is the one structural transform the
            // oracle keeps for this loader: `_has_meaningful_synthesis`
            // counts it, and `_synthesis_exclude_fields` leaves
            // `output_length` in the synthesized dict while excluding
            // `hash_ids`. The composer applies it to the recorded output
            // length; every other multiplier is the identity here.
            if synthesis.output_len_multiplier != 1.0 {
                compose.trace_synthesis = Some(TraceSynthesisConfig {
                    output_len_multiplier: synthesis.output_len_multiplier,
                    max_osl: synthesis.max_osl,
                    ..TraceSynthesisConfig::default()
                });
            }
        } else {
            let supports_synthesis =
                aiperf_core::config::model::dataset::is_h_cua_perf_format(&selected.name)
                    || matches!(
                        selected.name.as_str(),
                        "mooncake_trace"
                            | "mooncake_hf"
                            | "bailian_trace"
                            | "burst_gpt_trace"
                            | "sagemaker_data_capture"
                    );
            ensure!(
                supports_synthesis || is_authored_synthesis_noop(&selected.name, synthesis),
                "trace synthesis is not supported by file format {:?}",
                selected.name
            );
            if supports_synthesis {
                let block_size = spec
                    .options
                    .get("block_size")
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|value| usize::try_from(value).ok())
                    .or(spec.block_size)
                    .unwrap_or_else(|| {
                        if selected.name == "bailian_trace" {
                            16
                        } else {
                            512
                        }
                    });
                let native_synthesis = TraceSynthesisConfig {
                    speedup_ratio: synthesis.speedup_ratio,
                    prefix_len_multiplier: synthesis.prefix_len_multiplier,
                    prefix_root_multiplier: synthesis.prefix_root_multiplier,
                    prompt_len_multiplier: synthesis.prompt_len_multiplier,
                    output_len_multiplier: synthesis.output_len_multiplier,
                    max_isl: synthesis.max_isl,
                    max_osl: synthesis.max_osl,
                    block_size,
                };
                native_synthesis.validate()?;
                compose.max_output_tokens = synthesis.max_osl;
                compose.trace_synthesis = Some(native_synthesis);
            } else if synthesis.use_think_time_only {
                tracing::warn!(
                    format = selected.name,
                    "use_think_time_only has no effect on a linear single-turn dataset"
                );
            }
        }
    }
    warn_ignored_baseten_only_replay_options(&load, &selected.name);
    if selected.name == "random_pool" {
        compose.format_options.insert(
            "num_conversations".into(),
            serde_json::json!(
                spec.entries
                    .unwrap_or(crate::dataset::loaders::random_pool::DEFAULT_NUM_CONVERSATIONS)
            ),
        );
    }
    // A hosted caller cannot serve a format that owns its media reads or whose
    // media the simulated request cannot carry. Refuse by the *selected* name:
    // an omitted `format` is structurally auto-detected, and a document that
    // never spelled `hf_asr` can still select it.
    if hosted_media_boundary
        && let Some(refusal) = crate::hosted::selected_format_media_refusal(selected.name.as_str())
    {
        return Err(refusal.into());
    }
    let (dataset, format) = formats
        .build_dataset_with_format_timed(
            Some(&selected.name),
            &load,
            &compose,
            tokenizer,
            load_timing,
        )
        .await?;
    // Start the tokenizer's one-time encode-path preparation after the build,
    // so this build's interval never pays it; the next build reuses it.
    tokenizer.warm_encode_path();
    Ok((
        dataset.with_token_context_policy(token_context_policy),
        format,
    ))
}

#[allow(clippy::too_many_arguments)]
pub async fn build_public_dataset(
    dataset_formats: &crate::dataset::loaders::LoaderRegistry,
    spec: &PublicDatasetSpec,
    models: &ModelsSpec,
    rng_root: RngRoot,
    tokenizer: &dyn TextTokenizer,
    requires_raw_token_ids: bool,
    requires_inline_media: bool,
    token_context_policy: aiperf_core::endpoints::TokenContextPolicy,
    consumes_system_message: bool,
    profiling_request_cap: Option<u64>,
    load_timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
    media_resolver: Option<Arc<dyn crate::dataset::MediaResolver>>,
    acquisition: &crate::dataset::loader::AcquisitionPolicy,
) -> Result<Dataset> {
    ensure!(
        !spec.name.trim().is_empty(),
        "public dataset name cannot be empty"
    );
    ensure!(
        !spec.format.trim().is_empty(),
        "public dataset format cannot be empty"
    );
    let options = effective_public_dataset_options(spec, profiling_request_cap);
    let max_rows = public_dataset_max_rows(spec, &options);
    let source = match &spec.source {
        PublicDatasetSourceSpec::Url { url } => {
            ensure!(!url.trim().is_empty(), "public dataset URL cannot be empty");
            DatasetSource::Url(url.clone())
        }
        PublicDatasetSourceSpec::HuggingFace {
            dataset,
            subset,
            split,
            revision,
        } => DatasetSource::HuggingFace {
            dataset: dataset.clone(),
            config: subset.clone(),
            split: split.clone(),
            max_rows,
            revision: revision.clone(),
        },
        PublicDatasetSourceSpec::HuggingFaceFile { .. } => bail!(
            "public dataset {:?} downloads a single Hugging Face file, which only the authored \
             graph formats (dag_jsonl, conditional_graph) read; format {:?} cannot",
            spec.name,
            spec.format
        ),
    };
    let mut compose = compose_config(models, rng_root)?;
    compose.verbatim_system_prompt = spec.system_prompt.clone();
    compose.requires_raw_token_ids = requires_raw_token_ids;
    compose.token_context_policy = token_context_policy;
    match token_context_policy {
        aiperf_core::endpoints::TokenContextPolicy::Independent => {
            compose.default_context_mode =
                crate::dataset::model::ConversationContextMode::MessageArrayWithResponses;
        }
        aiperf_core::endpoints::TokenContextPolicy::CumulativeCaptured => {
            compose.default_context_mode =
                crate::dataset::model::ConversationContextMode::DeltasWithoutResponses;
        }
        aiperf_core::endpoints::TokenContextPolicy::None => {}
    }
    compose.authored_context_mode = spec.context_mode;
    compose.output_length_distribution = spec.osl.as_ref().map(distribution).transpose()?;
    compose.hoist_leading_system_message = consumes_system_message;
    compose.format_options = options.clone();
    // The shortfall diagnostic names the registered format and is gated on the
    // effective row bound. `build_public_dataset` is the one place that knows
    // both: `spec.format` is the registered loader id, and `max_rows` is the
    // bound the registry applies when the loader truncates before composing. A
    // generic `--hf-dataset` load is bounded at `entries` through `max_rows`
    // without ever receiving a `max_conversations` option, so the row bound is
    // what lets its composers report a corpus their own dropped rows made short.
    //
    // Whether the bound *truncated* is decided per build, not per loader: a
    // capped load the registry dispatches to the streaming conversation loop
    // drains past the cap, so its composer normally sees the whole split and a
    // shortfall there is source exhaustion. The exception is the runtime
    // fallback below: when the Viewer walk fails, the artifact batch IS bounded
    // and the loader records that on the shared cell, so a shortfall from that
    // batch reports the cap as the cause.
    //
    // The bound is only a *row cap* when the registry truncates the loaded rows
    // with it. A loader whose composer owns the bound (`exgentic` v1) is handed
    // the whole source, so `max_rows` never limited it: reporting it would tell
    // the author to raise a knob that cannot add rows, and the composer's
    // shortfall there is source exhaustion instead.
    // The registry is the authority on which loader a name selects: it
    // lowercases and folds `-` to `_` (no trimming), so the authored spelling
    // is not the selected format. Every hosted decision below keys on the canonical name.
    let format_registration = dataset_formats.get(&spec.format)?;
    let canonical_format = format_registration.name.as_str();
    compose.dataset_format = Some(spec.format.clone());
    // A caller-owned resolver is the hosted boundary: it never performs I/O, so
    // a loader that reads media itself would bypass it. Remember the fact before
    // the resolver moves into the composition.
    let hosted_media_boundary = media_resolver.is_some();
    if !hosted_media_boundary && (spec.prefetch_media_urls || requires_inline_media) {
        // Fetch remote image URLs once, now, before any credits are issued.
        // Endpoints whose descriptor requires inline media always take this
        // path (the oracle gates the same conversion on
        // endpoint_meta.requires_inline_media); prefetch_media_urls remains
        // the opt-in for every other endpoint.
        //
        // Skip it entirely when the caller owns the resolver: it replaces this
        // one two lines later, and constructing the native resolver starts its
        // worker thread and HTTP client for nothing.
        compose.media_resolver = Arc::new(PrefetchMediaResolver::new());
    }
    // A caller-owned resolver is the hosted boundary: it never performs I/O, so
    // a loader that reads media itself would bypass it. Remember the fact before
    // the resolver moves into the composition.
    let hosted_media_boundary = media_resolver.is_some();
    if let Some(resolver) = media_resolver {
        // A caller-owned hosted policy wins over every native resolver choice.
        compose.media_resolver = resolver;
    }
    if let Some(generator) = authored_prompt_generator(spec.prompts.as_ref())? {
        compose.prompt_generator = generator;
    }
    let mut load = LoadConfig::new(source);
    load.max_rows = max_rows;
    load.explicit_entries = explicit_public_dataset_entries(spec);
    load.sampling_strategy = Some(spec.sampling.clone());
    load.options = options;
    load.hf_route = aiperf_core::config::model::dataset::hf_route_from_env()
        .map_err(|error| anyhow!(error.to_string()))?;
    load.apply_acquisition(acquisition);
    // The shortfall diagnostic must name the *runtime* cause, not the loader's
    // static policy. The registry dispatches a capped public load to the
    // streaming conversation loop (which never truncates) before any
    // truncation, so on that path `examined` is the whole split and a shortfall
    // can only be source exhaustion. Mirror the registry's dispatch decision
    // here, including the loader's own media declaration, which its windowed
    // route predicate reads.
    load.hf_format_declares_media = format_registration.loader.declares_hf_media();
    let streams_past_row_cap = max_rows.is_some()
        && !format_registration.loader.session_planned()
        && format_registration.loader.supports_windowed_load(&load);
    let row_cap_bounded_source = format_registration
        .loader
        .row_cap_bounds_composed_rows(max_rows)
        && !streams_past_row_cap;
    // The requested count stays visible on the streaming path: without it the
    // diagnostic falls silent instead of reporting exhaustion.
    compose.public_row_bound = max_rows.filter(|_| row_cap_bounded_source || streams_past_row_cap);
    compose.row_cap_bounded_source = row_cap_bounded_source;
    // Either a streaming walk or an ordinary whole load can fail over to one
    // row-cap-bounded artifact batch. Share one cell so the fallback's probe
    // can distinguish actual truncation from exact-fit exhaustion and correct
    // the shortfall diagnostic without changing ordinary loaders.
    if max_rows.is_some() {
        let row_cap_bounded_source_cell =
            crate::dataset::loader::RowCapBoundedSourceCell::default();
        compose.row_cap_bounded_source_cell = Some(row_cap_bounded_source_cell.clone());
        load.row_cap_bounded_source_cell = Some(row_cap_bounded_source_cell);
    }
    // Same hosted rule on the public route. The canonical name is the one that
    // actually selects the loader, so an alias cannot slip past.
    if hosted_media_boundary
        && let Some(refusal) = crate::hosted::selected_format_media_refusal(canonical_format)
    {
        return Err(refusal.into());
    }
    let (dataset, _selected_format) = dataset_formats
        .build_dataset_with_format_timed(
            Some(&spec.format),
            &load,
            &compose,
            tokenizer,
            load_timing,
        )
        .await?;
    tokenizer.warm_encode_path();
    Ok(dataset.with_token_context_policy(token_context_policy))
}

/// Effective loader options for a public dataset: the authored options plus
/// the catalog's `max_conversations` bound when the author did not set one.
///
/// The oracle bounds streaming public-dataset loads at the largest
/// profiling-phase request count (`base_hf_dataset.py`); the catalog
/// encodes the same rule as data (`public_catalog::max_conversations`):
/// entries-first loaders prefer `entries` (oracle `exgentic.py`),
/// streaming loaders use the request cap, and an authored
/// `max_conversations` always wins (a native extension; the oracle has no
/// authored option).
pub fn effective_public_dataset_options(
    spec: &PublicDatasetSpec,
    profiling_request_cap: Option<u64>,
) -> serde_json::Map<String, serde_json::Value> {
    let mut options = spec.options.clone();
    if options.contains_key(MAX_CONVERSATIONS_KEY) {
        return options;
    }
    let entries = spec.entries.and_then(|value| u32::try_from(value).ok());
    if spec.name == "mooncake_hf" {
        // `mooncake_hf` is a coordinate-free pairing surface, not a catalog
        // entry, so the catalog carries no `max_conversations` rule for it.
        // The oracle's `BaseHFDatasetLoader._max_conversations` still bounds
        // this streaming loader at the largest profiling-phase request count,
        // else the dataset's own `entries`; the loader applies the value as a
        // distinct-session cap.
        if let Some(cap) = profiling_request_cap.or_else(|| entries.map(u64::from)) {
            options.insert(
                MAX_CONVERSATIONS_KEY.to_owned(),
                serde_json::Value::from(cap),
            );
        }
        return options;
    }
    if let Some(cap) =
        aiperf_core::config::model::public_catalog::lookup(&spec.name).and_then(|meta| {
            aiperf_core::config::model::public_catalog::max_conversations(
                meta,
                entries,
                profiling_request_cap,
            )
        })
    {
        options.insert(
            MAX_CONVERSATIONS_KEY.to_owned(),
            serde_json::Value::from(cap),
        );
    }
    options
}

/// Effective row bound for a public dataset load. An explicit
/// `max_conversations` — authored or catalog-inserted — outranks `entries`,
/// matching the oracle, where a public dataset's `entries` reaches loaders
/// only through `_max_conversations` and the streaming request cap takes
/// precedence whenever a profiling phase carries one
/// (`base_hf_dataset.py`). With no option, `entries` bounds the load.
pub fn public_dataset_max_rows(
    spec: &PublicDatasetSpec,
    options: &serde_json::Map<String, serde_json::Value>,
) -> Option<usize> {
    // Session-planned loaders (h_cua_perf) bound the corpus by manifest
    // selection: a row cap could cut a session mid-trajectory, and a
    // backfilled `entries` must never cap (only an explicit
    // `--num-dataset-entries` selects, as whole sessions).
    if aiperf_core::config::model::public_catalog::lookup(&spec.name)
        .is_some_and(|meta| meta.session_planned)
    {
        return None;
    }
    // `mooncake_hf` applies its own distinct-session cap during mapping
    // (`max_conversations` above); a row cap would cut a trajectory before
    // the boundary rows are produced.
    if spec.name == "mooncake_hf" {
        return None;
    }
    options
        .get(MAX_CONVERSATIONS_KEY)
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .or(spec.entries)
}

/// Author-explicit entry count for session-planned loaders (the oracle's
/// `_entries_explicit`-gated `entries`, `config/dataset/config.py`):
/// a pinned sentinel decides; an unpinned (programmatically authored) config
/// treats a present `entries` as explicit intent
/// (`_resolve_entries_explicit`).
pub fn explicit_public_dataset_entries(spec: &PublicDatasetSpec) -> Option<usize> {
    match spec.entries_explicit {
        Some(true) => spec.entries,
        Some(false) => None,
        None => spec.entries,
    }
}

pub fn synthetic_config(spec: &SyntheticDatasetSpec) -> Result<SyntheticDatasetConfig> {
    ensure!(
        spec.entries > 0,
        "synthetic dataset entries must be positive"
    );
    if let Some(prompts) = &spec.prompts {
        ensure!(
            prompts.batch_size > 0,
            "synthetic prompt batch_size must be positive"
        );
        ensure!(
            prompts.block_size.is_none_or(|value| value > 0),
            "synthetic prompt block_size must be positive when configured"
        );
    }
    ensure!(
        spec.turn_delay_ratio.is_finite() && spec.turn_delay_ratio >= 0.0,
        "synthetic turn_delay_ratio must be finite and non-negative"
    );
    let prompts = spec
        .prompts
        .as_ref()
        .and_then(|prompts| {
            prompts
                .isl
                .as_ref()
                .or_else(|| {
                    prompts
                        .sequence_distribution
                        .as_ref()
                        .and_then(|entries| entries.first())
                        .map(|entry| &entry.isl)
                })
                .map(|isl| (prompts, isl))
        })
        .map(|(prompts, isl)| -> Result<Option<SyntheticPromptConfig>> {
            let input_tokens = distribution(isl)?;
            ensure!(
                prompts.prefix_reuse_fraction.is_finite()
                    && (0.0..=1.0).contains(&prompts.prefix_reuse_fraction),
                "synthetic prompt prefix_reuse_fraction must be within [0, 1]"
            );
            ensure!(
                prompts.prefix_reuse_ratio.is_finite()
                    && (0.0..=1.0).contains(&prompts.prefix_reuse_ratio),
                "synthetic prompt prefix_reuse_ratio must be within [0, 1]"
            );
            Ok(
                (input_tokens.expected_value() > 0.0).then_some(SyntheticPromptConfig {
                    input_tokens,
                    input_token_subtraction: 0,
                    batch_size: prompts.batch_size,
                    prefix_reuse_fraction: prompts.prefix_reuse_fraction,
                    prefix_reuse_ratio: prompts.prefix_reuse_ratio,
                }),
            )
        })
        .transpose()?
        .flatten();
    Ok(SyntheticDatasetConfig {
        entries: spec.entries,
        turns: distribution(&spec.turns)?,
        turn_delay_ms: distribution(&spec.turn_delay_ms)?,
        turn_delay_ratio: spec.turn_delay_ratio,
        prompts,
        prefixes: synthetic_prefixes(spec.prefix_prompts.as_ref()),
        images: spec.images.as_ref().map(synthetic_image).transpose()?,
        audio: spec.audio.as_ref().map(synthetic_audio).transpose()?,
        video: spec.video.as_ref().map(synthetic_video).transpose()?,
        rankings: spec
            .rankings
            .as_ref()
            .map(|rankings| -> Result<SyntheticRankingsConfig> {
                Ok(SyntheticRankingsConfig {
                    passages: distribution(&rankings.passages)?,
                    passage_tokens: distribution(&rankings.passage_tokens)?,
                    query_tokens: distribution(&rankings.query_tokens)?,
                })
            })
            .transpose()?,
    })
}

/// Budget the tokens a cache-bust marker adds to every synthetic request.
///
/// Mirrors the oracle's `BaseDatasetComposer._init_isl_compensation`
/// (`dataset/composer/base.py`, pinned ai-dynamo/aiperf @ ea6756d171):
///
/// - the marker's estimated token cost is charged to the first user turn, the
///   only *user* turn a marker can land on;
/// - a `SYSTEM_*` marker that lands on the synthetic shared system prompt is
///   instead absorbed by regenerating that prompt shorter, floored at one
///   token — charging the user turn as well would double-debit;
/// - a `SYSTEM_*` marker that lands on a verbatim `--system-prompt` is
///   additive: that text is the user's and has no target length to shrink, so
///   nothing is regenerated and nothing is charged to the user turn either;
/// - `WARMUP_ISOLATION_*` targets cost nothing: their marker is warmup-only, so
///   profiling requests carry no marker to budget for.
fn budget_cache_bust_marker(
    spec: &SyntheticDatasetSpec,
    tokenizer: &dyn TextTokenizer,
    prompt_budget: &mut crate::dataset::synthesis::prompt_budget::PromptBudget,
    synthetic: &mut SyntheticDatasetConfig,
) -> Result<()> {
    let target = crate::input::dataset_input::scheduled_cache_bust_target(
        spec.prompts
            .as_ref()
            .and_then(|prompts| prompts.cache_bust.as_ref())
            .and_then(|cache_bust| cache_bust.target.as_deref()),
    )?;
    let Some(target) = target else {
        return Ok(());
    };
    let cost = aiperf_core::model::exchange::cache_bust::estimate_marker_token_cost(
        target,
        tokenizer,
        aiperf_core::model::exchange::cache_bust::MARKER_TOKEN_SAMPLES,
    )?;
    if cost == 0 {
        return Ok(());
    }
    let shared_system_length = synthetic.prefixes.shared_system_tokens;
    let has_system_prompt = shared_system_length.is_some() || spec.system_prompt.is_some();
    let marker_on_system_prompt = matches!(
        target,
        CacheBustTarget::SystemPrefix | CacheBustTarget::SystemSuffix
    ) && has_system_prompt;
    if marker_on_system_prompt {
        if let Some(length) = shared_system_length {
            synthetic.prefixes.shared_system_tokens = Some(length.saturating_sub(cost).max(1));
        }
        return Ok(());
    }
    *prompt_budget = std::mem::take(prompt_budget).with(Arc::new(CacheBustMarkerOverhead {
        first_turn_tokens: cost,
    }));
    Ok(())
}

pub fn synthetic_prefixes(spec: Option<&SyntheticPrefixPromptsSpec>) -> SyntheticPrefixConfig {
    spec.map_or_else(SyntheticPrefixConfig::default, |prefixes| {
        SyntheticPrefixConfig {
            pool_size: prefixes.pool_size,
            prefix_tokens: prefixes.length,
            shared_system_tokens: prefixes.shared_system_length,
            user_context_tokens: prefixes.user_context_length,
        }
    })
}

pub fn synthetic_image(spec: &SyntheticImageSpec) -> Result<SyntheticImageConfig> {
    let width = distribution(&spec.width)?;
    let height = distribution(&spec.height)?;
    let dimensions_enabled = width.expected_value() > 0.0 && height.expected_value() > 0.0;
    let source = match spec.source.as_str() {
        // Oracle parity: `ImageSource` is a `CaseInsensitiveStrEnum` whose
        // `_missing_` value lookup lowercases the input before comparing
        // against member values (pinned ai-dynamo/aiperf @ 62510dc2b, common/enums/enums.py,
        // common/enums/base_enums.py), so any
        // ASCII casing of the two members resolves to the enum. For these
        // single-word members the enum's dash/underscore normalization is
        // unreachable, so ASCII-case-insensitive comparison is exactly
        // oracle-equivalent here.
        v if v.eq_ignore_ascii_case("noise") => SyntheticImageSource::Noise,
        v if v.eq_ignore_ascii_case("assets") => SyntheticImageSource::BundledAssets,
        // Oracle parity: non-enum `ImageConfig.source` values pass through
        // `Path(value).expanduser()` (config/dataset/content.py). The
        // fallback keeps the original string because paths are case-sensitive.
        // Expanding here at engine lowering keeps the expansion pod-local: the
        // engine that reads the directory resolves `~` against its own home.
        value => SyntheticImageSource::Directory(aiperf_core::fsio::path::expand_home_tilde(value)),
    };
    let format = match spec.format {
        SyntheticImageFormatSpec::Png => SyntheticImageFormat::Png,
        SyntheticImageFormatSpec::Jpeg => SyntheticImageFormat::Jpeg,
        SyntheticImageFormatSpec::Random => SyntheticImageFormat::Random,
    };
    let source_sampling = match spec.source_sampling {
        SourceImageSamplingSpec::RandomWithReplacement => {
            SourceImageSampling::RandomWithReplacement
        }
        SourceImageSamplingSpec::ShuffleCycle => SourceImageSampling::ShuffleCycle,
        SourceImageSamplingSpec::SequentialCycle => SourceImageSampling::SequentialCycle,
    };
    Ok(SyntheticImageConfig {
        batch_size: if dimensions_enabled {
            spec.batch_size
        } else {
            0
        },
        width,
        height,
        format,
        source,
        source_sampling,
    })
}

pub fn synthetic_audio(spec: &SyntheticAudioSpec) -> Result<SyntheticAudioConfig> {
    let duration_seconds = distribution(&spec.length)?;
    let enabled = duration_seconds.expected_value() > 0.0;
    let sample_rates_hz = spec
        .sample_rates
        .iter()
        .map(|value| khz_to_hz(*value, "audio sample rate"))
        .collect::<Result<Vec<_>>>()?;
    Ok(SyntheticAudioConfig {
        batch_size: if enabled { spec.batch_size } else { 0 },
        duration_seconds,
        format: match spec.format {
            SyntheticAudioFormatSpec::Wav => SyntheticAudioFormat::Wav,
            SyntheticAudioFormatSpec::Mp3 => SyntheticAudioFormat::Mp3,
        },
        sample_rates_hz,
        bit_depths: spec.depths.clone(),
        channels: spec.channels,
    })
}

pub fn synthetic_video(spec: &SyntheticVideoSpec) -> Result<SyntheticVideoConfig> {
    ensure!(
        spec.duration.is_finite() && spec.duration > 0.0,
        "synthetic video duration must be finite and positive"
    );
    // The oracle types the video-audio sample rate as `Field(ge=8.0, le=96.0)`
    // kHz (`config/dataset/video.py`), and the accepted external contract carries the same bounds (pinned ai-dynamo/aiperf @ a56e9873)
    // (`aiperf-config.schema.json`,
    // `$defs.VideoAudioConfig.properties.sampleRate`). `khz_to_hz` alone only
    // requires a positive representable value, so the range is enforced here at
    // the lowering boundary as well as in `aiperf_core::config::validate`, keeping
    // execution and `config validate` in agreement for this field. Synthetic
    // audio list lengths are independently enforced at authored validation
    // with schema `minItems: 1` (ai-dynamo/aiperf @ 8bb6c2cd).
    let audio_sample_rate = spec.audio.sample_rate;
    ensure!(
        aiperf_core::config::model::dataset::VideoAudio::sample_rate_is_valid(audio_sample_rate),
        "video audio sample rate must be a finite value in [8, 96] kHz, got {audio_sample_rate}"
    );
    // Python's `_include_video` in the synthetic composer
    // uses raw truthiness of `dataset.video.width`/`height`, not `_expected(...) > 0`
    // like every other modality -- a deliberate, pre-existing asymmetry we must
    // mirror exactly rather than "fix". Unset (`None`) or zero width/height means
    // video is disabled: no video is generated even if batch_size > 0.
    let dimensions_enabled =
        spec.width.is_some_and(|width| width > 0) && spec.height.is_some_and(|height| height > 0);
    Ok(SyntheticVideoConfig {
        batch_size: if dimensions_enabled {
            spec.batch_size
        } else {
            0
        },
        dimensions_enabled,
        width: spec.width.unwrap_or(640),
        height: spec.height.unwrap_or(480),
        duration_seconds: spec.duration,
        frames_per_second: spec.fps,
        format: match spec.format {
            SyntheticVideoFormatSpec::Mp4 => SyntheticVideoFormat::Mp4,
            SyntheticVideoFormatSpec::Webm => SyntheticVideoFormat::WebM,
        },
        codec: spec.codec.clone(),
        pattern: match spec.synth_type {
            SyntheticVideoPatternSpec::MovingShapes => SyntheticVideoPattern::MovingShapes,
            SyntheticVideoPatternSpec::GridClock => SyntheticVideoPattern::GridClock,
            SyntheticVideoPatternSpec::Noise => SyntheticVideoPattern::Noise,
        },
        audio: SyntheticVideoAudioConfig {
            channels: spec.audio.channels,
            sample_rate_hz: khz_to_hz(spec.audio.sample_rate, "video audio sample rate")?,
            bit_depth: spec.audio.depth,
            codec: spec.audio.codec.clone(),
        },
    })
}

pub fn khz_to_hz(value: f64, field: &str) -> Result<u32> {
    let hz = value * 1_000.0;
    ensure!(
        value.is_finite() && value > 0.0 && hz <= f64::from(u32::MAX),
        "{field} must be finite, positive, and representable in hertz"
    );
    Ok(hz.round_ties_even() as u32)
}

pub fn sequence_length_distribution(
    entries: &[SequenceDistributionEntrySpec],
) -> Result<SequenceLengthDistribution> {
    let pairs = entries
        .iter()
        .map(|entry| {
            SequenceLengthPair::new_with_stddev(
                distribution_expected_i64(&entry.isl, "sequence-distribution ISL")?,
                distribution_normal_stddev(&entry.isl),
                distribution_expected_i64(&entry.osl, "sequence-distribution OSL")?,
                distribution_normal_stddev(&entry.osl),
                entry.probability,
            )
            .map_err(Into::into)
        })
        .collect::<Result<Vec<_>>>()?;
    SequenceLengthDistribution::new(pairs).map_err(Into::into)
}

pub fn distribution_expected_i64(spec: &DistributionSpec, field: &str) -> Result<i64> {
    let expected = distribution(spec)?.expected_value();
    ensure!(
        expected.is_finite() && expected > 0.0 && expected < i64::MAX as f64,
        "{field} expected value must be positive and representable as i64"
    );
    Ok(expected as i64)
}

pub const fn distribution_normal_stddev(spec: &DistributionSpec) -> f64 {
    match spec {
        DistributionSpec::Normal(value) => value.stddev,
        _ => 0.0,
    }
}

pub fn distribution(spec: &DistributionSpec) -> Result<SamplingDistribution> {
    let (distribution, min, max) = match spec {
        DistributionSpec::Fixed(value) => (
            SamplingDistribution::fixed(value.value)?,
            value.min,
            value.max,
        ),
        DistributionSpec::Normal(value) => (
            SamplingDistribution::normal(value.mean, value.stddev)?,
            value.min,
            value.max,
        ),
        DistributionSpec::LogNormal(value) => (
            SamplingDistribution::lognormal(value.mean, value.median)?,
            value.min,
            value.max,
        ),
        DistributionSpec::Multimodal(value) => (
            SamplingDistribution::multimodal(
                value
                    .peaks
                    .iter()
                    .map(|peak| {
                        Ok(PeakEntry::new(
                            distribution(&peak.distribution)?,
                            peak.weight,
                        )?)
                    })
                    .collect::<Result<Vec<_>>>()?,
            )?,
            value.min,
            value.max,
        ),
        DistributionSpec::Empirical(value) => (
            SamplingDistribution::empirical(
                value
                    .points
                    .iter()
                    .map(|point| EmpiricalPoint::new(point.value, point.weight).map_err(Into::into))
                    .collect::<Result<Vec<_>>>()?,
            )?,
            value.min,
            value.max,
        ),
    };
    distribution.with_bounds(min, max).map_err(Into::into)
}

pub fn model_selector(
    models: &ModelsSpec,
    rng_root: RngRoot,
) -> Result<Arc<dyn ModelSelectorFactory>> {
    match models.strategy {
        ModelSelectionStrategy::RoundRobin => Ok(Arc::new(RoundRobinModelSelectorFactory)),
        ModelSelectionStrategy::Random => Ok(Arc::new(RandomModelSelectorFactory)),
        ModelSelectionStrategy::Weighted => {
            let weights = models
                .items
                .iter()
                .map(|item| {
                    item.weight.ok_or_else(|| {
                        anyhow!("weighted model selection requires every model weight")
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(Arc::new(WeightedModelSelectorFactory { weights, rng_root }))
        }
    }
}

pub struct WeightedModelSelectorFactory {
    pub weights: Vec<f64>,
    pub rng_root: RngRoot,
}

impl ModelSelectorFactory for WeightedModelSelectorFactory {
    fn create(
        &self,
        models: &[ModelId],
        _root: RngRoot,
        _stream: &str,
    ) -> crate::dataset::Result<Box<dyn ModelSelector>> {
        if models.len() != self.weights.len() || models.is_empty() {
            return Err(crate::dataset::DatasetError::Validation(
                "weighted model values and weights must have the same non-zero length".into(),
            ));
        }
        let total = self.weights.iter().sum::<f64>();
        if !self
            .weights
            .iter()
            .all(|weight| weight.is_finite() && (0.0..=1.0).contains(weight))
            || !(0.99..=1.01).contains(&total)
        {
            return Err(crate::dataset::DatasetError::Validation(
                "weighted model weights must be finite, in [0.0, 1.0], and sum to 1.0 (+/-0.01)"
                    .into(),
            ));
        }
        Ok(Box::new(WeightedModelSelector {
            models: models.to_vec(),
            weights: self.weights.clone(),
            rng: self
                .rng_root
                .derive_generator("runner.model.weighted_selection"),
        }))
    }
}

pub struct WeightedModelSelector {
    pub models: Vec<ModelId>,
    pub weights: Vec<f64>,
    pub rng: ConfiguredRandomGenerator,
}

impl ModelSelector for WeightedModelSelector {
    #[expect(
        clippy::expect_used,
        reason = "invariant: the factory validates the model list and weights"
    )]
    fn next(&mut self) -> ModelId {
        self.rng
            .weighted_choice(&self.models, Some(&self.weights))
            .expect("factory validates weighted model selection")
    }
}

/// The dataset-format registry with every built-in format declaration
/// registered: the loader half of `AIPerfRegistry::builtin()`, for proofs that
/// sit below the composed registry.
#[cfg(any(test, feature = "test-util"))]
#[expect(
    clippy::expect_used,
    reason = "test-util fixture: the built-in dataset formats register without conflict"
)]
pub fn builtin_dataset_formats() -> crate::dataset::loaders::LoaderRegistry {
    crate::dataset::link();
    crate::dataset::loaders::LoaderRegistry::with_builtin_formats()
        .expect("built-in dataset formats register")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::synthesis::prompt_budget::PromptBudget;
    use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
    use aiperf_core::model::exchange::cache_bust::MARKER_TOKEN_SAMPLES;
    use aiperf_core::model::exchange::cache_bust::build_cache_bust_marker;
    use aiperf_core::model::exchange::cache_bust::estimate_marker_token_cost;
    use aiperf_core::tokenizers::TiktokenTokenizer;
    use serde_json::json;

    #[test]
    fn weighted_model_selector_rejects_each_weight_above_one() {
        let factory = WeightedModelSelectorFactory {
            weights: vec![1.005, 0.0],
            rng_root: RngRoot::new(Some(7)),
        };
        let models = vec![ModelId::from("a"), ModelId::from("b")];
        let Err(error) = factory.create(&models, RngRoot::new(Some(7)), "test") else {
            panic!("a weight above one is invalid even when the sum is within tolerance");
        };
        assert!(error.to_string().contains("[0.0, 1.0]"), "{error}");
    }

    #[test]
    fn think_time_only_noop_is_limited_to_single_turn_linear_files() {
        let spec: TraceSynthesisSpec = serde_json::from_value(json!({
            "speedup_ratio": 1.0,
            "prefix_len_multiplier": 1.0,
            "prefix_root_multiplier": 1,
            "prompt_len_multiplier": 1.0,
            "output_len_multiplier": 1.0,
            "use_think_time_only": true
        }))
        .expect("think-time-only synthesis");
        assert!(is_authored_synthesis_noop("single_turn", &spec));
        assert!(!is_authored_synthesis_noop("multi_turn", &spec));
        assert!(!is_authored_synthesis_noop("random_pool", &spec));

        let mut with_wrap = spec.clone();
        with_wrap.allow_dataset_wrap = Some(true);
        assert!(is_authored_synthesis_noop("single_turn", &with_wrap));
        assert!(!is_authored_synthesis_noop("multi_turn", &with_wrap));

        let mut with_real_synthesis = spec;
        with_real_synthesis.max_isl = Some(1);
        assert!(!is_authored_synthesis_noop(
            "single_turn",
            &with_real_synthesis
        ));
    }

    #[test]
    fn authored_wrap_noop_rejects_each_non_neutral_synthesis_setting() {
        let neutral = json!({
            "speedup_ratio": 1.0, "prefix_len_multiplier": 1.0,
            "prefix_root_multiplier": 1, "prompt_len_multiplier": 1.0,
            "output_len_multiplier": 1.0, "allow_dataset_wrap": true
        });
        for format in ["single_turn", "multi_turn", "random_pool"] {
            let spec = serde_json::from_value(neutral.clone()).unwrap();
            assert!(is_authored_synthesis_noop(format, &spec));
            for (key, value) in [
                ("corpus", json!("other")),
                ("speedup_ratio", json!(2.0)),
                ("prefix_len_multiplier", json!(2.0)),
                ("prefix_root_multiplier", json!(2)),
                ("prompt_len_multiplier", json!(2.0)),
                ("output_len_multiplier", json!(2.0)),
                ("max_isl", json!(1)),
                ("max_osl", json!(1)),
                ("max_context_length", json!(1)),
                ("idle_gap_cap_seconds", json!(1.0)),
                ("trajectory_start_max_ratio", json!(0.5)),
                ("t_star_random_seed", json!(1)),
                ("dataset_sampling_strategy", json!("random")),
                ("cache_bust_target", json!("none")),
            ] {
                let mut changed = neutral.clone();
                changed[key] = value;
                let spec = serde_json::from_value(changed).unwrap();
                assert!(
                    !is_authored_synthesis_noop(format, &spec),
                    "{format}: {key}"
                );
            }
        }
        let spec = serde_json::from_value(neutral).unwrap();
        assert!(!is_authored_synthesis_noop("raw_payload", &spec));
    }

    /// Catalog cap derivation is the producer-side dispatch boundary: default
    /// and count-bounded Exgentic loads stay serial; duration-only loads have
    /// no request cap and may fan out after resolving multiple shards.
    #[test]
    fn exgentic_revision_fanout_scope_tracks_catalog_request_and_entry_bounds() {
        for name in ["exgentic", "exgentic_v2"] {
            let mut spec: PublicDatasetSpec = serde_json::from_value(json!({
                "name": name,
                "format": name,
                "source": {
                    "type": "hugging_face",
                    "dataset": "org/ds",
                    "subset": "default",
                    "split": "train",
                    "revision": "0123456789abcdef0123456789abcdef01234567"
                }
            }))
            .unwrap();
            for (requests, expected) in [(Some(10), Some(10)), (Some(3), Some(3)), (None, None)] {
                let options = effective_public_dataset_options(&spec, requests);
                assert_eq!(public_dataset_max_rows(&spec, &options), expected, "{name}");
            }
            spec.entries = Some(4);
            for requests in [None, Some(10)] {
                let options = effective_public_dataset_options(&spec, requests);
                assert_eq!(public_dataset_max_rows(&spec, &options), Some(4), "{name}");
            }
            spec.options.insert("max_conversations".into(), json!(2));
            let options = effective_public_dataset_options(&spec, None);
            assert_eq!(public_dataset_max_rows(&spec, &options), Some(2), "{name}");
        }
    }

    struct HfRouteProbeLoader;

    #[async_trait::async_trait]
    impl crate::dataset::loader::DatasetLoader for HfRouteProbeLoader {
        fn name(&self) -> &str {
            "hf_route_probe"
        }

        fn can_load(&self, _probe: &crate::dataset::loader::DatasetProbe) -> bool {
            false
        }

        async fn load(
            &self,
            config: &crate::dataset::loader::LoadConfig,
        ) -> crate::dataset::error::Result<Vec<crate::dataset::loader::RawRow>> {
            use crate::dataset::error::DatasetError;
            use crate::dataset::loader::{DatasetSource, HfAcquisitionRoute};
            let DatasetSource::HuggingFace {
                dataset,
                config: subset,
                split,
                revision,
                ..
            } = &config.source
            else {
                return Err(DatasetError::Validation("unexpected probe source".into()));
            };
            let route =
                config.resolve_hf_acquisition_route(dataset, subset, split, revision.as_deref())?;
            // Never fetch, including when the assignment under test is removed.
            Err(DatasetError::Validation(match route {
                HfAcquisitionRoute::Viewer => "probe-viewer".into(),
                HfAcquisitionRoute::Artifact { revision } => format!("probe-artifact:{revision}"),
            }))
        }
    }

    #[test]
    fn primary_public_builder_hands_the_environment_route_to_its_loader() {
        use aiperf_test_support::env_guard::{EnvVarRestore, env_lock};
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::primary_public_builder_hands_the_environment_route_to_its_loader"
            ),
            &[],
        ) {
            return;
        }
        let _lock = env_lock();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let models: ModelsSpec = serde_json::from_value(json!({
            "strategy":"round_robin", "items":[{"name":"mock-model"}]
        }))
        .unwrap();
        let spec: PublicDatasetSpec = serde_json::from_value(json!({
            "name":"route-probe", "format":"hf_route_probe",
            "source":{"type":"hugging_face", "dataset":"org/ds", "subset":"default", "split":"train"}
        }))
        .unwrap();
        let mut registry = crate::dataset::loaders::LoaderRegistry::new();
        registry
            .register(crate::dataset::loaders::DatasetFormatRegistration::new(
                std::sync::Arc::new(HfRouteProbeLoader),
                std::sync::Arc::new(crate::dataset::loaders::SingleTurnComposer),
            ))
            .unwrap();
        for (route, expected) in [
            ("viewer", "probe-viewer"),
            ("auto", "probe-artifact:main"),
            ("artifact", "requires a pinned revision"),
            ("artifactt", "AIPERF_DATASET_HF_ROUTE"),
        ] {
            let _env = EnvVarRestore::set(aiperf_core::config::model::dataset::HF_ROUTE_ENV, route);
            let result = runtime.block_on(build_public_dataset(
                &registry,
                &spec,
                &models,
                RngRoot::new(Some(17)),
                &TiktokenTokenizer::builtin(),
                false,
                false,
                aiperf_core::endpoints::TokenContextPolicy::None,
                false,
                None,
                None,
                None,
                &crate::dataset::loader::AcquisitionPolicy::default(),
            ));
            let error = match result {
                Ok(_) => panic!("the no-network probe always refuses"),
                Err(error) => error,
            };
            assert!(
                format!("{error:#}").contains(expected),
                "{route}: {error:#}"
            );
        }
    }

    /// Serves one row whose media value points at a real, readable file.
    ///
    /// The value is a real file rather than `/dev/zero` so that a regression
    /// which lets a native resolver read it fails an assertion instead of
    /// blocking a read forever. Only the unix proof uses it, so it is gated the
    /// same way: a warnings-denied Windows build rejects an unconstructed item.
    #[cfg(unix)]
    struct HostedMediaProbeLoader {
        media: std::path::PathBuf,
    }

    #[cfg(unix)]
    #[async_trait::async_trait]
    impl crate::dataset::loader::DatasetLoader for HostedMediaProbeLoader {
        fn name(&self) -> &str {
            "hosted_media_probe"
        }

        fn can_load(&self, _probe: &crate::dataset::loader::DatasetProbe) -> bool {
            false
        }

        async fn load(
            &self,
            _config: &crate::dataset::loader::LoadConfig,
        ) -> crate::dataset::error::Result<Vec<crate::dataset::loader::RawRow>> {
            Ok(vec![crate::dataset::loader::RawRow {
                source_scope: None,
                value: serde_json::json!({
                    "text": "x",
                    "image": self.media.to_string_lossy(),
                    "output_length": 1
                }),
                wire: None,
                session_id: None,
                group_key: None,
                typed: None,
                origin: crate::dataset::loader::RowOrigin::Inline { index: 0 },
            }])
        }
    }

    #[cfg(unix)]
    #[test]
    fn public_builder_hosted_resolver_wins_over_prefetch_and_refuses_local_media() {
        // The public route parses `AIPERF_DATASET_HF_ROUTE` from the process
        // environment before the loader runs, so an inherited invalid value
        // would fail this test for a reason unrelated to the resolver.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::public_builder_hosted_resolver_wins_over_prefetch_and_refuses_local_media"
            ),
            &[("AIPERF_DATASET_HF_ROUTE", None)],
        ) {
            return;
        }
        let root = std::env::temp_dir().join(format!("hosted-media-probe-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let media = root.join("image.png");
        std::fs::write(&media, b"\x89PNG\r\n\x1a\nprobe").unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let models: ModelsSpec = serde_json::from_value(json!({
            "strategy":"round_robin", "items":[{"name":"mock-model"}]
        }))
        .unwrap();
        let spec: PublicDatasetSpec = serde_json::from_value(json!({
            "name":"media-probe", "format":"hosted_media_probe",
            "source":{"type":"hugging_face", "dataset":"org/ds", "subset":"default", "split":"train"},
            "prefetch_media_urls":true
        }))
        .unwrap();
        let mut registry = crate::dataset::loaders::LoaderRegistry::new();
        registry
            .register(crate::dataset::loaders::DatasetFormatRegistration::new(
                std::sync::Arc::new(HostedMediaProbeLoader {
                    media: media.clone(),
                }),
                std::sync::Arc::new(crate::dataset::loaders::SingleTurnComposer),
            ))
            .unwrap();
        let error = runtime
            .block_on(build_public_dataset(
                &registry,
                &spec,
                &models,
                RngRoot::new(Some(17)),
                &TiktokenTokenizer::builtin(),
                false,
                false,
                aiperf_core::endpoints::TokenContextPolicy::None,
                false,
                None,
                None,
                Some(Arc::new(crate::hosted::media::HostedMediaResolver)),
                &crate::dataset::loader::AcquisitionPolicy::default(),
            ))
            .unwrap_err();
        std::fs::remove_dir_all(&root).ok();
        assert!(
            error.to_string().contains("requires file or network I/O"),
            "the hosted resolver did not win over prefetch: {error:#}"
        );
    }

    /// The registry normalizes a format name (lowercase, `-` to `_`, no trim), so
    /// `HF-ASR` selects the same loader as `hf_asr`. A hosted refusal that keys
    /// on the authored spelling would let the alias reach that loader's own
    /// audio reads.
    #[tokio::test]
    async fn public_dataset_format_alias_cannot_slip_past_the_hosted_refusal() {
        // `hf_route_from_env()` runs before the guard and echoes its raw value
        // in the error, so an inherited invalid route would put `hf_asr` in the
        // chain and let this test pass without ever reaching the refusal.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::public_dataset_format_alias_cannot_slip_past_the_hosted_refusal"
            ),
            &[("AIPERF_DATASET_HF_ROUTE", None)],
        ) {
            return;
        }
        let registry = builtin_dataset_formats();
        let models: ModelsSpec = serde_json::from_value(json!({
            "strategy":"round_robin", "items":[{"name":"mock-model"}]
        }))
        .unwrap();
        let spec: PublicDatasetSpec = serde_json::from_value(json!({
            "name":"asr", "format":"HF-ASR",
            "source":{"type":"hugging_face", "dataset":"org/ds", "subset":"default", "split":"train"}
        }))
        .unwrap();
        let tokenizer = TiktokenTokenizer::builtin();
        let result = build_public_dataset(
            &registry,
            &spec,
            &models,
            RngRoot::new(Some(17)),
            &tokenizer,
            false,
            false,
            aiperf_core::endpoints::TokenContextPolicy::None,
            false,
            None,
            None,
            Some(Arc::new(crate::hosted::media::HostedMediaResolver)),
            // Cache-only, so a regressed guard fails hermetically here instead
            // of attempting a real Hugging Face fetch of `org/ds`.
            &crate::dataset::loader::AcquisitionPolicy::CacheOnly {
                hf_endpoint: crate::dataset::loader::hugging_face_endpoint(),
                hf_hub_cache: None,
                remote_cache_dir: None,
            },
        )
        .await;
        let error = match result {
            Ok(_) => panic!("an aliased hf_asr must be refused on the public route"),
            Err(error) => error,
        };
        let rendered = format!("{error:#}");
        // The refusal's own `what`, not a bare format name: the acquisition-route
        // error quotes its raw value and also contains `hf_asr`.
        assert!(
            rendered.contains("dataset format hf_asr"),
            "the refusal did not come from the hosted format guard: {rendered}"
        );
    }

    /// The generic public route: a load with no catalog entry and no authored
    /// `max_conversations` is bounded only by `entries`. Only
    /// `build_public_dataset` turns that bound into the shortfall diagnostic's
    /// `ComposeConfig::public_row_bound` and registered format id, and nothing
    /// else in the suite drives it.
    mod public_row_bound_shortfall {
        use super::*;
        use crate::dataset::loader::{DatasetProbe, RawRow, RowOrigin};
        use crate::dataset::loaders::SingleTurnComposer;
        use crate::dataset::loaders::compose::{
            Composer, SessionIdGenerator, WindowComposer, warn_on_short_conversation_cap,
        };
        use crate::dataset::model::Conversation;
        use aiperf_core::segment_store::LayeredSegmentBuilder;
        use aiperf_core::segment_store::program::ProgramBuilder;
        use std::sync::Mutex;

        /// Row bound of the probe load: two rows, one of which the composer drops.
        const PROBE_ROWS: usize = 2;

        /// The `ComposeConfig` facts the shortfall report is built from.
        #[derive(Debug, PartialEq, Eq)]
        struct ComposeWitness {
            dataset_format: Option<String>,
            public_row_bound: Option<usize>,
            row_cap_bounded_source: bool,
            /// Whether the runtime fallback cell was wired for this build.
            has_runtime_cell: bool,
        }

        /// The probe corpus: `PROBE_ROWS` single-turn rows.
        fn probe_rows() -> Vec<RawRow> {
            (0..PROBE_ROWS)
                .map(|index| RawRow {
                    value: json!({ "text": format!("prompt row {index}") }),
                    wire: None,
                    session_id: None,
                    group_key: None,
                    typed: None,
                    source_scope: None,
                    origin: RowOrigin::Inline { index },
                })
                .collect()
        }

        /// Serves a fixed two-row corpus without touching a network source.
        ///
        /// It keeps the default pre-compose truncation, so the row cap bounds
        /// the rows its composer is handed and the builder reports `max_rows`
        /// as the cap the shortfall is measured against. A loader that owns the
        /// bound in its composer is handed the whole source instead, and its
        /// shortfall is reported as source exhaustion.
        struct RowDropLoader;

        #[async_trait::async_trait]
        impl crate::dataset::loader::DatasetLoader for RowDropLoader {
            fn name(&self) -> &str {
                "row_drop_probe"
            }

            fn can_load(&self, _probe: &DatasetProbe) -> bool {
                false
            }

            async fn load(
                &self,
                _config: &LoadConfig,
            ) -> crate::dataset::error::Result<Vec<RawRow>> {
                Ok(probe_rows())
            }
        }

        /// Composes the rows it is handed minus one, recording the
        /// `ComposeConfig` facts the diagnostic depends on.
        struct RowDropComposer {
            witnessed: Arc<Mutex<Option<ComposeWitness>>>,
        }

        impl Composer for RowDropComposer {
            fn compose(
                &self,
                mut rows: Vec<RawRow>,
                config: &ComposeConfig,
                tokenizer: &dyn TextTokenizer,
                segments: &mut LayeredSegmentBuilder,
                programs: &mut ProgramBuilder,
                session_ids: &mut SessionIdGenerator,
            ) -> crate::dataset::error::Result<Vec<Conversation>> {
                *self.witnessed.lock().expect("compose witness") = Some(ComposeWitness {
                    dataset_format: config.dataset_format.clone(),
                    public_row_bound: config.public_row_bound,
                    row_cap_bounded_source: config.row_cap_bounded_source,
                    has_runtime_cell: config.row_cap_bounded_source_cell.is_some(),
                });
                let examined = rows.len();
                let dropped = usize::from(rows.pop().is_some());
                let conversations = SingleTurnComposer.compose(
                    rows,
                    config,
                    tokenizer,
                    segments,
                    programs,
                    session_ids,
                )?;
                warn_on_short_conversation_cap(config, examined, conversations.len(), dropped);
                Ok(conversations)
            }
        }

        /// Drive the real builder end to end and assert the warning.
        ///
        /// Fails when either wiring line is removed: without
        /// `compose.public_row_bound = max_rows` no bound is requested and the
        /// shortfall is silent, and without `compose.dataset_format` the report
        /// falls back to the generic `dataset` label instead of the registered
        /// id.
        #[test]
        fn generic_public_load_reports_the_shortfall_its_row_bound_caused() {
            // `build_public_dataset` reads the Hugging Face route from the
            // process environment, so run in a child process like the sibling
            // probe test.
            if aiperf_test_support::isolation::ran_in_child(
                concat!(
                    module_path!(),
                    "::generic_public_load_reports_the_shortfall_its_row_bound_caused"
                ),
                &[],
            ) {
                return;
            }

            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let models: ModelsSpec = serde_json::from_value(json!({
                "strategy":"round_robin", "items":[{"name":"mock-model"}]
            }))
            .unwrap();
            // No `options` key: this is the generic public route, where only
            // `entries` bounds the load and the loader is not in the catalog.
            let spec: PublicDatasetSpec = serde_json::from_value(json!({
                "name":"row-drop-probe", "format":"row_drop_probe", "entries": PROBE_ROWS,
                "source":{"type":"url", "url":"https://example.invalid/rows.jsonl"}
            }))
            .unwrap();
            let mut registry = crate::dataset::loaders::LoaderRegistry::new();
            let witnessed = Arc::new(Mutex::new(None));
            registry
                .register(crate::dataset::loaders::DatasetFormatRegistration::new(
                    Arc::new(RowDropLoader),
                    Arc::new(RowDropComposer {
                        witnessed: Arc::clone(&witnessed),
                    }),
                ))
                .expect("row_drop_probe registers");

            let (dataset, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
                runtime
                    .block_on(build_public_dataset(
                        &registry,
                        &spec,
                        &models,
                        RngRoot::new(Some(23)),
                        &TiktokenTokenizer::builtin(),
                        false,
                        false,
                        aiperf_core::endpoints::TokenContextPolicy::None,
                        false,
                        None,
                        None,
                        None,
                        &crate::dataset::loader::AcquisitionPolicy::default(),
                    ))
                    .expect("the probe load composes")
            });

            assert_eq!(
                dataset.conversations().len(),
                1,
                "one of the two rows is dropped"
            );
            assert_eq!(
                *witnessed.lock().expect("compose witness"),
                Some(ComposeWitness {
                    dataset_format: Some("row_drop_probe".to_string()),
                    public_row_bound: Some(PROBE_ROWS),
                    row_cap_bounded_source: true,
                    has_runtime_cell: true,
                }),
                "the builder must hand the registered format and the effective row \
                 bound to the composer"
            );
            assert!(
                logs.contains("fewer conversations than the row cap the load was bounded at"),
                "the row-bound shortfall must be reported, got: {logs}"
            );
            assert!(
                logs.contains("row_drop_probe"),
                "the report must name the registered format, got: {logs}"
            );
            assert!(
                logs.contains("requested=2") && logs.contains("skipped=1"),
                "the report must name the row bound and the dropped row count, got: {logs}"
            );
            assert!(
                logs.contains("Raise --num-conversations"),
                "a shortfall the row cap caused must name the remedy that works, got: {logs}"
            );
            assert!(
                !logs.contains("raising the requested count cannot add any"),
                "the row cap truncated the source, so this is not source exhaustion, \
                 got: {logs}"
            );
        }

        /// A loader that declares a windowed route, so the registry dispatches
        /// the capped load to the streaming conversation loop.
        ///
        /// That loop drains past the row cap, so `build_public_dataset` must
        /// report the bound without claiming it truncated, and must wire the
        /// runtime cell a Viewer fallback records into.
        struct StreamingRowDropLoader {
            served: std::sync::atomic::AtomicBool,
        }

        #[async_trait::async_trait]
        impl crate::dataset::loader::DatasetLoader for StreamingRowDropLoader {
            fn name(&self) -> &str {
                "streaming_row_drop_probe"
            }

            fn can_load(&self, _probe: &DatasetProbe) -> bool {
                false
            }

            async fn load(
                &self,
                _config: &LoadConfig,
            ) -> crate::dataset::error::Result<Vec<RawRow>> {
                Ok(probe_rows())
            }

            fn supports_windowed_load(&self, _config: &LoadConfig) -> bool {
                true
            }

            async fn load_window(
                &self,
                _config: &LoadConfig,
                _window_size: usize,
            ) -> crate::dataset::error::Result<Vec<RawRow>> {
                // One bounded batch, then end of source: the streaming loop's
                // only exhaustion signal.
                if self.served.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    return Ok(Vec::new());
                }
                Ok(probe_rows())
            }
        }

        /// Build-scoped composer for the streaming probe. It drops one row per
        /// batch and records the config facts the diagnostic reads.
        struct StreamingRowDropComposer {
            witnessed: Arc<Mutex<Option<ComposeWitness>>>,
        }

        struct StreamingRowDropRun<'a> {
            config: &'a ComposeConfig,
            examined: usize,
            skipped: usize,
        }

        impl Composer for StreamingRowDropComposer {
            fn start_windowed<'a>(
                &self,
                config: &'a ComposeConfig,
            ) -> crate::dataset::error::Result<Box<dyn WindowComposer + 'a>> {
                *self.witnessed.lock().expect("compose witness") = Some(ComposeWitness {
                    dataset_format: config.dataset_format.clone(),
                    public_row_bound: config.public_row_bound,
                    row_cap_bounded_source: config.row_cap_bounded_source,
                    has_runtime_cell: config.row_cap_bounded_source_cell.is_some(),
                });
                Ok(Box::new(StreamingRowDropRun {
                    config,
                    examined: 0,
                    skipped: 0,
                }))
            }

            fn compose(
                &self,
                _rows: Vec<RawRow>,
                _config: &ComposeConfig,
                _tokenizer: &dyn TextTokenizer,
                _segments: &mut LayeredSegmentBuilder,
                _programs: &mut ProgramBuilder,
                _session_ids: &mut SessionIdGenerator,
            ) -> crate::dataset::error::Result<Vec<Conversation>> {
                panic!("the streaming probe composes only through its window composer")
            }
        }

        impl WindowComposer for StreamingRowDropRun<'_> {
            fn compose(
                &mut self,
                mut rows: Vec<RawRow>,
                tokenizer: &dyn TextTokenizer,
                segments: &mut LayeredSegmentBuilder,
                programs: &mut ProgramBuilder,
                session_ids: &mut SessionIdGenerator,
                _max_conversations: usize,
            ) -> crate::dataset::error::Result<Vec<Conversation>> {
                self.examined += rows.len();
                if rows.pop().is_some() {
                    self.skipped += 1;
                }
                SingleTurnComposer.compose(
                    rows,
                    self.config,
                    tokenizer,
                    segments,
                    programs,
                    session_ids,
                )
            }

            fn finish(&self, conversations: usize) -> crate::dataset::error::Result<()> {
                warn_on_short_conversation_cap(
                    self.config,
                    self.examined,
                    conversations,
                    self.skipped,
                );
                Ok(())
            }
        }

        /// The streaming dispatch is a runtime fact: the walk drains past the
        /// row cap, so the composer is handed the whole split and a shortfall
        /// is source exhaustion.
        ///
        /// `public_row_bound` must still name the requested count (without it
        /// the diagnostic falls silent), `row_cap_bounded_source` must stay
        /// false (the cap never truncated), and the runtime cell must be wired
        /// so a Viewer artifact fallback can correct the cause later.
        #[test]
        fn streaming_public_load_keeps_the_bound_but_not_the_truncation() {
            // `build_public_dataset` reads the Hugging Face route from the
            // process environment, so run in a child process like the sibling
            // probe tests.
            if aiperf_test_support::isolation::ran_in_child(
                concat!(
                    module_path!(),
                    "::streaming_public_load_keeps_the_bound_but_not_the_truncation"
                ),
                &[],
            ) {
                return;
            }

            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let models: ModelsSpec = serde_json::from_value(json!({
                "strategy":"round_robin", "items":[{"name":"mock-model"}]
            }))
            .unwrap();
            let spec: PublicDatasetSpec = serde_json::from_value(json!({
                "name":"streaming-row-drop-probe",
                "format":"streaming_row_drop_probe",
                "entries": PROBE_ROWS,
                "source":{"type":"url", "url":"https://example.invalid/rows.jsonl"}
            }))
            .unwrap();
            let mut registry = crate::dataset::loaders::LoaderRegistry::new();
            let witnessed = Arc::new(Mutex::new(None));
            registry
                .register(crate::dataset::loaders::DatasetFormatRegistration::new(
                    Arc::new(StreamingRowDropLoader {
                        served: std::sync::atomic::AtomicBool::new(false),
                    }),
                    Arc::new(StreamingRowDropComposer {
                        witnessed: Arc::clone(&witnessed),
                    }),
                ))
                .expect("streaming_row_drop_probe registers");

            let (dataset, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
                runtime
                    .block_on(build_public_dataset(
                        &registry,
                        &spec,
                        &models,
                        RngRoot::new(Some(23)),
                        &TiktokenTokenizer::builtin(),
                        false,
                        false,
                        aiperf_core::endpoints::TokenContextPolicy::None,
                        false,
                        None,
                        None,
                        None,
                        &crate::dataset::loader::AcquisitionPolicy::default(),
                    ))
                    .expect("the streaming probe load composes")
            });

            assert_eq!(
                dataset.conversations().len(),
                1,
                "one of the two rows is dropped"
            );
            assert_eq!(
                *witnessed.lock().expect("compose witness"),
                Some(ComposeWitness {
                    dataset_format: Some("streaming_row_drop_probe".to_string()),
                    public_row_bound: Some(PROBE_ROWS),
                    row_cap_bounded_source: false,
                    has_runtime_cell: true,
                }),
                "a streaming build must keep the requested bound, must not claim the cap \
                 truncated, and must wire the runtime fallback cell"
            );
            assert!(
                logs.contains("raising the requested count cannot add any"),
                "the streaming walk drained the split, so the shortfall is source \
                 exhaustion, got: {logs}"
            );
            assert!(
                !logs.contains("Raise --num-conversations"),
                "the streaming walk never truncated, so the cap is not the remedy, \
                 got: {logs}"
            );
        }
    }

    fn synthetic_spec(value: serde_json::Value) -> SyntheticDatasetSpec {
        serde_json::from_value(value).unwrap()
    }

    /// The oracle types the video-audio sample rate as `Field(ge=8.0, le=96.0)`
    /// kHz (`config/dataset/video.py`). `khz_to_hz` alone accepts any positive value, so the
    /// lowering must refuse a rate outside the contract rather than encode
    /// audio the oracle rejects (pinned ai-dynamo/aiperf @ a56e9873).
    #[test]
    fn synthetic_video_refuses_a_sample_rate_outside_the_khz_contract() {
        fn check(rate: f64) -> Result<()> {
            let mut spec = synthetic_spec(json!({
                "entries": 1,
                "video": {
                    "batch_size": 1,
                    "duration": 1.0,
                    "fps": 4,
                    "width": 640,
                    "height": 480,
                    "format": "webm",
                    "codec": "libvpx-vp9",
                    "synth_type": "moving_shapes",
                    "audio": {"channels": 1, "depth": 16, "sample_rate": 44.1}
                }
            }));
            spec.video.as_mut().unwrap().audio.sample_rate = rate;
            synthetic_config(&spec).map(|_| ())
        }

        for rate in [8.0, 16.0, 44.1, 48.0, 96.0] {
            check(rate)
                .unwrap_or_else(|error| panic!("rate {rate} kHz is in the contract: {error}"));
        }
        // Positive rates outside [8, 96] kHz are the discriminating cases:
        // `khz_to_hz` alone accepts every positive value; lowering must also
        // enforce the supported encoder range.
        for rate in [7.9, 96.1, 200.0] {
            let error =
                check(rate).expect_err("a positive rate outside [8, 96] kHz must be refused");
            assert!(
                error.to_string().contains("[8, 96] kHz"),
                "rate {rate}: {error}"
            );
        }
        // Zero and non-finite rates were already refused by `khz_to_hz`; keep
        // them pinned so the range check does not regress into accepting them.
        for rate in [0.0, f64::NAN, f64::INFINITY] {
            check(rate).expect_err("a non-positive or non-finite rate must be refused");
        }
    }

    /// The marker cost the builtin (`o200k_base`) tokenizer yields for `target`,
    /// computed by the estimator under test.
    fn marker_cost(target: CacheBustTarget) -> usize {
        estimate_marker_token_cost(target, &TiktokenTokenizer::builtin(), MARKER_TOKEN_SAMPLES)
            .unwrap()
    }

    /// Recompute the oracle's estimator arithmetic from the tokenizer directly:
    /// mean over the eight `"estimator"` markers, rounded ties-to-even.
    fn direct_marker_cost(target: CacheBustTarget) -> usize {
        let tokenizer = TiktokenTokenizer::builtin();
        let total: usize = (0..MARKER_TOKEN_SAMPLES)
            .map(|index| {
                let index = index as i64;
                let marker = build_cache_bust_marker(
                    "estimator",
                    index,
                    index,
                    &format!("estimator-{index}"),
                    target,
                )
                .unwrap();
                tokenizer.encode(&marker).unwrap().len()
            })
            .sum();
        (total as f64 / MARKER_TOKEN_SAMPLES as f64).round_ties_even() as usize
    }

    /// The authored `cache_bust.target` reaches the budget through
    /// `build_synthetic_dataset` itself: dropping or reordering the wiring call
    /// would leave every routing test below green while the real builder
    /// stopped compensating.
    #[tokio::test]
    async fn build_synthetic_dataset_budgets_the_authored_cache_bust_target() {
        let models: ModelsSpec = serde_json::from_value(json!({
            "strategy": "round_robin",
            "items": [{"name": "mock-model"}]
        }))
        .unwrap();
        let registry = builtin_dataset_formats();
        let spec = synthetic_spec(json!({
            "entries": 1,
            "random_seed": 17,
            "turns": {"value": 2.0},
            "prompts": {"isl": {"value": 20.0}, "cache_bust": {"target": "first_turn_prefix"}},
        }));
        let dataset = build_synthetic_dataset(
            &spec,
            SyntheticDatasetBuildContext {
                cancellation: None,
                dataset_formats: &registry,
                models: &models,
                rng_root: RngRoot::new(Some(17)),
                tokenizer: &TiktokenTokenizer::builtin(),
                rankings: false,
                media_generator_factory: Arc::new(
                    crate::dataset::synthesis::generator::NativeSyntheticMediaGeneratorFactory::default(),
                ),
                prompt_budget: Default::default(),
                requires_raw_token_ids: false,
                token_context_policy: aiperf_core::endpoints::TokenContextPolicy::None,
                load_timing: None,
            },
        )
        .await
        .unwrap();
        let lengths: Vec<_> = dataset.conversations()[0]
            .turns
            .iter()
            .map(|turn| turn.input_tokens)
            .collect();
        // `o200k_base` adds no special tokens, so the first turn loses exactly
        // the marker cost and the second turn keeps the full ISL.
        assert_eq!(
            lengths,
            [
                Some(20u64 - marker_cost(CacheBustTarget::FirstTurnPrefix) as u64),
                Some(20)
            ]
        );
    }

    /// The estimator really tokenizes the oracle's sample markers with the run's
    /// tokenizer: on a real tokenizer its result is exactly the mean of the
    /// per-marker token counts.
    #[test]
    fn marker_cost_matches_the_real_tokenizer_mean() {
        for target in [
            CacheBustTarget::SystemPrefix,
            CacheBustTarget::SystemSuffix,
            CacheBustTarget::FirstTurnPrefix,
            CacheBustTarget::FirstTurnSuffix,
        ] {
            assert_eq!(
                marker_cost(target),
                direct_marker_cost(target),
                "{target:?}"
            );
        }
    }

    /// Oracle `BaseDatasetComposer._init_isl_compensation` routing: a
    /// `FIRST_TURN_*` marker is charged to the first user turn and leaves the
    /// shared system prompt at its configured length.
    #[test]
    fn first_turn_targets_charge_the_first_turn_only() {
        for target in [
            CacheBustTarget::FirstTurnPrefix,
            CacheBustTarget::FirstTurnSuffix,
        ] {
            let spec = synthetic_spec(json!({
                "entries": 1,
                "prompts": {"isl": {"value": 20.0}, "cache_bust": {"target": target.as_snake_str()}},
                "prefix_prompts": {"shared_system_length": 200},
            }));
            let mut synthetic = synthetic_config(&spec).unwrap();
            let mut budget = PromptBudget::default();
            budget_cache_bust_marker(
                &spec,
                &TiktokenTokenizer::builtin(),
                &mut budget,
                &mut synthetic,
            )
            .unwrap();
            let expected = marker_cost(target);
            assert!(expected > 0, "the marker must cost something");
            assert_eq!(budget.overhead_tokens(0), expected, "{target:?}");
            assert_eq!(budget.overhead_tokens(1), 0, "{target:?}");
            assert_eq!(
                synthetic.prefixes.shared_system_tokens,
                Some(200),
                "{target:?}"
            );
        }
    }

    /// A `SYSTEM_*` marker that lands on the synthetic shared system prompt is
    /// absorbed by regenerating that prompt shorter, not by shrinking the user
    /// turn — charging both would double-debit the marker.
    #[test]
    fn system_targets_shrink_the_shared_system_prompt_instead() {
        for target in [CacheBustTarget::SystemPrefix, CacheBustTarget::SystemSuffix] {
            let spec = synthetic_spec(json!({
                "entries": 1,
                "prompts": {"isl": {"value": 20.0}, "cache_bust": {"target": target.as_snake_str()}},
                "prefix_prompts": {"shared_system_length": 200},
            }));
            let mut synthetic = synthetic_config(&spec).unwrap();
            let mut budget = PromptBudget::default();
            budget_cache_bust_marker(
                &spec,
                &TiktokenTokenizer::builtin(),
                &mut budget,
                &mut synthetic,
            )
            .unwrap();
            let expected = marker_cost(target);
            assert_eq!(
                synthetic.prefixes.shared_system_tokens,
                Some(200 - expected),
                "{target:?}"
            );
            assert_eq!(budget.overhead_tokens(0), 0, "{target:?}");
        }
    }

    /// Oracle `test_marker_larger_than_shared_system_floors_at_one`.
    #[test]
    fn shared_system_prompt_floors_at_one_token() {
        let spec = synthetic_spec(json!({
            "entries": 1,
            "prompts": {"isl": {"value": 20.0}, "cache_bust": {"target": "system_prefix"}},
            "prefix_prompts": {"shared_system_length": 2},
        }));
        let mut synthetic = synthetic_config(&spec).unwrap();
        let mut budget = PromptBudget::default();
        budget_cache_bust_marker(
            &spec,
            &TiktokenTokenizer::builtin(),
            &mut budget,
            &mut synthetic,
        )
        .unwrap();
        assert_eq!(synthetic.prefixes.shared_system_tokens, Some(1));
        assert_eq!(budget.overhead_tokens(0), 0);
    }

    /// A verbatim `--system-prompt` fills the same system slot but has no target
    /// length to shrink, so a `SYSTEM_*` marker stays additive there and must
    /// not also be charged to the user turn (the oracle's
    /// `has_custom_system_prompt` branch).
    #[test]
    fn verbatim_system_prompt_absorbs_a_system_marker_without_a_budget() {
        let spec = synthetic_spec(json!({
            "entries": 1,
            "system_prompt": "you are a helpful assistant",
            "prompts": {"isl": {"value": 20.0}, "cache_bust": {"target": "system_prefix"}},
        }));
        let mut synthetic = synthetic_config(&spec).unwrap();
        let mut budget = PromptBudget::default();
        budget_cache_bust_marker(
            &spec,
            &TiktokenTokenizer::builtin(),
            &mut budget,
            &mut synthetic,
        )
        .unwrap();
        assert_eq!(synthetic.prefixes.shared_system_tokens, None);
        assert_eq!(budget.overhead_tokens(0), 0);
    }

    /// `SYSTEM_*` with no system message at all falls back to the first user
    /// turn, matching the request-time marker placement.
    #[test]
    fn system_target_without_a_system_prompt_charges_the_first_turn() {
        let spec = synthetic_spec(json!({
            "entries": 1,
            "prompts": {"isl": {"value": 20.0}, "cache_bust": {"target": "system_suffix"}},
        }));
        let mut synthetic = synthetic_config(&spec).unwrap();
        let mut budget = PromptBudget::default();
        budget_cache_bust_marker(
            &spec,
            &TiktokenTokenizer::builtin(),
            &mut budget,
            &mut synthetic,
        )
        .unwrap();
        assert_eq!(
            budget.overhead_tokens(0),
            marker_cost(CacheBustTarget::SystemSuffix)
        );
        assert_eq!(budget.overhead_tokens(1), 0);
    }

    /// Warmup-isolation markers are never on a profiling request, so they cost
    /// nothing; `none` disables the marker entirely.
    #[test]
    fn warmup_isolation_and_none_targets_charge_nothing() {
        for target in [
            "warmup_isolation_system",
            "warmup_isolation_first_turn",
            "none",
        ] {
            let spec = synthetic_spec(json!({
                "entries": 1,
                "prompts": {"isl": {"value": 20.0}, "cache_bust": {"target": target}},
                "prefix_prompts": {"shared_system_length": 200},
            }));
            let mut synthetic = synthetic_config(&spec).unwrap();
            let mut budget = PromptBudget::default();
            budget_cache_bust_marker(
                &spec,
                &TiktokenTokenizer::builtin(),
                &mut budget,
                &mut synthetic,
            )
            .unwrap();
            assert_eq!(budget.overhead_tokens(0), 0, "{target}");
            assert_eq!(
                synthetic.prefixes.shared_system_tokens,
                Some(200),
                "{target}"
            );
        }
    }

    /// The compensation composes with the chat-template budget rather than
    /// replacing it.
    #[test]
    fn marker_budget_composes_with_an_existing_prompt_budget() {
        use crate::dataset::synthesis::prompt_budget::ChatTemplateOverhead;

        let spec = synthetic_spec(json!({
            "entries": 1,
            "prompts": {"isl": {"value": 20.0}, "cache_bust": {"target": "first_turn_prefix"}},
        }));
        let mut synthetic = synthetic_config(&spec).unwrap();
        let mut budget = PromptBudget::default().with(Arc::new(ChatTemplateOverhead {
            per_request_fixed: 3,
            per_message_wrap: 5,
        }));
        budget_cache_bust_marker(
            &spec,
            &TiktokenTokenizer::builtin(),
            &mut budget,
            &mut synthetic,
        )
        .unwrap();
        assert_eq!(
            budget.overhead_tokens(0),
            8 + marker_cost(CacheBustTarget::FirstTurnPrefix)
        );
        assert_eq!(budget.overhead_tokens(1), 5);
    }

    /// An omitted format is the default invocation — `aiperf profile
    /// --input-file rows.jsonl.gz` with no `--custom-dataset-type` — and
    /// `dataset_input.rs` defaults it to an empty string, so auto-detection
    /// probes the source. That probe failure must keep the decoder cause in
    /// the `anyhow` chain: flattening it into the message via `Display`
    /// printed a bare "dataset I/O error" and dropped both the gzip framing
    /// and the corruption detail the whole-file/streaming readers now name.
    ///
    /// A dataset build failure is a run-terminal preparation failure, which the
    /// coordinator renders inline with `format!("{error:#}")`
    /// (`aiperf_engine::runtime::coordinator`), so the assertions read that
    /// render. `to_string()` would see only the outermost context.
    ///
    /// The body runs in a child with `AIPERF_DATASET_MAX_DECODED_BYTES` unset:
    /// the probe reads that process-global ceiling, and a malformed ambient
    /// value would refuse the corpus before it is decoded.
    #[tokio::test]
    async fn auto_detected_corrupt_gzip_keeps_the_decoder_cause() {
        use std::io::Write;

        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(auto_detected_corrupt_gzip_keeps_the_decoder_cause)
            ),
            &[("AIPERF_DATASET_MAX_DECODED_BYTES", None)],
        ) {
            return;
        }

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.jsonl.gz");
        // A complete deflate body with the 8-byte trailer cut short: the body
        // decodes and the trailer read fails with `UnexpectedEof`, which is the
        // shape a truncated download produces.
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(b"{\"text\":\"a\"}\n").unwrap();
        let mut truncated = encoder.finish().unwrap();
        truncated.truncate(truncated.len() - 6);
        std::fs::write(&path, &truncated).unwrap();

        // `format` is deliberately absent: this is structural auto-detection,
        // not an explicit loader selection.
        let spec: FileDatasetSpec = serde_json::from_value(json!({
            "path": path.to_str().unwrap(),
        }))
        .unwrap();
        let registry = builtin_dataset_formats();
        let models: ModelsSpec = serde_json::from_value(json!({
            "strategy": "round_robin",
            "items": [{"name": "test-model"}]
        }))
        .unwrap();
        let tokenizer = TiktokenTokenizer::builtin();
        let error = match build_file_dataset_with_format(
            &spec,
            FileDatasetBuildContext {
                dataset_formats: &registry,
                models: &models,
                run_rng_root: RngRoot::new(Some(1)),
                tokenizer: &tokenizer,
                trace_prompt_storage: Arc::new(
                    crate::dataset::loaders::compose::MaterializedTracePromptStorage,
                ),
                inline_message_lowerer: None,
                requires_raw_token_ids: false,
                requires_inline_media: false,
                token_context_policy: aiperf_core::endpoints::TokenContextPolicy::None,
                endpoint_extra: None,
                consumes_system_message: false,
                trace_window: Default::default(),
                load_timing: None,
                media_resolver: None,
            },
        )
        .await
        {
            Ok(_) => panic!("a truncated gzip corpus must not auto-detect"),
            Err(error) => error,
        };

        let rendered = format!("{error:#}");
        assert!(
            rendered.contains("rows.jsonl.gz"),
            "the source path is missing from the rendered chain: {rendered}"
        );
        // The path alone does not discriminate: the outer context already
        // embeds the source label, which for a path source is the path. Only
        // the decoder's own message proves the cause stayed in the chain.
        assert!(
            rendered.contains("gzip dataset") && rendered.contains("could not be decoded"),
            "the decoder cause is missing from the rendered chain: {rendered}"
        );
        // Adding the cause must not replace the remedy: the user still learns
        // that naming the format explicitly would help.
        assert!(
            rendered.contains("--custom-dataset-type"),
            "the explicit-format remedy is missing: {rendered}"
        );
    }

    /// A hosted caller's resolver never performs I/O, while `hf_asr`'s loader
    /// reads audio itself and never consults a resolver. Auto-detection can
    /// select that format for a document that never spelled one, so the refusal
    /// keys on the *selected* name; the path below does not exist, so any read
    /// attempt would surface as a different failure.
    #[tokio::test]
    async fn auto_detected_asr_is_refused_before_its_loader_reads_audio() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.jsonl");
        std::fs::write(
            &path,
            format!(
                "{}\n",
                json!({
                    "type": "hf_asr",
                    "__aiperf_hf_asr": true,
                    "audio": {"path": "/not/read/hosted-audio.wav"}
                })
            ),
        )
        .unwrap();
        // `format` is deliberately absent: this is the structural auto-detection
        // route, not an explicit loader selection.
        let spec: FileDatasetSpec =
            serde_json::from_value(json!({"path": path.to_str().unwrap()})).unwrap();
        let registry = builtin_dataset_formats();
        let models: ModelsSpec = serde_json::from_value(json!({
            "strategy": "round_robin",
            "items": [{"name": "test-model"}]
        }))
        .unwrap();
        let tokenizer = TiktokenTokenizer::builtin();
        let result = build_file_dataset_with_format(
            &spec,
            FileDatasetBuildContext {
                dataset_formats: &registry,
                models: &models,
                run_rng_root: RngRoot::new(Some(1)),
                tokenizer: &tokenizer,
                trace_prompt_storage: Arc::new(
                    crate::dataset::loaders::compose::MaterializedTracePromptStorage,
                ),
                inline_message_lowerer: None,
                requires_raw_token_ids: false,
                requires_inline_media: false,
                token_context_policy: aiperf_core::endpoints::TokenContextPolicy::None,
                endpoint_extra: None,
                consumes_system_message: false,
                trace_window: Default::default(),
                load_timing: None,
                media_resolver: Some(Arc::new(crate::hosted::media::HostedMediaResolver)),
            },
        )
        .await;
        let error = match result {
            Ok(_) => panic!("auto-detected hf_asr must be refused before its loader reads audio"),
            Err(error) => error,
        };
        let rendered = format!("{error:#}");
        assert!(
            rendered.contains("hf_asr"),
            "the refusal did not name the auto-detected format: {rendered}"
        );
    }

    #[tokio::test]
    async fn authored_file_wrap_policy_preserves_reuse_and_synthesis_refusals() {
        for format in ["single_turn", "multi_turn", "random_pool"] {
            for explicit_format in [false, true] {
                for (wrap, multiplier, refusal) in [
                    (None, 1.0, None),
                    (Some(true), 1.0, None),
                    (Some(false), 1.0, Some("--no-allow-dataset-wrap")),
                    (Some(true), 2.0, Some("trace synthesis is not supported")),
                ] {
                    let record = if format == "multi_turn" {
                        json!({"type":format,"turns":[{"text":"hello"}]})
                    } else {
                        json!({"type":format,"text":"hello"})
                    };
                    let mut authored = json!({"records":[record],"entries":1});
                    if explicit_format {
                        authored["format"] = json!(format);
                    }
                    if let Some(wrap) = wrap {
                        authored["synthesis"] = json!({
                            "speedup_ratio":1.0, "prefix_len_multiplier":1.0,
                            "prefix_root_multiplier":1, "prompt_len_multiplier":multiplier,
                            "output_len_multiplier":1.0, "allow_dataset_wrap":wrap
                        });
                    }
                    let spec: FileDatasetSpec = serde_json::from_value(authored).unwrap();
                    let registry = builtin_dataset_formats();
                    let models: ModelsSpec = serde_json::from_value(json!({
                        "strategy":"round_robin", "items":[{"name":"test-model"}]
                    }))
                    .unwrap();
                    let tokenizer = TiktokenTokenizer::builtin();
                    let result = build_file_dataset_with_format(
                        &spec,
                        FileDatasetBuildContext {
                            dataset_formats: &registry,
                            models: &models,
                            run_rng_root: RngRoot::new(Some(1)),
                            tokenizer: &tokenizer,
                            trace_prompt_storage: Arc::new(
                                crate::dataset::loaders::compose::MaterializedTracePromptStorage,
                            ),
                            inline_message_lowerer: None,
                            requires_raw_token_ids: false,
                            requires_inline_media: false,
                            token_context_policy: aiperf_core::endpoints::TokenContextPolicy::None,
                            endpoint_extra: None,
                            consumes_system_message: false,
                            trace_window: Default::default(),
                            load_timing: None,
                            media_resolver: None,
                        },
                    )
                    .await;
                    if let Some(refusal) = refusal {
                        let error = match result {
                            Ok(_) => panic!("unsupported synthesis must fail"),
                            Err(error) => format!("{error:#}"),
                        };
                        assert!(error.contains(refusal) && error.contains(format), "{error}");
                        if wrap == Some(false) {
                            assert!(error.contains("may be reused"), "{error}");
                        }
                    } else {
                        let (dataset, selected) = result.unwrap();
                        assert_eq!(selected, format);
                        assert_eq!(dataset.conversations().len(), 1);
                    }
                }
            }
        }
    }
}
