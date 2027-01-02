// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Synthetic conversation and rankings formats.
//!
//! Prompt generation, paired ISL/OSL sampling,
//! reusable prefixes, per-session context, multimodal batches, turn delays, and
//! final model/max-token selection are all resolved before the pool is frozen.
//! Token-native composition uses a no-decode branch: exact IDs enter the segment
//! arena directly and no temporary text payload is constructed.

use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::rng::{ConfiguredRandomGenerator, RandomGenerator, RngRoot, SamplingDistribution};
use async_trait::async_trait;
use smallvec::SmallVec;

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::loader::{DatasetLoader, DatasetProbe, DatasetSource, LoadConfig, RawRow};
use crate::dataset::loaders::compose::{ComposeConfig, Composer, SessionIdGenerator};
use crate::dataset::model::{ContentGroup, Conversation, Turn};
use crate::dataset::synthesis::generator::{
    SyntheticDatasetConfig, SyntheticMediaGenerator, SyntheticPrefixConfig, SyntheticPromptConfig,
};
use crate::dataset::synthesis::prompt::{GeneratedPrompt, PromptGenerator};
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::segment::MediaKind;

/// Pure synthetic source marker loader.
#[derive(Debug, Clone, Copy, Default)]
pub struct SyntheticDatasetLoader;

/// Synthetic multimodal conversation composer.
#[derive(Debug, Clone, Copy, Default)]
pub struct SyntheticComposer;

/// Pure synthetic rankings source marker loader.
#[derive(Debug, Clone, Copy, Default)]
pub struct SyntheticRankingsDatasetLoader;

/// Synthetic query/passage rankings composer.
#[derive(Debug, Clone, Copy, Default)]
pub struct SyntheticRankingsComposer;

#[async_trait]
impl DatasetLoader for SyntheticDatasetLoader {
    fn name(&self) -> &str {
        "synthetic"
    }

    fn can_load(&self, probe: &DatasetProbe) -> bool {
        probe
            .value
            .as_ref()
            .and_then(|value| value.get("__aiperf_synthetic"))
            .and_then(serde_json::Value::as_bool)
            == Some(true)
    }

    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        require_inline_synthetic_source(&config.source)?;
        Ok(Vec::new())
    }

    fn preferred_sampling_strategy(&self) -> &str {
        "sequential"
    }
}

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::loaders::BuiltinDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "SyntheticDatasetLoader",
        },
        id: "synthetic",
        registration_order: 1,
        register: |registry| registry.register_declared(
            "synthetic",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(SyntheticDatasetLoader),
                ::std::sync::Arc::new(SyntheticComposer),
            )
        ),
    }
);

#[async_trait]
impl DatasetLoader for SyntheticRankingsDatasetLoader {
    fn name(&self) -> &str {
        "synthetic_rankings"
    }

    fn can_load(&self, probe: &DatasetProbe) -> bool {
        probe
            .value
            .as_ref()
            .and_then(|value| value.get("__aiperf_synthetic_rankings"))
            .and_then(serde_json::Value::as_bool)
            == Some(true)
    }

    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        require_inline_synthetic_source(&config.source)?;
        Ok(Vec::new())
    }

    fn preferred_sampling_strategy(&self) -> &str {
        "sequential"
    }
}

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::loaders::BuiltinDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "SyntheticRankingsDatasetLoader",
        },
        id: "synthetic_rankings",
        registration_order: 0,
        register: |registry| registry.register_declared(
            "synthetic_rankings",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(SyntheticRankingsDatasetLoader),
                ::std::sync::Arc::new(SyntheticRankingsComposer),
            )
        ),
    }
);

impl Composer for SyntheticComposer {
    fn compose(
        &self,
        _rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        _programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
    ) -> Result<Vec<Conversation>> {
        config.check_cancellation()?;
        let shape = config.synthetic_config.as_ref().ok_or_else(|| {
            DatasetError::Validation(
                "synthetic format requires ComposeConfig.synthetic_config".into(),
            )
        })?;
        validate_shape(shape)?;
        validate_raw_token_shape(config, shape)?;

        let prompt = shape
            .prompts
            .as_ref()
            .filter(|prompt| prompt.input_tokens.expected_value() > 0.0);
        let mut prompt_generator = if prompt.is_some() || has_prefixes(&shape.prefixes) {
            Some(config.prompt_generator.create(tokenizer, config.rng_root)?)
        } else {
            None
        };
        // The oracle draws prefix-pool selection on the corpus's prefix
        // stream: `dataset.prompt.prefix` for the sonnet/random corpora
        // (`PromptGenerator._random_prefix_index`) and
        // `dataset.coding_content.prefix` for the coding corpus
        // (`CodingContentGenerator._random_prefix_index`).
        let prompt_streams = config.prompt_generator.prompt_stream_namespaces();
        let mut prefix_rng: ConfiguredRandomGenerator =
            config.rng_root.derive_generator(prompt_streams.prefix);
        // The oracle generates the shared system prompt inside
        // `PromptGenerator.__init__`, before the prefix pool
        // (`initialize_prefix_pool`) draws from the same corpus stream.
        let generated_system = if let Some(tokens) = shape.prefixes.shared_system_tokens {
            let generator = prompt_generator.as_mut().ok_or_else(|| {
                DatasetError::Validation("synthetic context prompts require a tokenizer".into())
            })?;
            Some(generated_context(generator.as_mut(), tokens)?)
        } else {
            None
        };
        let prefix_pool = if shape.prefixes.pool_size.is_some() {
            let generator = prompt_generator.as_mut().ok_or_else(|| {
                DatasetError::Validation("synthetic prefixes require a tokenizer".into())
            })?;
            build_prefix_pool(
                &shape.prefixes,
                generator.as_mut(),
                config.requires_raw_token_ids,
                config,
            )?
        } else {
            Vec::new()
        };
        let mut prefix_reuse =
            prompt.and_then(|prompt| PrefixReuse::from_prompt(prompt, config.rng_root));

        let mut image_generator = shape
            .images
            .as_ref()
            .filter(|image| image_enabled(image) && image.batch_size > 0)
            .map(|image| config.media_generator_factory.image(image, config.rng_root))
            .transpose()?;
        let mut audio_generator = shape
            .audio
            .as_ref()
            .filter(|audio| audio_enabled(audio) && audio.batch_size > 0)
            .map(|audio| config.media_generator_factory.audio(audio, config.rng_root))
            .transpose()?;
        let mut video_generator = shape
            .video
            .as_ref()
            .filter(|video| video_enabled(video) && video.batch_size > 0)
            .map(|video| config.media_generator_factory.video(video, config.rng_root))
            .transpose()?;

        let mut turn_rng = component_rng(
            config.rng_root,
            aiperf_core::rng::namespace::COMPOSER_CONVERSATION_TURN_COUNT,
        );
        let mut delay_rng = component_rng(
            config.rng_root,
            aiperf_core::rng::namespace::COMPOSER_CONVERSATION_TURN_DELAY,
        );
        // The oracle's `SequenceLengthDistribution` samples on the derived
        // `models.sequence.distribution` stream; derivation is
        // order-independent, so deriving at compose start matches the
        // oracle's lazy first-sample derivation.
        let mut sequence_length_rng = component_rng(
            config.rng_root,
            aiperf_core::rng::namespace::MODELS_SEQUENCE_DISTRIBUTION,
        );
        // The oracle's `RangeRatioDistribution` draws every non-cached pair —
        // the preseed cache covers only the RANDOM corpus — on the derived
        // `models.range_ratio.distribution` numpy PCG64 stream, for both
        // reference styles; SGLang overrides only the preseed algorithm. Like
        // the preseed reference stream, this stays on the Python-compatible
        // backend regardless of the configured runtime backend.
        let mut range_ratio_rng: aiperf_core::rng::PythonRandomGenerator = config
            .rng_root
            .derive_generator(aiperf_core::rng::namespace::MODELS_RANGE_RATIO_DISTRIBUTION);
        // The plain (non-sequence-distribution) ISL draw belongs to the
        // corpus's length stream: the oracle samples it inside the
        // generator's `calculate_num_tokens`, which draws on
        // `dataset.prompt.length` or `dataset.coding_content.length`.
        let mut isl_rng = component_rng(config.rng_root, prompt_streams.length);
        // Mirrors `SyntheticDatasetComposer.__init__`:
        // the turn-count mean is truncated to an integer once, up front, and only a `Normal`
        // distribution contributes a nonzero stddev (`_stddev_int` returns 0 otherwise), which
        // forces the deterministic `round(mean)` branch of `sample_positive_normal_integer` for
        // every other distribution shape.
        let turn_mean = (shape.turns.expected_value().trunc() as i64).max(1);
        let turn_stddev = shape.turns.stddev_int();
        // Python keeps `_turn_delay_mean` as a float in `__init__`, gates on that raw
        // float (`if not is_first and self._turn_delay_mean > 0`), and only truncates
        // it via `int(self._turn_delay_mean)` for the sampler call inside the branch.
        // A sub-1.0 configured mean (e.g. 0.3) must
        // still gate `True` and sample with a truncated mean of 0 -- `_stddev_int`
        // guarantees a nonzero stddev only for a `Normal` distribution, so a zero mean
        // with a zero stddev still yields `sample_positive_normal_integer`'s `max(1,
        // round(mean))` floor of 1, a real nonzero delay. Gating on the already-
        // truncated mean instead would wrongly skip the delay for any such config.
        let turn_delay_mean_raw = shape.turn_delay_ms.expected_value();
        let turn_delay_mean = turn_delay_mean_raw.trunc() as i64;
        let turn_delay_stddev = shape.turn_delay_ms.stddev_int();
        let mut finalizer = config.finalizer()?;
        let mut conversations = Vec::with_capacity(shape.entries);
        let mut random_range_ordinal = 0_usize;
        let mut has_warned_random_range_exhausted = false;

        for conversation_index in 0..shape.entries {
            config.check_cancellation()?;
            let mut conversation = Conversation::new(session_ids.next_id());
            if config.requires_raw_token_ids {
                conversation.context_mode =
                    config.stamped_context_mode(config.default_context_mode);
            }
            let mut parent = None;
            let system = config
                .shared_system_prompt
                .as_deref()
                .or(generated_system.as_deref());
            if let Some(system) = system {
                conversation.system =
                    Some(intern_text(segments, parent, "system", system, tokenizer)?);
                parent = conversation.system;
            }
            // Generated user-context prompts are drawn after every
            // conversation's turns (oracle `_finalize_conversations`) and
            // injected below.
            if let Some(context) = config.user_context_prompts.get(conversation_index) {
                conversation.user_context =
                    Some(intern_text(segments, parent, "user", context, tokenizer)?);
                parent = conversation.user_context;
            }

            let turns = turn_rng
                .sample_positive_normal_integer(turn_mean as f64, turn_stddev as f64)
                .map_err(|error| DatasetError::Validation(error.to_string()))?;
            // Inclusive `min:`/`max:` on the turn distribution, applied after
            // the oracle draw so the stream is unchanged; at least one turn,
            // so bounds admitting no positive count are rejected.
            let turns = shape
                .turns
                .clamp_drawn_int(turns, 0, 1)
                .map_err(|error| DatasetError::Validation(format!("turn count: {error}")))?;
            let turns = usize::try_from(turns).map_err(|_| {
                DatasetError::Validation(format!("sampled turn count {turns} exceeds usize"))
            })?;
            for turn_index in 0..turns {
                config.check_cancellation()?;
                // The oracle leaves `Turn.role` unset on synthetic turns
                // (`Turn()`); endpoints default it to "user" at dispatch.
                let mut turn = Turn::default();
                if turn_index > 0 && turn_delay_mean_raw > 0.0 {
                    let delay = delay_rng
                        .sample_positive_normal_integer(
                            turn_delay_mean as f64,
                            turn_delay_stddev as f64,
                        )
                        .map_err(|error| DatasetError::Validation(error.to_string()))?;
                    // Bounds are in the distribution's milliseconds, before
                    // the delay ratio scales the draw.
                    let delay = shape
                        .turn_delay_ms
                        .clamp_drawn_int(delay, 0, 0)
                        .map_err(|error| DatasetError::Validation(format!("turn delay: {error}")))?
                        as f64
                        * shape.turn_delay_ratio;
                    turn.delay_ms = Some(delay);
                }

                let paired_lengths = match &config.random_range_plan {
                    Some(crate::dataset::synthesis::random_range::RandomRangeDraws::Preseeded(
                        plan,
                    )) => {
                        let pair = if let Some(pair) = plan.pair(random_range_ordinal) {
                            pair
                        } else {
                            if !has_warned_random_range_exhausted {
                                tracing::warn!(
                                    component = "dataset.random_range",
                                    preseed_size = plan.inputs().len(),
                                    turn_ordinal = random_range_ordinal,
                                    "random range cache exhausted; falling back to deterministic sampling"
                                );
                                has_warned_random_range_exhausted = true;
                            }
                            plan.fallback_pair(&mut range_ratio_rng)?
                        };
                        random_range_ordinal = random_range_ordinal.saturating_add(1);
                        Some(pair)
                    }
                    Some(crate::dataset::synthesis::random_range::RandomRangeDraws::Live(
                        policy,
                    )) => Some(policy.live_pair(&mut range_ratio_rng)?),
                    None => config
                        .sequence_length_distribution
                        .as_ref()
                        .map(|distribution| distribution.sample(&mut sequence_length_rng))
                        .transpose()
                        .map_err(|error| DatasetError::Validation(error.to_string()))?,
                };
                if let Some((_, output)) = paired_lengths {
                    turn.max_tokens = Some(u32::try_from(output).map_err(|_| {
                        DatasetError::Validation(format!("sampled OSL {output} exceeds u32"))
                    })?);
                }

                if let Some(prompt) = prompt {
                    // Oracle `_generate_text_payloads`: the turn's ISL (paired
                    // exact length, or the
                    // `int(expected_value)` mean less the server's special tokens
                    // when positive) is reduced by the prompt budget's per-turn
                    // overhead and floored at 1 (0 when a pooled prefix carries
                    // the first turn). An unpaired ISL is then the mean of a
                    // `sample_positive_normal_integer(mean, int(stddev))` draw;
                    // non-Normal shapes contribute a zero stddev and collapse to
                    // their mean.
                    let floor = i64::from(turn_index != 0 || prefix_pool.is_empty());
                    let overhead = config.prompt_budget.overhead_tokens(turn_index) as i64;
                    let budgeted = |isl: i64| (isl - overhead).max(floor);
                    let mut isl_params = None;
                    let input_tokens = match paired_lengths {
                        Some((input, _)) => usize::try_from(budgeted(input)).map_err(|_| {
                            DatasetError::Validation(format!("sampled ISL {input} exceeds usize"))
                        })?,
                        None => {
                            let authored_mean = prompt.input_tokens.expected_value().trunc() as i64;
                            let mut mean = authored_mean;
                            if mean > 0 {
                                mean = (mean
                                    - i64::try_from(prompt.input_token_subtraction)
                                        .unwrap_or(i64::MAX))
                                .max(0);
                            }
                            let params = (budgeted(mean), prompt.input_tokens.stddev_int());
                            // `min:`/`max:` bound the authored length (the
                            // same units as the mean), so the clamp shifts
                            // the body draw by the tokens the request adds
                            // back: the per-turn overhead plus the server's
                            // special tokens. Derived from the deductions,
                            // not the floored mean, so a binding floor does
                            // not skew it.
                            let subtracted = if authored_mean > 0 {
                                i64::try_from(prompt.input_token_subtraction).unwrap_or(i64::MAX)
                            } else {
                                0
                            };
                            let shift = overhead.saturating_add(subtracted);
                            isl_params = Some((params, shift));
                            clamp_isl(
                                &prompt.input_tokens,
                                draw_isl(&mut isl_rng, params)?,
                                shift,
                                floor,
                            )?
                        }
                    };
                    let generator = prompt_generator.as_deref_mut().ok_or_else(|| {
                        DatasetError::Validation("synthetic prompts require a tokenizer".into())
                    })?;
                    if config.requires_raw_token_ids {
                        let token_ids = if let Some(reuse) = prefix_reuse.as_mut() {
                            reuse.prompt_token_ids(generator, input_tokens)?
                        } else {
                            let selected_prefix = (turn_index == 0 && !prefix_pool.is_empty())
                                .then(|| prefix_rng.choice(&prefix_pool).ok())
                                .flatten();
                            if let Some(prefix) = selected_prefix {
                                generator
                                    .generate_token_ids_with_prefix(input_tokens, &prefix.tokens)?
                            } else {
                                generator.generate_token_ids(input_tokens, &[], 1)?
                            }
                        };
                        turn.input_tokens = Some(token_ids.len() as u64);
                        let handle = segments.intern_token_ids(token_ids)?;
                        parent = Some(handle);
                        turn.body = Turn::dispatch_body(None, Some(handle), &[]);
                    } else if let Some(reuse) = prefix_reuse.as_mut() {
                        let mut handles = SmallVec::new();
                        for _ in 0..prompt.batch_size {
                            // Token-native reuse: the shared prefix and unique
                            // suffix are assembled as exact ids, so `input_tokens`
                            // is hit exactly and the decoded text carries a
                            // byte-identical leading run across warm prompts.
                            let tokens = reuse.prompt_tokens(generator, input_tokens)?;
                            turn.input_tokens = Some(
                                turn.input_tokens
                                    .unwrap_or(0)
                                    .checked_add(tokens.len() as u64)
                                    .ok_or_else(|| {
                                        DatasetError::Validation(
                                            "input token count overflow".into(),
                                        )
                                    })?,
                            );
                            let text = tokenizer.decode(&tokens)?;
                            // `text` is a decoded `String` and therefore
                            // already valid UTF-8.
                            let handle = segments.intern_text_str(
                                "user",
                                &text,
                                u32::try_from(tokens.len()).map_err(|_| {
                                    crate::dataset::error::DatasetError::Validation(
                                        "text token count exceeds u32".into(),
                                    )
                                })?,
                            )?;
                            parent = Some(handle);
                            handles.push(handle);
                        }
                        turn.content.push(ContentGroup {
                            kind: MediaKind::Text,
                            name: "text".into(),
                            handles,
                            uuids: SmallVec::new(),
                            intentional_empty: false,
                        });
                    } else {
                        let mut handles = SmallVec::new();
                        for batch_index in 0..prompt.batch_size {
                            // The oracle re-draws the ISL inside
                            // `PromptGenerator.generate` for every batch item.
                            let input_tokens = match isl_params {
                                Some((params, shift)) if batch_index > 0 => clamp_isl(
                                    &prompt.input_tokens,
                                    draw_isl(&mut isl_rng, params)?,
                                    shift,
                                    floor,
                                )?,
                                _ => input_tokens,
                            };
                            let selected_prefix = (turn_index == 0 && !prefix_pool.is_empty())
                                .then(|| prefix_rng.choice(&prefix_pool).ok())
                                .flatten();
                            let generated = if let Some(prefix) = selected_prefix {
                                generator.generate_with_prefix(input_tokens, &prefix.tokens)?
                            } else {
                                generator.generate(input_tokens, &[], 1)?
                            };
                            turn.input_tokens = Some(
                                turn.input_tokens
                                    .unwrap_or(0)
                                    .checked_add(generated.tokens.len() as u64)
                                    .ok_or_else(|| {
                                        DatasetError::Validation(
                                            "input token count overflow".into(),
                                        )
                                    })?,
                            );
                            // Retain the sampled prefix as standalone packed content;
                            // the full authored text remains one endpoint value.
                            if let Some(prefix) = selected_prefix {
                                // `prefix.text` is an owned `String`.
                                segments.intern_text_str(
                                    "user",
                                    &prefix.text,
                                    u32::try_from(prefix.tokens.len()).map_err(|_| {
                                        crate::dataset::error::DatasetError::Validation(
                                            "text token count exceeds u32".into(),
                                        )
                                    })?,
                                )?;
                            }
                            // `generated.text` is an owned `String`.
                            let handle = segments.intern_text_str(
                                "user",
                                &generated.text,
                                u32::try_from(generated.tokens.len()).map_err(|_| {
                                    crate::dataset::error::DatasetError::Validation(
                                        "text token count exceeds u32".into(),
                                    )
                                })?,
                            )?;
                            parent = Some(handle);
                            handles.push(handle);
                        }
                        turn.content.push(ContentGroup {
                            kind: MediaKind::Text,
                            name: "text".into(),
                            handles,
                            uuids: SmallVec::new(),
                            intentional_empty: false,
                        });
                    }
                }

                if let Some(generator) = image_generator.as_mut() {
                    append_media_batch(
                        &mut turn,
                        &mut parent,
                        segments,
                        generator.as_mut(),
                        shape.images.as_ref().map_or(0, |value| value.batch_size),
                        MediaKind::Image,
                        "image_url",
                    )?;
                } else if shape.images.as_ref().is_some_and(image_enabled) {
                    append_empty_media_batch(&mut turn, MediaKind::Image, "image_url");
                }
                if let Some(generator) = audio_generator.as_mut() {
                    append_media_batch(
                        &mut turn,
                        &mut parent,
                        segments,
                        generator.as_mut(),
                        shape.audio.as_ref().map_or(0, |value| value.batch_size),
                        MediaKind::Audio,
                        "input_audio",
                    )?;
                } else if shape.audio.as_ref().is_some_and(audio_enabled) {
                    turn.audio_duration_seconds = Some(0.0);
                    append_empty_media_batch(&mut turn, MediaKind::Audio, "input_audio");
                }
                if let Some(generator) = video_generator.as_mut() {
                    append_media_batch(
                        &mut turn,
                        &mut parent,
                        segments,
                        generator.as_mut(),
                        shape.video.as_ref().map_or(0, |value| value.batch_size),
                        MediaKind::Video,
                        "video_url",
                    )?;
                } else if shape.video.as_ref().is_some_and(video_enabled) {
                    append_empty_media_batch(&mut turn, MediaKind::Video, "video_url");
                }
                // Mirrors `_create_turn`:
                // Python logs a warning and continues with the empty `Turn` rather than
                // raising -- `validate_shape`'s `enabled` gate above already refuses a
                // config with every modality disabled, so this only guards a turn that
                // produced no content despite the shape nominally being enabled.
                if turn.content.is_empty() && turn.body.is_empty() {
                    tracing::warn!(
                        component = "dataset.synthetic.turn",
                        conversation_index,
                        turn_index,
                        "there were no synthetic payloads generated; enable at least one of \
                         prompt, image, audio, or video by setting the mean to a positive value"
                    );
                }
                finalizer.finalize_turn(&mut turn)?;
                conversation.turns.push(turn);
            }
            conversations.push(conversation);
            // Streaming build: each conversation's prompts/media are interned into
            // `segments` and its heavy intermediates dropped before the next, so a
            // throttled progress line is the only per-conversation work retained.
            crate::dataset::dataset::report_build_progress(
                "synthetic",
                conversation_index + 1,
                shape.entries,
            );
        }
        if let Some(tokens) = shape.prefixes.user_context_tokens {
            let generator = prompt_generator.as_mut().ok_or_else(|| {
                DatasetError::Validation("synthetic context prompts require a tokenizer".into())
            })?;
            for (conversation_index, conversation) in conversations.iter_mut().enumerate() {
                config.check_cancellation()?;
                if config
                    .user_context_prompts
                    .get(conversation_index)
                    .is_some()
                {
                    continue;
                }
                let context = generator.generate(tokens, &[], 1)?;
                crate::dataset::loaders::compose::inject_user_context(
                    conversation,
                    context,
                    tokenizer,
                    segments,
                )?;
            }
        }
        Ok(conversations)
    }
}

impl Composer for SyntheticRankingsComposer {
    fn compose(
        &self,
        _rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        _programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
    ) -> Result<Vec<Conversation>> {
        config.check_cancellation()?;
        let shape = config.synthetic_config.as_ref().ok_or_else(|| {
            DatasetError::Validation(
                "synthetic_rankings requires ComposeConfig.synthetic_config".into(),
            )
        })?;
        if shape.entries == 0 {
            return Err(DatasetError::Validation(
                "synthetic rankings entries must be positive".into(),
            ));
        }
        let rankings = shape.rankings.clone().unwrap_or_default();
        let mut generator = config.prompt_generator.create(tokenizer, config.rng_root)?;
        let mut count_rng = component_rng(
            config.rng_root,
            aiperf_core::rng::namespace::DATASET_RANKINGS_PASSAGES,
        );
        // The oracle derives `dataset.rankings.query.tokens` and
        // `dataset.rankings.passages.tokens` but never draws from them: query
        // and passage lengths come from the generator's
        // `calculate_num_tokens` on the corpus's length stream
        // (`dataset.prompt.length` for sonnet/random,
        // `dataset.coding_content.length` for coding).
        // Both draws must share one generator instance so the stream advances
        // in oracle order (query first, then each passage).
        let mut length_rng = component_rng(
            config.rng_root,
            config.prompt_generator.prompt_stream_namespaces().length,
        );
        let mut finalizer = config.finalizer()?;
        let mut conversations = Vec::with_capacity(shape.entries);
        for _ in 0..shape.entries {
            config.check_cancellation()?;
            let passage_count = usize::try_from(
                rankings
                    .passages
                    .sample_int(&mut count_rng)
                    .map_err(|error| DatasetError::Validation(error.to_string()))?,
            )
            .map_err(|_| DatasetError::Validation("passage count exceeds usize".into()))?;
            let query_tokens = usize::try_from(
                rankings
                    .query_tokens
                    .sample_int(&mut length_rng)
                    .map_err(|error| DatasetError::Validation(error.to_string()))?,
            )
            .map_err(|_| DatasetError::Validation("query length exceeds usize".into()))?;
            let query = generator.generate(query_tokens, &[], 1)?;
            // `query.text` is an owned `String`.
            let query_handle = segments.intern_text_str(
                "user",
                &query.text,
                u32::try_from(query.tokens.len()).map_err(|_| {
                    crate::dataset::error::DatasetError::Validation(
                        "text token count exceeds u32".into(),
                    )
                })?,
            )?;
            let mut passage_handles = SmallVec::new();
            let mut input_tokens = query_tokens as u64;
            for _ in 0..passage_count {
                config.check_cancellation()?;
                let length = usize::try_from(
                    rankings
                        .passage_tokens
                        .sample_int(&mut length_rng)
                        .map_err(|error| DatasetError::Validation(error.to_string()))?,
                )
                .map_err(|_| DatasetError::Validation("passage length exceeds usize".into()))?;
                let passage = generator.generate(length, &[], 1)?;
                // `passage.text` is an owned `String`.
                let handle = segments.intern_text_str(
                    "user",
                    &passage.text,
                    u32::try_from(passage.tokens.len()).map_err(|_| {
                        crate::dataset::error::DatasetError::Validation(
                            "text token count exceeds u32".into(),
                        )
                    })?,
                )?;
                passage_handles.push(handle);
                input_tokens = input_tokens.checked_add(length as u64).ok_or_else(|| {
                    DatasetError::Validation("ranking input token count overflow".into())
                })?;
            }
            // The oracle leaves `Turn.role` unset on synthetic turns
            // (`Turn()`); endpoints default it to "user" at dispatch.
            let mut turn = Turn {
                input_tokens: Some(input_tokens),
                content: smallvec::smallvec![
                    ContentGroup {
                        kind: MediaKind::Text,
                        name: "query".into(),
                        handles: smallvec::smallvec![query_handle],
                        uuids: SmallVec::new(),
                        intentional_empty: false,
                    },
                    ContentGroup {
                        kind: MediaKind::Text,
                        name: "passages".into(),
                        handles: passage_handles,
                        uuids: SmallVec::new(),
                        intentional_empty: false,
                    }
                ],
                ..Turn::default()
            };
            finalizer.finalize_turn(&mut turn)?;
            let mut conversation = Conversation::new(session_ids.next_id());
            conversation.turns.push(turn);
            conversations.push(conversation);
        }
        Ok(conversations)
    }
}

fn require_inline_synthetic_source(source: &DatasetSource) -> Result<()> {
    if matches!(source, DatasetSource::Inline(_)) {
        Ok(())
    } else {
        Err(DatasetError::Validation(
            "synthetic formats use an inline marker source and ComposeConfig.synthetic_config"
                .into(),
        ))
    }
}

fn image_enabled(image: &crate::dataset::synthesis::generator::SyntheticImageConfig) -> bool {
    image.width.expected_value() > 0.0 && image.height.expected_value() > 0.0
}

fn audio_enabled(audio: &crate::dataset::synthesis::generator::SyntheticAudioConfig) -> bool {
    audio.duration_seconds.expected_value() > 0.0
}

fn video_enabled(video: &crate::dataset::synthesis::generator::SyntheticVideoConfig) -> bool {
    video.dimensions_enabled && video.width > 0 && video.height > 0
}

fn validate_shape(shape: &SyntheticDatasetConfig) -> Result<()> {
    if shape.entries == 0 {
        return Err(DatasetError::Validation(
            "synthetic entries must be at least one".into(),
        ));
    }
    // Mirrors `SyntheticDatasetComposer.__init__`:
    // `self._turn_mean = max(1, int(_expected(dataset.turns)))`. Python never raises for a
    // sub-1.0 configured turn-count mean -- it silently clamps to 1 turn. `compose` already
    // applies the identical `.max(1)` clamp (`turn_mean` above) once the raw mean is truncated,
    // so a hard rejection here would refuse configurations Python accepts without complaint.
    if !shape.turn_delay_ratio.is_finite() || shape.turn_delay_ratio < 0.0 {
        return Err(DatasetError::Validation(
            "synthetic turn-delay ratio must be finite and non-negative".into(),
        ));
    }
    if shape
        .prompts
        .as_ref()
        .is_some_and(|prompt| prompt.batch_size == 0)
    {
        return Err(DatasetError::Validation(
            "synthetic prompt batch_size must be positive when prompts are enabled".into(),
        ));
    }
    if let Some(prompt) = shape.prompts.as_ref() {
        validate_prefix_reuse(prompt, &shape.prefixes)?;
    }
    let enabled = shape
        .prompts
        .as_ref()
        .is_some_and(|prompt| prompt.input_tokens.expected_value() > 0.0)
        || shape.images.as_ref().is_some_and(image_enabled)
        || shape.audio.as_ref().is_some_and(audio_enabled)
        || shape.video.as_ref().is_some_and(video_enabled);
    if !enabled {
        // Python all-inputs-disabled reference: ai-dynamo/aiperf @ a56e9873.
        // The all-inputs-disabled refusal names the configuration remedy, so
        // a user selecting `--isl 0` can identify and correct the cause. The
        // composer owns this shared diagnostic for every synthetic-load caller,
        // including config-completion requests; callers do not branch on its text.
        return Err(DatasetError::Validation(
            "all synthetic text, image, audio, and video inputs are disabled; enable at least \
             one of prompt, image, audio, or video by setting the mean to a positive value"
                .into(),
        ));
    }
    validate_prefixes(&shape.prefixes)
}

fn validate_raw_token_shape(config: &ComposeConfig, shape: &SyntheticDatasetConfig) -> Result<()> {
    if !config.requires_raw_token_ids {
        return Ok(());
    }
    let prompt = shape
        .prompts
        .as_ref()
        .filter(|prompt| prompt.input_tokens.expected_value() > 0.0)
        .ok_or_else(|| {
            DatasetError::Validation(
                "raw-token synthetic datasets require text prompts to be enabled".into(),
            )
        })?;
    if prompt.batch_size != 1 {
        return Err(DatasetError::Validation(
            "raw-token synthetic datasets require prompt batch_size=1".into(),
        ));
    }
    if shape.prefixes.shared_system_tokens.is_some()
        || shape.prefixes.user_context_tokens.is_some()
        || config.shared_system_prompt.is_some()
        || !config.user_context_prompts.is_empty()
    {
        return Err(DatasetError::Validation(
            "raw-token synthetic datasets do not support system or user-context text".into(),
        ));
    }
    if shape.images.as_ref().is_some_and(image_enabled)
        || shape.audio.as_ref().is_some_and(audio_enabled)
        || shape.video.as_ref().is_some_and(video_enabled)
    {
        return Err(DatasetError::Validation(
            "raw-token synthetic datasets do not support image, audio, or video inputs".into(),
        ));
    }
    Ok(())
}

fn validate_prefix_reuse(
    prompt: &crate::dataset::synthesis::generator::SyntheticPromptConfig,
    prefixes: &SyntheticPrefixConfig,
) -> Result<()> {
    if !(prompt.prefix_reuse_fraction.is_finite()
        && (0.0..=1.0).contains(&prompt.prefix_reuse_fraction))
    {
        return Err(DatasetError::Validation(
            "synthetic prompt prefix_reuse_fraction must be within [0, 1]".into(),
        ));
    }
    if !(prompt.prefix_reuse_ratio.is_finite() && (0.0..=1.0).contains(&prompt.prefix_reuse_ratio))
    {
        return Err(DatasetError::Validation(
            "synthetic prompt prefix_reuse_ratio must be within [0, 1]".into(),
        ));
    }
    if prompt.prefix_reuse_fraction > 0.0 && prefixes.pool_size.is_some() {
        return Err(DatasetError::Validation(
            "synthetic prompt prefix reuse and the reusable prefix pool are mutually exclusive"
                .into(),
        ));
    }
    Ok(())
}

fn validate_prefixes(prefixes: &SyntheticPrefixConfig) -> Result<()> {
    let pool = prefixes.pool_size.is_some() || prefixes.prefix_tokens.is_some();
    let context = prefixes.shared_system_tokens.is_some() || prefixes.user_context_tokens.is_some();
    if pool && context {
        return Err(DatasetError::Validation(
            "prefix pool and shared-system/user-context modes are mutually exclusive".into(),
        ));
    }
    if prefixes.pool_size.is_some() != prefixes.prefix_tokens.is_some() {
        return Err(DatasetError::Validation(
            "prefix pool_size and prefix_tokens must be configured together".into(),
        ));
    }
    if [
        prefixes.pool_size,
        prefixes.prefix_tokens,
        prefixes.shared_system_tokens,
        prefixes.user_context_tokens,
    ]
    .into_iter()
    .flatten()
    .any(|value| value == 0)
    {
        return Err(DatasetError::Validation(
            "synthetic prefix lengths and pool size must be positive".into(),
        ));
    }
    Ok(())
}

fn has_prefixes(prefixes: &SyntheticPrefixConfig) -> bool {
    prefixes.pool_size.is_some()
        || prefixes.shared_system_tokens.is_some()
        || prefixes.user_context_tokens.is_some()
}

fn build_prefix_pool(
    prefixes: &SyntheticPrefixConfig,
    generator: &mut dyn PromptGenerator,
    requires_raw_token_ids: bool,
    config: &ComposeConfig,
) -> Result<Vec<GeneratedPrompt>> {
    let (Some(size), Some(tokens)) = (prefixes.pool_size, prefixes.prefix_tokens) else {
        return Ok(Vec::new());
    };
    (0..size)
        .map(|_| {
            config.check_cancellation()?;
            if requires_raw_token_ids {
                Ok(GeneratedPrompt {
                    text: String::new(),
                    tokens: generator.generate_prefix_token_ids(tokens)?,
                })
            } else {
                generator.generate_prefix(tokens)
            }
        })
        .collect()
}

/// Deterministic shared-prefix targeting layered over the corpus block generator.
///
/// A configured share of prompts is steered onto a single reusable leading token
/// run so an upstream KV cache registers real prefix hits; the rest keep their
/// fully independent prompts. The reusable run is extended lazily and its already
/// materialized ids are never rewritten, so every reusing prompt exposes the same
/// leading token sequence no matter what input length it sampled. Because each
/// prompt is stitched together from concrete token ids, the requested
/// `input_tokens` target is met exactly.
struct PrefixReuse {
    /// Probability, in `[0, 1]`, that a prompt is steered onto the reusable run.
    fraction: f64,
    /// Portion of a reusing prompt's input length taken from the reusable run.
    ratio: f64,
    /// Selection stream deciding reuse, kept apart from the corpus sampling draw.
    decision: ConfiguredRandomGenerator,
    /// Reusable prefix ids, held stable once materialized so every hit lines up.
    shared: Vec<u32>,
}

impl PrefixReuse {
    /// Prepare reuse state when the prompt requests a non-zero reuse fraction.
    fn from_prompt(prompt: &SyntheticPromptConfig, root: RngRoot) -> Option<Self> {
        (prompt.prefix_reuse_fraction > 0.0).then(|| Self {
            fraction: prompt.prefix_reuse_fraction,
            ratio: prompt.prefix_reuse_ratio,
            decision: root.derive_generator("dataset.prompt.prefix.reuse"),
            shared: Vec::new(),
        })
    }

    /// Build one exact-length prompt, leading it with the reusable run for the
    /// deterministically selected reusing share of prompts.
    fn prompt_tokens(
        &mut self,
        generator: &mut dyn PromptGenerator,
        input_tokens: usize,
    ) -> Result<Vec<u32>> {
        if self.decision.random() >= self.fraction {
            return Ok(generator.generate(input_tokens, &[], 1)?.tokens);
        }
        let prefix_len = ((input_tokens as f64) * self.ratio).round() as usize;
        let prefix_len = prefix_len.min(input_tokens);
        self.grow_shared(generator, prefix_len)?;
        let mut tokens = self.shared[..prefix_len].to_vec();
        let suffix = input_tokens - prefix_len;
        if suffix > 0 {
            tokens.extend_from_slice(&generator.generate(suffix, &[], 1)?.tokens);
        }
        Ok(tokens)
    }

    /// Build one exact-length raw-token prompt under the same shared-prefix
    /// selection policy, never decoding the sampled ids to text.
    fn prompt_token_ids(
        &mut self,
        generator: &mut dyn PromptGenerator,
        input_tokens: usize,
    ) -> Result<Vec<u32>> {
        if self.decision.random() >= self.fraction {
            return generator.generate_token_ids(input_tokens, &[], 1);
        }
        let prefix_len = ((input_tokens as f64) * self.ratio).round() as usize;
        let prefix_len = prefix_len.min(input_tokens);
        self.grow_shared_ids(generator, prefix_len)?;
        let mut tokens = self.shared[..prefix_len].to_vec();
        let suffix = input_tokens - prefix_len;
        if suffix > 0 {
            tokens.extend_from_slice(&generator.generate_token_ids(suffix, &[], 1)?);
        }
        Ok(tokens)
    }

    /// Grow the reusable run up to at least `needed` tokens, leaving the ids
    /// already materialized untouched so every reusing prompt stays aligned.
    fn grow_shared(&mut self, generator: &mut dyn PromptGenerator, needed: usize) -> Result<()> {
        while self.shared.len() < needed {
            let delta = needed - self.shared.len();
            self.shared
                .extend_from_slice(&generator.generate(delta, &[], 1)?.tokens);
        }
        Ok(())
    }

    /// Grow the reusable raw-token prefix without passing through a text decode.
    fn grow_shared_ids(
        &mut self,
        generator: &mut dyn PromptGenerator,
        needed: usize,
    ) -> Result<()> {
        while self.shared.len() < needed {
            let delta = needed - self.shared.len();
            self.shared
                .extend_from_slice(&generator.generate_token_ids(delta, &[], 1)?);
        }
        Ok(())
    }
}

/// One oracle `calculate_num_tokens` draw for `(mean, int stddev)`.
fn draw_isl(rng: &mut ConfiguredRandomGenerator, (mean, stddev): (i64, i64)) -> Result<usize> {
    let sampled = rng
        .sample_positive_normal_integer(mean as f64, stddev as f64)
        .map_err(|error| DatasetError::Validation(error.to_string()))?;
    usize::try_from(sampled)
        .map_err(|_| DatasetError::Validation("sampled ISL exceeds usize".into()))
}

/// Apply the ISL distribution's inclusive `min:`/`max:` to a body-length draw
/// expressed `shift` tokens below the authored length, keeping the turn's
/// floor (1, or 0 when a pooled prefix carries the first turn). Bounds whose
/// `max` lies below `shift + floor` are rejected rather than exceeded.
fn clamp_isl(
    distribution: &SamplingDistribution,
    drawn: usize,
    shift: i64,
    floor: i64,
) -> Result<usize> {
    let drawn = i64::try_from(drawn)
        .map_err(|_| DatasetError::Validation("sampled ISL exceeds i64".into()))?;
    let clamped = distribution
        .clamp_drawn_int(drawn, shift, floor)
        .map_err(|error| {
            DatasetError::Validation(format!(
                "input sequence length: {error} (each request adds {shift} prompt-overhead \
                 and special tokens to a body of at least {floor})"
            ))
        })?;
    usize::try_from(clamped)
        .map_err(|_| DatasetError::Validation("clamped ISL exceeds usize".into()))
}

/// The oracle's `generate_prompt(length)`:
/// one corpus window corrected to an exact re-encoded length.
fn generated_context(generator: &mut dyn PromptGenerator, tokens: usize) -> Result<String> {
    Ok(generator.generate(tokens, &[], 1)?.text)
}

fn intern_text(
    segments: &mut LayeredSegmentBuilder,
    _parent: Option<Handle>,
    role: &str,
    text: &str,
    tokenizer: &dyn TextTokenizer,
) -> Result<Handle> {
    // `text` is a `&str` and therefore already valid UTF-8; the byte-taking
    // entry point would re-validate the whole prompt before storing it.
    segments
        .intern_text_str(
            role,
            text,
            u32::try_from(tokenizer.count(text)?).map_err(|_| {
                crate::dataset::error::DatasetError::Validation(
                    "text token count exceeds u32".into(),
                )
            })?,
        )
        .map_err(DatasetError::from)
}

fn append_media_batch(
    turn: &mut Turn,
    parent: &mut Option<Handle>,
    segments: &mut LayeredSegmentBuilder,
    generator: &mut dyn SyntheticMediaGenerator,
    batch_size: usize,
    kind: MediaKind,
    name: &'static str,
) -> Result<()> {
    if batch_size == 0 {
        return Ok(());
    }
    let mut handles = SmallVec::new();
    // Python (`_generate_audio_payloads`) captures duration only from the
    // first generated item in the batch -- "the one ASR endpoints
    // actually dispatch" -- and never sums durations across the batch.
    let mut first_audio_duration = None;
    for _ in 0..batch_size {
        // A generator may decline to produce media for a fully valid config
        // (matches Python's `if data:` skip in `_generate_video_payloads`,
        // backed by `VideoGenerator.generate()` returning `""` for an empty
        // frame list when `duration * fps` floors to zero). Such an item is
        // skipped rather than appended.
        let Some(generated) = generator.generate()? else {
            continue;
        };
        if generated.kind != kind {
            return Err(DatasetError::Validation(
                "a synthetic media generator produced an unexpected media kind".into(),
            ));
        }
        if kind == MediaKind::Audio && first_audio_duration.is_none() {
            first_audio_duration = Some(generated.duration_seconds.unwrap_or(0.0));
        }
        let handle = segments.intern_media(generated.kind, generated.wire)?;
        *parent = Some(handle);
        handles.push(handle);
    }
    if kind == MediaKind::Audio {
        turn.audio_duration_seconds = first_audio_duration;
    }
    // Always push the content group, even when every `generate()` call
    // declined to produce media: Python unconditionally appends the Video
    // object to `turn.videos` regardless of whether its `contents` list
    // ended up empty (`turn.videos.append(self._generate_video_payloads())`).
    let intentional_empty = handles.is_empty();
    turn.content.push(ContentGroup {
        kind,
        name: name.into(),
        handles,
        uuids: SmallVec::new(),
        intentional_empty,
    });
    Ok(())
}

fn append_empty_media_batch(turn: &mut Turn, kind: MediaKind, name: &'static str) {
    turn.content.push(ContentGroup {
        kind,
        name: name.into(),
        handles: SmallVec::new(),
        uuids: SmallVec::new(),
        intentional_empty: true,
    });
}

fn component_rng(root: RngRoot, namespace: &str) -> ConfiguredRandomGenerator {
    root.derive_generator(namespace)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use aiperf_core::rng::SamplingDistribution;
    use bytes::Bytes;
    use serde_json::json;

    use super::*;
    use crate::dataset::loaders::LoaderRegistry;
    use crate::dataset::model::ConversationContextMode;
    use crate::dataset::synthesis::generator::GeneratedMedia;
    use crate::dataset::synthesis::prompt::{
        GeneratedPrompt, PromptGenerator, PromptGeneratorFactory,
    };
    use aiperf_core::model::exchange::TextTokenizer;
    use aiperf_core::model::exchange::TokenizerError;
    use aiperf_core::model::exchange::TokenizerResult;
    use aiperf_core::segment_store::ContentMetadata;
    use aiperf_core::tokenizers::TiktokenTokenizer;

    #[tokio::test]
    async fn synthetic_composition_observes_cancellation_between_conversations() {
        use crate::dataset::loaders::compose::{ModelSelector, ModelSelectorFactory};
        use aiperf_core::clock::cancellation::RunCancellation;
        use aiperf_core::clock::cancellation::RunCancellationError;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Clone)]
        struct CancelOnSelection {
            source: RunCancellation,
            selections: Arc<AtomicUsize>,
        }
        impl ModelSelectorFactory for CancelOnSelection {
            fn create(
                &self,
                _models: &[crate::dataset::model::ModelId],
                _root: RngRoot,
                _stream: &str,
            ) -> Result<Box<dyn ModelSelector>> {
                Ok(Box::new(self.clone()))
            }
        }
        impl ModelSelector for CancelOnSelection {
            fn next(&mut self) -> crate::dataset::model::ModelId {
                self.selections.fetch_add(1, Ordering::SeqCst);
                self.source.cancel();
                "model".into()
            }
        }
        for format in ["synthetic", "synthetic_rankings"] {
            let source = RunCancellation::new();
            let selections = Arc::new(AtomicUsize::new(0));
            let mut compose = ComposeConfig::new("model", RngRoot::new(Some(41)));
            compose.cancellation = Some(source.clone());
            compose.model_selector = Arc::new(CancelOnSelection {
                source,
                selections: selections.clone(),
            });
            compose.synthetic_config = Some(SyntheticDatasetConfig {
                entries: 100,
                prompts: Some(SyntheticPromptConfig {
                    input_tokens: SamplingDistribution::fixed(1.0).unwrap(),
                    ..SyntheticPromptConfig::default()
                }),
                ..SyntheticDatasetConfig::default()
            });
            let registry = LoaderRegistry::with_core_formats().unwrap();
            let load = LoadConfig::new(DatasetSource::Inline(json!({"__aiperf_synthetic": true})));
            let error = registry
                .build_dataset(Some(format), &load, &compose, &TiktokenTokenizer::builtin())
                .await
                .unwrap_err();
            assert_eq!(selections.load(Ordering::SeqCst), 1, "{format}");
            assert!(
                anyhow::Error::new(error)
                    .chain()
                    .any(|cause| cause.is::<RunCancellationError>())
            );
        }
    }

    struct DelegatingSyntheticComposer;

    impl Composer for DelegatingSyntheticComposer {
        fn compose(
            &self,
            rows: Vec<RawRow>,
            config: &ComposeConfig,
            tokenizer: &dyn TextTokenizer,
            segments: &mut LayeredSegmentBuilder,
            programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
            session_ids: &mut SessionIdGenerator,
        ) -> Result<Vec<Conversation>> {
            SyntheticComposer.compose(rows, config, tokenizer, segments, programs, session_ids)
        }
    }

    struct StaticPromptGenerator {
        prompt: GeneratedPrompt,
    }

    impl PromptGenerator for StaticPromptGenerator {
        fn generate_token_ids(
            &mut self,
            num_tokens: usize,
            _hash_ids: &[i64],
            _block_size: usize,
        ) -> Result<Vec<u32>> {
            if num_tokens != self.prompt.tokens.len() {
                return Err(DatasetError::Validation(format!(
                    "expected {} tokens, got {num_tokens}",
                    self.prompt.tokens.len()
                )));
            }
            Ok(self.prompt.tokens.clone())
        }

        fn generate(
            &mut self,
            num_tokens: usize,
            _hash_ids: &[i64],
            _block_size: usize,
        ) -> Result<GeneratedPrompt> {
            if num_tokens != self.prompt.tokens.len() {
                return Err(DatasetError::Validation(format!(
                    "expected {} tokens, got {num_tokens}",
                    self.prompt.tokens.len()
                )));
            }
            Ok(self.prompt.clone())
        }
    }

    struct StaticPromptGeneratorFactory {
        prompt: GeneratedPrompt,
    }

    impl PromptGeneratorFactory for StaticPromptGeneratorFactory {
        fn create<'a>(
            &self,
            _tokenizer: &'a dyn TextTokenizer,
            _root: RngRoot,
        ) -> Result<Box<dyn PromptGenerator + 'a>> {
            Ok(Box::new(StaticPromptGenerator {
                prompt: self.prompt.clone(),
            }))
        }
    }

    struct RejectGeneratedTextTokenizer {
        inner: TiktokenTokenizer,
    }

    impl RejectGeneratedTextTokenizer {
        fn new() -> Self {
            Self {
                inner: TiktokenTokenizer::builtin(),
            }
        }
    }

    impl TextTokenizer for RejectGeneratedTextTokenizer {
        fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
            if text == "generated prompt" {
                return Err(TokenizerError::Encode(
                    "unexpected synthetic prompt re-encode".into(),
                ));
            }
            self.inner.encode(text)
        }

        fn decode(&self, token_ids: &[u32]) -> TokenizerResult<String> {
            self.inner.decode(token_ids)
        }

        fn bos_token_id(&self) -> Option<u32> {
            self.inner.bos_token_id()
        }

        fn eos_token_id(&self) -> Option<u32> {
            self.inner.eos_token_id()
        }

        fn vocab_size(&self) -> Option<u32> {
            self.inner.vocab_size()
        }

        fn name(&self) -> &str {
            self.inner.name()
        }
    }

    /// The all-inputs-disabled refusal includes the remedy, so a user
    /// selecting `--isl 0` can identify and correct the length configuration (pinned ai-dynamo/aiperf @ a56e9873).
    #[test]
    fn all_inputs_disabled_refusal_carries_the_oracles_remedy() {
        let shape = SyntheticDatasetConfig {
            prompts: None,
            images: None,
            audio: None,
            video: None,
            ..SyntheticDatasetConfig::default()
        };
        let error = validate_shape(&shape).expect_err("every input disabled must be refused");
        let message = error.to_string();
        assert!(
            message.contains(
                "enable at least one of prompt, image, audio, or video by setting the mean \
                 to a positive value"
            ),
            "the refusal must carry the oracle's remedy: {message}"
        );
    }

    #[test]
    fn prefix_reuse_shares_exact_token_ids_and_holds_length() {
        use crate::dataset::synthesis::prompt::{
            CorpusPromptGeneratorFactory, PromptGeneratorFactory,
        };

        let tokenizer = TiktokenTokenizer::builtin();
        let factory = CorpusPromptGeneratorFactory::default();
        let mut generator = factory.create(&tokenizer, RngRoot::new(Some(19))).unwrap();
        // A unit reuse fraction forces every prompt onto the warm path, so the
        // deterministic shared prefix is exercised directly.
        let mut reuse = PrefixReuse {
            fraction: 1.0,
            ratio: 0.5,
            decision: RngRoot::new(Some(19)).derive_generator("test.reuse"),
            shared: Vec::new(),
        };
        let first = reuse.prompt_tokens(generator.as_mut(), 10).unwrap();
        let second = reuse.prompt_tokens(generator.as_mut(), 10).unwrap();
        assert_eq!(first.len(), 10);
        assert_eq!(second.len(), 10);
        // ratio 0.5 of a length-10 prompt reserves a 5-token shared prefix that is
        // byte-for-byte identical across warm prompts, while the suffix stays unique.
        assert_eq!(&first[..5], &second[..5]);
        assert_eq!(&first[..5], &reuse.shared[..5]);
        assert_ne!(&first[5..], &second[5..]);
    }

    #[test]
    fn prefix_reuse_holds_shared_run_across_differing_input_lengths() {
        use crate::dataset::synthesis::prompt::{
            CorpusPromptGeneratorFactory, PromptGeneratorFactory,
        };

        let tokenizer = TiktokenTokenizer::builtin();
        let factory = CorpusPromptGeneratorFactory::default();
        let mut generator = factory.create(&tokenizer, RngRoot::new(Some(23))).unwrap();
        // A unit fraction steers every prompt onto the reusable run. Each prompt
        // asks for a different input length, so the reusable run must grow once
        // and freeze: the shared portion stays byte-identical even though the
        // reserved prefix length rises with the (larger) target input length.
        let mut reuse = PrefixReuse {
            fraction: 1.0,
            ratio: 0.5,
            decision: RngRoot::new(Some(23)).derive_generator("test.reuse"),
            shared: Vec::new(),
        };
        // ratio 0.5 reserves prefixes of 4, 8, and 12 tokens for these lengths.
        let short = reuse.prompt_tokens(generator.as_mut(), 8).unwrap();
        let medium = reuse.prompt_tokens(generator.as_mut(), 16).unwrap();
        let long = reuse.prompt_tokens(generator.as_mut(), 24).unwrap();
        assert_eq!(short.len(), 8);
        assert_eq!(medium.len(), 16);
        assert_eq!(long.len(), 24);
        // The shortest reserved prefix (4 tokens) is a common leading run of all
        // three prompts even though every prompt targeted a different length.
        assert_eq!(&short[..4], &medium[..4]);
        assert_eq!(&short[..4], &long[..4]);
        // The reusable run only ever grew; a length seen earlier is a strict
        // prefix of one reserved later, never rewritten.
        assert_eq!(&medium[..8], &long[..8]);
        assert_eq!(&short[..4], &reuse.shared[..4]);
    }

    #[tokio::test]
    async fn prefix_reuse_fraction_targets_warm_share_and_keeps_isl_exact() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let load = LoadConfig::new(DatasetSource::Inline(json!({"__aiperf_synthetic": true})));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(41)));
        compose.synthetic_config = Some(SyntheticDatasetConfig {
            entries: 30,
            turns: SamplingDistribution::fixed(1.0).unwrap(),
            prompts: Some(SyntheticPromptConfig {
                input_tokens: SamplingDistribution::fixed(12.0).unwrap(),
                input_token_subtraction: 0,
                batch_size: 1,
                prefix_reuse_fraction: 0.5,
                prefix_reuse_ratio: 0.5,
            }),
            ..SyntheticDatasetConfig::default()
        });
        let tokenizer = TiktokenTokenizer::builtin();
        let dataset = registry
            .build_dataset(Some("synthetic"), &load, &compose, &tokenizer)
            .await
            .unwrap();
        assert_eq!(dataset.conversations().len(), 30);

        // The shared prefix is the first six tokens (ratio 0.5 of ISL 12). Warm
        // prompts collapse onto one identical prefix; cold prompts almost surely
        // differ, so the dominant prefix group counts the warm fraction.
        let mut counts: std::collections::HashMap<Vec<u32>, usize> =
            std::collections::HashMap::new();
        for conversation in dataset.conversations() {
            let handle = conversation.turns[0].content[0].handles[0];
            let ContentMetadata::Text { token_count, .. } =
                &dataset.segments().required_node(handle).unwrap().metadata
            else {
                panic!("synthetic prompt must be text");
            };
            let bytes = dataset
                .segments()
                .bytes(dataset.segments().view(handle).unwrap())
                .unwrap();
            // Token-native assembly keeps the input length exactly on target.
            assert_eq!(*token_count, 12);
            let prefix: Vec<u32> = tokenizer
                .encode(std::str::from_utf8(bytes).unwrap())
                .unwrap()[..6]
                .to_vec();
            *counts.entry(prefix).or_default() += 1;
        }
        let warm = counts.values().copied().max().unwrap();
        assert!(
            (9..=21).contains(&warm),
            "warm share {warm} should be near half of 30"
        );
    }

    #[tokio::test]
    async fn verbatim_system_prompt_is_additive_to_synthetic_user_isl() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let load = LoadConfig::new(DatasetSource::Inline(json!({"__aiperf_synthetic": true})));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(41)));
        compose.verbatim_system_prompt = Some("exact system text".into());
        compose.synthetic_config = Some(SyntheticDatasetConfig {
            entries: 1,
            turns: SamplingDistribution::fixed(1.0).unwrap(),
            prompts: Some(SyntheticPromptConfig {
                input_tokens: SamplingDistribution::fixed(12.0).unwrap(),
                batch_size: 1,
                ..SyntheticPromptConfig::default()
            }),
            ..SyntheticDatasetConfig::default()
        });
        let tokenizer = TiktokenTokenizer::builtin();

        let dataset = registry
            .build_dataset(Some("synthetic"), &load, &compose, &tokenizer)
            .await
            .unwrap();

        let conversation = &dataset.conversations()[0];
        let system = conversation.system.unwrap();
        let ContentMetadata::Text { .. } =
            &dataset.segments().required_node(system).unwrap().metadata
        else {
            panic!("system prompt must be text");
        };
        let bytes = dataset
            .segments()
            .bytes(dataset.segments().view(system).unwrap())
            .unwrap();
        assert_eq!(bytes, b"exact system text");
        assert_eq!(conversation.turns[0].input_tokens, Some(12));
    }

    #[tokio::test]
    async fn prefix_reuse_default_leaves_prompts_unique() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let load = LoadConfig::new(DatasetSource::Inline(json!({"__aiperf_synthetic": true})));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(7)));
        compose.synthetic_config = Some(SyntheticDatasetConfig {
            entries: 8,
            turns: SamplingDistribution::fixed(1.0).unwrap(),
            prompts: Some(SyntheticPromptConfig {
                input_tokens: SamplingDistribution::fixed(12.0).unwrap(),
                batch_size: 1,
                ..SyntheticPromptConfig::default()
            }),
            ..SyntheticDatasetConfig::default()
        });
        let tokenizer = TiktokenTokenizer::builtin();
        let dataset = registry
            .build_dataset(Some("synthetic"), &load, &compose, &tokenizer)
            .await
            .unwrap();
        let mut prefixes = std::collections::HashSet::new();
        for conversation in dataset.conversations() {
            let handle = conversation.turns[0].content[0].handles[0];
            let ContentMetadata::Text { .. } =
                &dataset.segments().required_node(handle).unwrap().metadata
            else {
                panic!("synthetic prompt must be text");
            };
            let bytes = dataset
                .segments()
                .bytes(dataset.segments().view(handle).unwrap())
                .unwrap();
            let head: Vec<u32> = tokenizer
                .encode(std::str::from_utf8(bytes).unwrap())
                .unwrap()[..6]
                .to_vec();
            prefixes.insert(head);
        }
        // With the default fraction 0.0 no shared prefix is drawn, so leading
        // token runs stay distinct across prompts.
        assert_eq!(prefixes.len(), 8);
    }

    #[tokio::test]
    async fn synthetic_prompts_reuse_generated_tokens_without_reencoding_text() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let load = LoadConfig::new(DatasetSource::Inline(json!({"__aiperf_synthetic": true})));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(29)));
        compose.prompt_generator = Arc::new(StaticPromptGeneratorFactory {
            prompt: GeneratedPrompt {
                text: "generated prompt".into(),
                tokens: vec![11, 12, 13],
            },
        });
        compose.synthetic_config = Some(SyntheticDatasetConfig {
            entries: 1,
            turns: SamplingDistribution::fixed(1.0).unwrap(),
            prompts: Some(SyntheticPromptConfig {
                input_tokens: SamplingDistribution::fixed(3.0).unwrap(),
                batch_size: 1,
                ..SyntheticPromptConfig::default()
            }),
            ..SyntheticDatasetConfig::default()
        });

        let dataset = registry
            .build_dataset(
                Some("synthetic"),
                &load,
                &compose,
                &RejectGeneratedTextTokenizer::new(),
            )
            .await
            .expect("dataset should not re-encode generated prompt text");
        let turn = &dataset.conversations()[0].turns[0];
        assert_eq!(turn.input_tokens, Some(3));
        let handle = turn.content[0].handles[0];
        let ContentMetadata::Text { token_count, .. } =
            &dataset.segments().required_node(handle).unwrap().metadata
        else {
            panic!("synthetic prompt must be text");
        };
        let bytes = dataset
            .segments()
            .bytes(dataset.segments().view(handle).unwrap())
            .unwrap();
        assert_eq!(std::str::from_utf8(bytes).unwrap(), "generated prompt");
        assert_eq!(*token_count, 3);
    }

    #[tokio::test]
    async fn zero_mean_media_with_positive_batches_are_excluded() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let load = LoadConfig::new(DatasetSource::Inline(json!({"__aiperf_synthetic": true})));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(11)));
        compose.synthetic_config = Some(SyntheticDatasetConfig {
            entries: 1,
            images: Some(crate::dataset::synthesis::generator::SyntheticImageConfig {
                batch_size: 2,
                width: SamplingDistribution::fixed(0.0).unwrap(),
                height: SamplingDistribution::fixed(4.0).unwrap(),
                ..crate::dataset::synthesis::generator::SyntheticImageConfig::default()
            }),
            audio: Some(crate::dataset::synthesis::generator::SyntheticAudioConfig {
                batch_size: 2,
                duration_seconds: SamplingDistribution::fixed(0.0).unwrap(),
                ..crate::dataset::synthesis::generator::SyntheticAudioConfig::default()
            }),
            ..SyntheticDatasetConfig::default()
        });

        let dataset = registry
            .build_dataset(
                Some("synthetic"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let turn = &dataset.conversations()[0].turns[0];
        assert_eq!(turn.content.len(), 1);
        assert_eq!(turn.content[0].kind, MediaKind::Text);
        assert_eq!(turn.audio_duration_seconds, None);
    }

    #[tokio::test]
    async fn zero_mean_prompts_and_media_do_not_enable_synthetic_input() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let load = LoadConfig::new(DatasetSource::Inline(json!({"__aiperf_synthetic": true})));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(11)));
        compose.synthetic_config = Some(SyntheticDatasetConfig {
            entries: 1,
            prompts: Some(SyntheticPromptConfig {
                input_tokens: SamplingDistribution::fixed(0.0).unwrap(),
                ..SyntheticPromptConfig::default()
            }),
            audio: Some(crate::dataset::synthesis::generator::SyntheticAudioConfig {
                batch_size: 2,
                duration_seconds: SamplingDistribution::fixed(0.0).unwrap(),
                ..crate::dataset::synthesis::generator::SyntheticAudioConfig::default()
            }),
            ..SyntheticDatasetConfig::default()
        });

        let result = registry
            .build_dataset(
                Some("synthetic"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await;
        assert!(matches!(result, Err(DatasetError::Validation(_))));
    }

    #[tokio::test]
    async fn zero_mean_prompt_with_enabled_image_emits_no_text() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let load = LoadConfig::new(DatasetSource::Inline(json!({"__aiperf_synthetic": true})));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(11)));
        compose.synthetic_config = Some(SyntheticDatasetConfig {
            entries: 1,
            prompts: Some(SyntheticPromptConfig {
                input_tokens: SamplingDistribution::fixed(0.0).unwrap(),
                ..SyntheticPromptConfig::default()
            }),
            images: Some(crate::dataset::synthesis::generator::SyntheticImageConfig {
                batch_size: 1,
                width: SamplingDistribution::fixed(4.0).unwrap(),
                height: SamplingDistribution::fixed(3.0).unwrap(),
                ..crate::dataset::synthesis::generator::SyntheticImageConfig::default()
            }),
            ..SyntheticDatasetConfig::default()
        });

        let dataset = registry
            .build_dataset(
                Some("synthetic"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let turn = &dataset.conversations()[0].turns[0];
        assert_eq!(turn.content.len(), 1);
        assert_eq!(turn.content[0].kind, MediaKind::Image);
        assert_eq!(turn.content[0].handles.len(), 1);
        assert_eq!(turn.input_tokens, Some(0));
    }

    /// Media-only control with a sequence distribution: the lowered
    /// zero ISL keeps text off, so the finalized turn carries no text and
    /// `input_tokens == Some(0)`, while the distribution still sets the
    /// turn's output budget (oracle `_set_max_tokens`,
    /// `dataset/composer/base.py:519-524`).
    #[tokio::test]
    async fn zero_isl_beside_a_sequence_distribution_keeps_media_only_turns_and_max_tokens() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let load = LoadConfig::new(DatasetSource::Inline(json!({"__aiperf_synthetic": true})));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(11)));
        compose.sequence_length_distribution = Some(
            aiperf_core::rng::SequenceLengthDistribution::new(vec![
                aiperf_core::rng::SequenceLengthPair::new(64, 8, 100.0).unwrap(),
            ])
            .unwrap(),
        );
        compose.synthetic_config = Some(SyntheticDatasetConfig {
            entries: 2,
            prompts: Some(SyntheticPromptConfig {
                input_tokens: SamplingDistribution::fixed(0.0).unwrap(),
                ..SyntheticPromptConfig::default()
            }),
            images: Some(crate::dataset::synthesis::generator::SyntheticImageConfig {
                batch_size: 1,
                width: SamplingDistribution::fixed(4.0).unwrap(),
                height: SamplingDistribution::fixed(3.0).unwrap(),
                ..crate::dataset::synthesis::generator::SyntheticImageConfig::default()
            }),
            ..SyntheticDatasetConfig::default()
        });

        let dataset = registry
            .build_dataset(
                Some("synthetic"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        for conversation in dataset.conversations() {
            for turn in &conversation.turns {
                assert_eq!(turn.content.len(), 1, "{turn:?}");
                assert_eq!(turn.content[0].kind, MediaKind::Image, "{turn:?}");
                assert_eq!(turn.input_tokens, Some(0), "{turn:?}");
                assert_eq!(turn.max_tokens, Some(8), "{turn:?}");
            }
        }
    }

    #[tokio::test]
    async fn enabled_zero_media_batches_retain_empty_groups_with_and_without_text() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let load = LoadConfig::new(DatasetSource::Inline(json!({"__aiperf_synthetic": true})));
        for has_text in [false, true] {
            let mut compose = ComposeConfig::new("model", RngRoot::new(Some(11)));
            compose.synthetic_config = Some(SyntheticDatasetConfig {
                entries: 1,
                prompts: has_text.then(|| SyntheticPromptConfig {
                    input_tokens: SamplingDistribution::fixed(10.0).unwrap(),
                    ..SyntheticPromptConfig::default()
                }),
                images: Some(crate::dataset::synthesis::generator::SyntheticImageConfig {
                    batch_size: 0,
                    width: SamplingDistribution::fixed(4.0).unwrap(),
                    height: SamplingDistribution::fixed(3.0).unwrap(),
                    ..crate::dataset::synthesis::generator::SyntheticImageConfig::default()
                }),
                audio: Some(crate::dataset::synthesis::generator::SyntheticAudioConfig {
                    batch_size: 0,
                    duration_seconds: SamplingDistribution::fixed(0.02).unwrap(),
                    ..crate::dataset::synthesis::generator::SyntheticAudioConfig::default()
                }),
                video: Some(crate::dataset::synthesis::generator::SyntheticVideoConfig {
                    batch_size: 0,
                    dimensions_enabled: true,
                    width: 640,
                    height: 480,
                    ..crate::dataset::synthesis::generator::SyntheticVideoConfig::default()
                }),
                ..SyntheticDatasetConfig::default()
            });
            let dataset = registry
                .build_dataset(
                    Some("synthetic"),
                    &load,
                    &compose,
                    &TiktokenTokenizer::builtin(),
                )
                .await
                .unwrap();
            assert_eq!(
                dataset.origin(),
                crate::dataset::runtime_dataset::DatasetOrigin::Synthetic
            );
            let turn = &dataset.conversations()[0].turns[0];
            assert_eq!(turn.content.len(), 3 + usize::from(has_text));
            for (group, kind) in turn.content.iter().skip(usize::from(has_text)).zip([
                MediaKind::Image,
                MediaKind::Audio,
                MediaKind::Video,
            ]) {
                assert_eq!(group.kind, kind);
                assert!(group.handles.is_empty());
                assert!(group.intentional_empty);
            }
            assert_eq!(turn.audio_duration_seconds, Some(0.0));
            assert_eq!(turn.input_tokens, Some(if has_text { 10 } else { 0 }));
            let encoded = crate::dataset::PreparedDatasetSnapshot::from_dataset(&dataset)
                .unwrap()
                .encode()
                .unwrap();
            assert_eq!(u32::from_le_bytes(encoded[8..12].try_into().unwrap()), 4);
            let restored = crate::dataset::PreparedDatasetSnapshot::decode(&encoded)
                .unwrap()
                .restore()
                .unwrap();
            assert_eq!(restored.conversations(), dataset.conversations());
        }
    }

    #[tokio::test]
    async fn synthetic_origin_requires_normalized_id_and_builtin_pair() {
        let load = LoadConfig::new(DatasetSource::Inline(json!({"__aiperf_synthetic": true})));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(11)));
        compose.synthetic_config = Some(SyntheticDatasetConfig {
            entries: 1,
            images: Some(crate::dataset::synthesis::generator::SyntheticImageConfig {
                batch_size: 0,
                width: SamplingDistribution::fixed(4.0).unwrap(),
                height: SamplingDistribution::fixed(3.0).unwrap(),
                ..crate::dataset::synthesis::generator::SyntheticImageConfig::default()
            }),
            ..SyntheticDatasetConfig::default()
        });
        let tokenizer = TiktokenTokenizer::builtin();

        let mut alias_registry = LoaderRegistry::new();
        let mut alias = crate::dataset::loaders::DatasetFormatRegistration::new(
            Arc::new(SyntheticDatasetLoader),
            Arc::new(SyntheticComposer),
        );
        alias.name = "SYNTHETIC".into();
        alias_registry.register(alias).unwrap();
        let dataset = alias_registry
            .build_dataset(Some("synthetic"), &load, &compose, &tokenizer)
            .await
            .unwrap();
        assert_eq!(
            dataset.origin(),
            crate::dataset::runtime_dataset::DatasetOrigin::Synthetic
        );
        assert!(
            dataset.conversations()[0].turns[0]
                .content
                .iter()
                .any(|group| group.kind == MediaKind::Image && group.intentional_empty)
        );

        let mut impostor_registry = LoaderRegistry::new();
        impostor_registry
            .register(crate::dataset::loaders::DatasetFormatRegistration::new(
                Arc::new(SyntheticDatasetLoader),
                Arc::new(DelegatingSyntheticComposer),
            ))
            .unwrap();
        assert!(matches!(
            impostor_registry
                .build_dataset(Some("synthetic"), &load, &compose, &tokenizer)
                .await,
            Err(DatasetError::Validation(_))
        ));

        let mut wrong_loader_registry = LoaderRegistry::new();
        let mut wrong_loader = crate::dataset::loaders::DatasetFormatRegistration::new(
            Arc::new(SyntheticRankingsDatasetLoader),
            Arc::new(SyntheticComposer),
        );
        wrong_loader.name = "synthetic".into();
        wrong_loader_registry.register(wrong_loader).unwrap();
        let rankings_load = LoadConfig::new(DatasetSource::Inline(
            json!({"__aiperf_synthetic_rankings": true}),
        ));
        assert!(matches!(
            wrong_loader_registry
                .build_dataset(Some("synthetic"), &rankings_load, &compose, &tokenizer)
                .await,
            Err(DatasetError::Validation(_))
        ));
    }

    #[tokio::test]
    async fn unset_video_dimensions_do_not_create_an_empty_group() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let load = LoadConfig::new(DatasetSource::Inline(json!({"__aiperf_synthetic": true})));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(11)));
        compose.synthetic_config = Some(SyntheticDatasetConfig {
            entries: 1,
            video: Some(crate::dataset::synthesis::generator::SyntheticVideoConfig {
                batch_size: 0,
                dimensions_enabled: false,
                ..crate::dataset::synthesis::generator::SyntheticVideoConfig::default()
            }),
            ..SyntheticDatasetConfig::default()
        });
        let dataset = registry
            .build_dataset(
                Some("synthetic"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        assert!(
            dataset.conversations()[0].turns[0]
                .content
                .iter()
                .all(|group| group.kind != MediaKind::Video)
        );
    }

    /// The docs promise inclusive `min:`/`max:` clamps on every
    /// distribution. Synthetic ISL, OSL, turn counts and turn delays are drawn
    /// with the oracle's `sample_positive_normal_integer(mean, int(stddev))`,
    /// so the clamp is applied after each draw.
    async fn bounded_synthetic_dataset(
        bounded: bool,
        turns: SamplingDistribution,
    ) -> Vec<Vec<(u64, u32, Option<f64>)>> {
        let bound = |distribution: SamplingDistribution, min: f64, max: f64| {
            if bounded {
                distribution.with_bounds(Some(min), Some(max)).unwrap()
            } else {
                distribution
            }
        };
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let load = LoadConfig::new(DatasetSource::Inline(json!({"__aiperf_synthetic": true})));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(3091)));
        compose.output_length_distribution = Some(bound(
            SamplingDistribution::normal(128.0, 100.0).unwrap(),
            16.0,
            200.0,
        ));
        compose.synthetic_config = Some(SyntheticDatasetConfig {
            entries: 200,
            turns,
            turn_delay_ms: bound(
                SamplingDistribution::normal(100.0, 300.0).unwrap(),
                50.0,
                150.0,
            ),
            prompts: Some(SyntheticPromptConfig {
                input_tokens: bound(
                    SamplingDistribution::normal(256.0, 200.0).unwrap(),
                    64.0,
                    512.0,
                ),
                ..SyntheticPromptConfig::default()
            }),
            ..SyntheticDatasetConfig::default()
        });
        let dataset = registry
            .build_dataset(
                Some("synthetic"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        dataset
            .conversations()
            .iter()
            .map(|conversation| {
                conversation
                    .turns
                    .iter()
                    .map(|turn| {
                        (
                            turn.input_tokens.unwrap(),
                            turn.max_tokens.unwrap(),
                            turn.delay_ms,
                        )
                    })
                    .collect()
            })
            .collect()
    }

    #[tokio::test]
    async fn synthetic_lengths_turns_and_delays_respect_inclusive_bounds() {
        let turns = SamplingDistribution::normal(3.0, 5.0)
            .unwrap()
            .with_bounds(Some(2.0), Some(4.0))
            .unwrap();
        let conversations = bounded_synthetic_dataset(true, turns.clone()).await;
        assert!(
            conversations
                .iter()
                .all(|turns| (2..=4).contains(&turns.len()))
        );
        let rows: Vec<_> = conversations.iter().flatten().collect();
        assert!(rows.iter().all(|(isl, _, _)| (64..=512).contains(isl)));
        assert!(rows.iter().all(|(_, osl, _)| (16..=200).contains(osl)));
        assert!(
            rows.iter()
                .filter_map(|(_, _, delay)| *delay)
                .all(|delay| (50.0..=150.0).contains(&delay))
        );
        // Every bound binds somewhere with these wide distributions.
        for (isl, osl, turn_count, delay) in [(64, 16, 2, 50.0), (512, 200, 4, 150.0)] {
            assert!(
                rows.iter().any(|row| row.0 == isl),
                "ISL bound {isl} never hit"
            );
            assert!(
                rows.iter().any(|row| row.1 == osl),
                "OSL bound {osl} never hit"
            );
            assert!(
                conversations.iter().any(|turns| turns.len() == turn_count),
                "turn bound {turn_count} never hit"
            );
            assert!(
                rows.iter().any(|row| row.2 == Some(delay)),
                "delay bound {delay} never hit"
            );
        }
        assert_eq!(
            conversations,
            bounded_synthetic_dataset(true, turns).await,
            "bounded synthesis must stay deterministic"
        );
    }

    /// Clamping after the draw consumes no randomness, so a bounded run equals
    /// the unbounded run with each out-of-range value moved to its bound.
    #[tokio::test]
    async fn bounds_clamp_only_out_of_range_draws() {
        let turns = SamplingDistribution::fixed(1.0).unwrap();
        let bounded = bounded_synthetic_dataset(true, turns.clone()).await;
        let unbounded = bounded_synthetic_dataset(false, turns).await;
        assert_eq!(bounded.len(), unbounded.len());
        let mut clamped = 0;
        for ((isl, osl, _), (raw_isl, raw_osl, _)) in
            bounded.iter().flatten().zip(unbounded.iter().flatten())
        {
            assert_eq!(*isl, (*raw_isl).clamp(64, 512));
            assert_eq!(*osl, (*raw_osl).clamp(16, 200));
            clamped += usize::from(isl != raw_isl) + usize::from(osl != raw_osl);
        }
        assert!(clamped > 0, "the wide distributions must cross a bound");
    }

    #[tokio::test]
    async fn full_synthetic_pipeline_generates_multiturn_multimodal_context() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let source = DatasetSource::Inline(json!({"__aiperf_synthetic": true}));
        let load = LoadConfig::new(source);
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(11)));
        compose.output_length_distribution = Some(SamplingDistribution::fixed(9.0).unwrap());
        compose.max_output_tokens = Some(7);
        compose.synthetic_config = Some(SyntheticDatasetConfig {
            entries: 2,
            turns: SamplingDistribution::fixed(2.0).unwrap(),
            turn_delay_ms: SamplingDistribution::fixed(5.0).unwrap(),
            prefixes: SyntheticPrefixConfig {
                shared_system_tokens: Some(4),
                user_context_tokens: Some(3),
                ..SyntheticPrefixConfig::default()
            },
            images: Some(crate::dataset::synthesis::generator::SyntheticImageConfig {
                batch_size: 1,
                width: SamplingDistribution::fixed(4.0).unwrap(),
                height: SamplingDistribution::fixed(3.0).unwrap(),
                format: crate::dataset::synthesis::generator::SyntheticImageFormat::Png,
                ..crate::dataset::synthesis::generator::SyntheticImageConfig::default()
            }),
            ..SyntheticDatasetConfig::default()
        });
        let dataset = registry
            .build_dataset(
                Some("synthetic"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        assert_eq!(dataset.conversations().len(), 2);
        for conversation in dataset.conversations() {
            assert!(conversation.system.is_some());
            assert!(conversation.user_context.is_some());
            assert_eq!(conversation.turns.len(), 2);
            assert_eq!(conversation.turns[0].max_tokens, Some(7));
            assert_eq!(conversation.turns[1].delay_ms, Some(5.0));
            assert_eq!(conversation.turns[0].content.len(), 2);
            let image = conversation.turns[0].content[1].handles[0];
            assert!(matches!(
                dataset.segments().required_node(image).unwrap().metadata,
                ContentMetadata::Media {
                    kind: MediaKind::Image,
                    ..
                }
            ));
        }
    }

    #[tokio::test]
    async fn turn_count_truncates_mean_before_rounding_like_python() {
        // Python-compatible turn sampling first computes
        // `max(1, int(_expected(dataset.turns)))`, then samples a positive
        // normal integer. With mean 2.9 and standard deviation zero, truncation
        // before sampling yields exactly two turns per conversation.
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let source = DatasetSource::Inline(json!({"__aiperf_synthetic": true}));
        let load = LoadConfig::new(source);
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(11)));
        compose.synthetic_config = Some(SyntheticDatasetConfig {
            entries: 5,
            turns: SamplingDistribution::normal(2.9, 0.0).unwrap(),
            ..SyntheticDatasetConfig::default()
        });
        let dataset = registry
            .build_dataset(
                Some("synthetic"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        for conversation in dataset.conversations() {
            assert_eq!(conversation.turns.len(), 2);
        }
    }

    #[tokio::test]
    async fn sub_one_turn_mean_clamps_to_one_turn_instead_of_erroring() {
        // Python-compatible turn sampling clamps the configured mean with
        // `max(1, int(_expected(dataset.turns)))`. A mean of 0.3 therefore
        // produces one turn per conversation without a validation error.
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let source = DatasetSource::Inline(json!({"__aiperf_synthetic": true}));
        let load = LoadConfig::new(source);
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(11)));
        compose.synthetic_config = Some(SyntheticDatasetConfig {
            entries: 5,
            turns: SamplingDistribution::normal(0.3, 0.0).unwrap(),
            ..SyntheticDatasetConfig::default()
        });
        let dataset = registry
            .build_dataset(
                Some("synthetic"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        for conversation in dataset.conversations() {
            assert_eq!(conversation.turns.len(), 1);
        }
    }

    #[tokio::test]
    async fn sub_one_turn_delay_mean_still_applies_a_delay() {
        // The delay gate compares the untruncated configured mean with zero;
        // only the sampler receives `int(turn_delay_mean)`. A mean of 0.3 with
        // zero standard deviation still gives each non-first turn a nonzero
        // delay because positive-integer sampling floors the result at one.
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let source = DatasetSource::Inline(json!({"__aiperf_synthetic": true}));
        let load = LoadConfig::new(source);
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(11)));
        compose.synthetic_config = Some(SyntheticDatasetConfig {
            entries: 5,
            turns: SamplingDistribution::fixed(3.0).unwrap(),
            turn_delay_ms: SamplingDistribution::normal(0.3, 0.0).unwrap(),
            ..SyntheticDatasetConfig::default()
        });
        let dataset = registry
            .build_dataset(
                Some("synthetic"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        for conversation in dataset.conversations() {
            for turn in &conversation.turns[1..] {
                assert!(turn.delay_ms.is_some(), "non-first turn must carry a delay");
            }
        }
    }

    #[tokio::test]
    async fn turn_delay_ratio_scales_the_sampled_delay() {
        // Oracle contract (`turn_delay_ratio`):
        // actual_delay = calculated_delay * ratio, applied after sampling. The
        // non-integer fixed mean makes the order observable: sample-then-scale
        // gives round(int(101.9)) * 0.5 = 50.5 (live-confirmed against the
        // oracle's sampler), while scaling first would give round(int(50.95))
        // = 50.
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let source = DatasetSource::Inline(json!({"__aiperf_synthetic": true}));
        let load = LoadConfig::new(source);
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(11)));
        compose.synthetic_config = Some(SyntheticDatasetConfig {
            entries: 2,
            turns: SamplingDistribution::fixed(3.0).unwrap(),
            turn_delay_ms: SamplingDistribution::fixed(101.9).unwrap(),
            turn_delay_ratio: 0.5,
            ..SyntheticDatasetConfig::default()
        });
        let dataset = registry
            .build_dataset(
                Some("synthetic"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        for conversation in dataset.conversations() {
            assert_eq!(
                conversation.turns[0].delay_ms, None,
                "first turn carries no delay"
            );
            for turn in &conversation.turns[1..] {
                assert_eq!(turn.delay_ms, Some(50.5));
            }
        }
    }

    #[tokio::test]
    async fn rankings_generate_exact_query_and_passage_lengths() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let load = LoadConfig::new(DatasetSource::Inline(
            json!({"__aiperf_synthetic_rankings": true}),
        ));
        let mut compose = ComposeConfig::new("reranker", RngRoot::new(Some(3)));
        compose.synthetic_config = Some(SyntheticDatasetConfig {
            entries: 1,
            rankings: Some(
                crate::dataset::synthesis::generator::SyntheticRankingsConfig {
                    passages: SamplingDistribution::fixed(3.0).unwrap(),
                    passage_tokens: SamplingDistribution::fixed(5.0).unwrap(),
                    query_tokens: SamplingDistribution::fixed(4.0).unwrap(),
                },
            ),
            ..SyntheticDatasetConfig::default()
        });
        let dataset = registry
            .build_dataset(
                Some("synthetic_rankings"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        assert_eq!(
            dataset.origin(),
            crate::dataset::runtime_dataset::DatasetOrigin::General
        );
        let turn = &dataset.conversations()[0].turns[0];
        assert_eq!(turn.content[0].handles.len(), 1);
        assert_eq!(turn.content[1].handles.len(), 3);
        assert_eq!(turn.input_tokens, Some(19));
    }

    #[tokio::test]
    async fn reusable_prefix_is_a_shared_parent_of_the_first_turn_only() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let load = LoadConfig::new(DatasetSource::Inline(json!({"__aiperf_synthetic": true})));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(17)));
        compose.synthetic_config = Some(SyntheticDatasetConfig {
            entries: 1,
            turns: SamplingDistribution::fixed(2.0).unwrap(),
            prompts: Some(
                crate::dataset::synthesis::generator::SyntheticPromptConfig {
                    input_tokens: SamplingDistribution::fixed(6.0).unwrap(),
                    batch_size: 1,
                    ..crate::dataset::synthesis::generator::SyntheticPromptConfig::default()
                },
            ),
            prefixes: SyntheticPrefixConfig {
                pool_size: Some(1),
                prefix_tokens: Some(4),
                ..SyntheticPrefixConfig::default()
            },
            ..SyntheticDatasetConfig::default()
        });
        let dataset = registry
            .build_dataset(
                Some("synthetic"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let conversation = &dataset.conversations()[0];
        let first = conversation.turns[0].content[0].handles[0];
        let second = conversation.turns[1].content[0].handles[0];
        let prefix = dataset
            .segments()
            .handles()
            .find(|handle| {
                matches!(
                    dataset.segments().required_node(*handle).unwrap().metadata,
                    ContentMetadata::Text {
                        role: "user",
                        token_count: 4
                    }
                )
            })
            .expect("sampled four-token prefix remains packed content");
        assert!(
            dataset
                .segments()
                .required_node(second)
                .unwrap()
                .token_count()
                .is_some()
        );
        assert_ne!(prefix, first);
        let ContentMetadata::Text { .. } =
            &dataset.segments().required_node(prefix).unwrap().metadata
        else {
            panic!("synthetic prefix must be text");
        };
        let prefix_bytes = dataset
            .segments()
            .bytes(dataset.segments().view(prefix).unwrap())
            .unwrap();
        let ContentMetadata::Text { .. } =
            &dataset.segments().required_node(first).unwrap().metadata
        else {
            panic!("first synthetic prompt must be text");
        };
        let first_bytes = dataset
            .segments()
            .bytes(dataset.segments().view(first).unwrap())
            .unwrap();
        assert!(first_bytes.starts_with(prefix_bytes));
    }

    #[tokio::test]
    async fn independently_sampled_isl_subtracts_server_special_tokens() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let load = LoadConfig::new(DatasetSource::Inline(json!({"__aiperf_synthetic": true})));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(17)));
        compose.synthetic_config = Some(SyntheticDatasetConfig {
            entries: 1,
            prompts: Some(SyntheticPromptConfig {
                input_tokens: SamplingDistribution::fixed(8.0).unwrap(),
                input_token_subtraction: 2,
                batch_size: 1,
                ..SyntheticPromptConfig::default()
            }),
            ..SyntheticDatasetConfig::default()
        });
        let dataset = registry
            .build_dataset(
                Some("synthetic"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        assert_eq!(dataset.conversations()[0].turns[0].input_tokens, Some(6));
    }

    #[tokio::test]
    async fn prompt_budget_charges_first_and_subsequent_turns_like_the_oracle() {
        use crate::dataset::synthesis::prompt_budget::{ChatTemplateOverhead, PromptBudget};

        // Oracle `_generate_text_payloads`: the first turn loses fixed + wrap
        // (Qwen3-0.6B: 3 + 5), later turns lose the wrap, after the
        // special-token subtraction, floored at 1.
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let load = LoadConfig::new(DatasetSource::Inline(json!({"__aiperf_synthetic": true})));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(23)));
        compose.prompt_budget =
            PromptBudget::default().with(std::sync::Arc::new(ChatTemplateOverhead {
                per_request_fixed: 3,
                per_message_wrap: 5,
            }));
        compose.synthetic_config = Some(SyntheticDatasetConfig {
            entries: 1,
            turns: SamplingDistribution::fixed(3.0).unwrap(),
            prompts: Some(SyntheticPromptConfig {
                input_tokens: SamplingDistribution::fixed(20.0).unwrap(),
                input_token_subtraction: 1,
                batch_size: 1,
                ..SyntheticPromptConfig::default()
            }),
            ..SyntheticDatasetConfig::default()
        });
        let dataset = registry
            .build_dataset(
                Some("synthetic"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let lengths: Vec<_> = dataset.conversations()[0]
            .turns
            .iter()
            .map(|turn| turn.input_tokens)
            .collect();
        assert_eq!(lengths, [Some(11), Some(14), Some(14)]);

        compose.synthetic_config.as_mut().unwrap().prompts = Some(SyntheticPromptConfig {
            input_tokens: SamplingDistribution::fixed(4.0).unwrap(),
            batch_size: 1,
            ..SyntheticPromptConfig::default()
        });
        let dataset = registry
            .build_dataset(
                Some("synthetic"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        assert!(
            dataset.conversations()[0]
                .turns
                .iter()
                .all(|turn| turn.input_tokens == Some(1)),
            "an overhead larger than the ISL floors every turn at one token"
        );
    }

    /// A bounded ISL is clamped as the authored request length: the shift is
    /// the overhead plus special tokens the request adds back, not the gap to
    /// the floored sampling mean (which overstates it when the floor binds).
    #[tokio::test]
    async fn bounded_isl_shift_ignores_the_prompt_floor() {
        use crate::dataset::synthesis::prompt_budget::{ChatTemplateOverhead, PromptBudget};

        let registry = LoaderRegistry::with_core_formats().unwrap();
        let load = LoadConfig::new(DatasetSource::Inline(json!({"__aiperf_synthetic": true})));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(23)));
        compose.prompt_budget =
            PromptBudget::default().with(std::sync::Arc::new(ChatTemplateOverhead {
                per_request_fixed: 0,
                per_message_wrap: 8,
            }));
        let config = |min: f64, max: f64| SyntheticDatasetConfig {
            entries: 1,
            turns: SamplingDistribution::fixed(1.0).unwrap(),
            prompts: Some(SyntheticPromptConfig {
                // Mean 4 less 8 overhead floors the body mean at 1.
                input_tokens: SamplingDistribution::fixed(4.0)
                    .unwrap()
                    .with_bounds(Some(min), Some(max))
                    .unwrap(),
                batch_size: 1,
                ..SyntheticPromptConfig::default()
            }),
            ..SyntheticDatasetConfig::default()
        };
        compose.synthetic_config = Some(config(10.0, 10.0));
        let dataset = registry
            .build_dataset(
                Some("synthetic"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        // Body 2 + overhead 8 = the authored bound 10 (the floored-mean shift
        // of 3 produced body 7, a 15-token request).
        assert_eq!(dataset.conversations()[0].turns[0].input_tokens, Some(2));

        compose.synthetic_config = Some(config(2.2, 2.8));
        let error = registry
            .build_dataset(
                Some("synthetic"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("within bounds [2.2, 2.8]"),
            "bounds without an integer must be rejected: {error}"
        );

        // `max` below overhead + the 1-token floor: the clamp would raise the
        // body to 1 and send a 9-token request above `max: 4`.
        compose.synthetic_config = Some(config(4.0, 4.0));
        let error = registry
            .build_dataset(
                Some("synthetic"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("no integer of at least 9 within bounds [4, 4]"),
            "bounds below the prompt floor must be rejected: {error}"
        );
    }

    #[tokio::test]
    async fn cache_bust_marker_budget_charges_the_first_turn_only() {
        use crate::dataset::synthesis::prompt_budget::{CacheBustMarkerOverhead, PromptBudget};

        // Oracle `_generate_text_payloads` + `first_turn_isl_adjustment`: the
        // marker rides only on the first user turn, so only that turn's body
        // shrinks by the marker's token cost (after the special-token
        // subtraction, floored at 1). Later turns keep the full ISL.
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let load = LoadConfig::new(DatasetSource::Inline(json!({"__aiperf_synthetic": true})));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(29)));
        compose.prompt_budget =
            PromptBudget::default().with(std::sync::Arc::new(CacheBustMarkerOverhead {
                first_turn_tokens: 6,
            }));
        compose.synthetic_config = Some(SyntheticDatasetConfig {
            entries: 1,
            turns: SamplingDistribution::fixed(3.0).unwrap(),
            prompts: Some(SyntheticPromptConfig {
                input_tokens: SamplingDistribution::fixed(20.0).unwrap(),
                input_token_subtraction: 1,
                batch_size: 1,
                ..SyntheticPromptConfig::default()
            }),
            ..SyntheticDatasetConfig::default()
        });
        let dataset = registry
            .build_dataset(
                Some("synthetic"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let lengths: Vec<_> = dataset.conversations()[0]
            .turns
            .iter()
            .map(|turn| turn.input_tokens)
            .collect();
        assert_eq!(lengths, [Some(13), Some(19), Some(19)]);
    }

    #[tokio::test]
    async fn raw_token_synthetic_composition_never_decodes_text() {
        use aiperf_core::tokenizers::NoDecodeTokenizer;

        let registry = LoaderRegistry::with_core_formats().unwrap();
        let load = LoadConfig::new(DatasetSource::Inline(json!({"__aiperf_synthetic": true})));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(23)));
        compose.requires_raw_token_ids = true;
        compose.synthetic_config = Some(SyntheticDatasetConfig {
            entries: 1,
            turns: SamplingDistribution::fixed(2.0).unwrap(),
            prompts: Some(
                crate::dataset::synthesis::generator::SyntheticPromptConfig {
                    input_tokens: SamplingDistribution::fixed(8.0).unwrap(),
                    batch_size: 1,
                    ..crate::dataset::synthesis::generator::SyntheticPromptConfig::default()
                },
            ),
            ..SyntheticDatasetConfig::default()
        });

        let dataset = registry
            .build_dataset(Some("synthetic"), &load, &compose, &NoDecodeTokenizer)
            .await
            .unwrap();
        let conversation = &dataset.conversations()[0];
        assert_eq!(conversation.turns.len(), 2);
        assert_eq!(
            conversation.context_mode,
            Some(ConversationContextMode::DeltasWithoutResponses)
        );
        let turn = &conversation.turns[0];
        assert!(turn.content.is_empty());
        assert_eq!(turn.input_tokens, Some(8));
        let handle = *turn.body.first().expect("raw token handle");
        let ContentMetadata::TokenIds { token_ids, .. } =
            &dataset.segments().required_node(handle).unwrap().metadata
        else {
            panic!("raw-token synthetic prompt must be stored as token IDs");
        };

        assert_eq!(token_ids.len(), 8);
        assert!(!token_ids.contains(&9));
    }

    #[tokio::test]
    async fn raw_token_prefix_pool_is_composed_without_decoding() {
        use aiperf_core::tokenizers::NoDecodeTokenizer;

        let registry = LoaderRegistry::with_core_formats().unwrap();
        let load = LoadConfig::new(DatasetSource::Inline(json!({"__aiperf_synthetic": true})));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(23)));
        compose.requires_raw_token_ids = true;
        compose.prompt_generator =
            Arc::new(crate::dataset::synthesis::CorpusPromptGeneratorFactory::random());
        compose.synthetic_config = Some(SyntheticDatasetConfig {
            entries: 1,
            prompts: Some(
                crate::dataset::synthesis::generator::SyntheticPromptConfig {
                    input_tokens: SamplingDistribution::fixed(8.0).unwrap(),
                    batch_size: 1,
                    ..crate::dataset::synthesis::generator::SyntheticPromptConfig::default()
                },
            ),
            prefixes: SyntheticPrefixConfig {
                pool_size: Some(1),
                prefix_tokens: Some(4),
                ..SyntheticPrefixConfig::default()
            },
            ..SyntheticDatasetConfig::default()
        });

        let dataset = registry
            .build_dataset(Some("synthetic"), &load, &compose, &NoDecodeTokenizer)
            .await
            .unwrap();
        let turn = &dataset.conversations()[0].turns[0];
        assert_eq!(turn.input_tokens, Some(12));
        let handle = *turn.body.first().expect("raw token handle");
        let ContentMetadata::TokenIds { token_ids, .. } =
            &dataset.segments().required_node(handle).unwrap().metadata
        else {
            panic!("raw-token synthetic prompt must be stored as token IDs");
        };

        assert_eq!(token_ids.len(), 12);
    }

    #[tokio::test]
    async fn raw_token_prefix_reuse_shares_leading_token_run() {
        let registry = LoaderRegistry::with_core_formats().unwrap();
        let load = LoadConfig::new(DatasetSource::Inline(json!({"__aiperf_synthetic": true})));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(37)));
        compose.requires_raw_token_ids = true;
        compose.prompt_generator =
            Arc::new(crate::dataset::synthesis::CorpusPromptGeneratorFactory::random());
        compose.synthetic_config = Some(SyntheticDatasetConfig {
            entries: 6,
            turns: SamplingDistribution::fixed(1.0).unwrap(),
            prompts: Some(
                crate::dataset::synthesis::generator::SyntheticPromptConfig {
                    input_tokens: SamplingDistribution::fixed(12.0).unwrap(),
                    input_token_subtraction: 0,
                    batch_size: 1,
                    prefix_reuse_fraction: 1.0,
                    prefix_reuse_ratio: 0.5,
                },
            ),
            ..SyntheticDatasetConfig::default()
        });

        let dataset = registry
            .build_dataset(
                Some("synthetic"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        assert_eq!(dataset.conversations().len(), 6);

        let expected_prefix_len = 6;
        let first = &dataset.conversations()[0].turns[0];
        let first_handle = *first.body.first().expect("raw token handle");
        let ContentMetadata::TokenIds {
            token_ids: first_tokens,
            ..
        } = &dataset
            .segments()
            .required_node(first_handle)
            .unwrap()
            .metadata
        else {
            panic!("raw-token synthetic prompt must be stored as token IDs");
        };

        assert_eq!(first_tokens.len(), 12);

        for conversation in &dataset.conversations()[1..] {
            let turn = &conversation.turns[0];
            let handle = *turn.body.first().expect("raw token handle");
            let ContentMetadata::TokenIds { token_ids, .. } =
                &dataset.segments().required_node(handle).unwrap().metadata
            else {
                panic!("raw-token synthetic prompt must be stored as token IDs");
            };

            assert_eq!(token_ids.len(), 12);
            assert_eq!(
                &token_ids[..expected_prefix_len],
                &first_tokens[..expected_prefix_len]
            );
        }
    }

    /// Fake audio generator returning a fixed, distinct duration per call so
    /// the test can tell "first value kept" apart from "all values summed".
    struct FixedDurationAudioGenerator {
        durations: std::vec::IntoIter<f64>,
    }

    impl SyntheticMediaGenerator for FixedDurationAudioGenerator {
        fn generate(&mut self) -> Result<Option<GeneratedMedia>> {
            let duration = self
                .durations
                .next()
                .expect("test drives exactly batch_size calls");
            Ok(Some(GeneratedMedia {
                kind: MediaKind::Audio,
                wire: Bytes::from_static(b"wav,AAAA"),
                duration_seconds: Some(duration),
            }))
        }
    }

    /// Fake generator that never produces media, matching Python's
    /// `VideoGenerator.generate()` returning `""` for a fully valid config
    /// whose frame count floors to zero.
    struct EmptyMediaGenerator;

    impl SyntheticMediaGenerator for EmptyMediaGenerator {
        fn generate(&mut self) -> Result<Option<GeneratedMedia>> {
            Ok(None)
        }
    }

    #[test]
    fn append_media_batch_keeps_only_first_audio_duration() {
        // Python ground truth (`_generate_audio_payloads`) captures
        // `first_duration` only from the i==0 generated item -- "the one ASR
        // endpoints actually dispatch" -- and never sums durations across an
        // audio batch. Rust's `append_media_batch` must match that exactly.
        let mut turn = Turn::default();
        let mut parent: Option<Handle> = None;
        let mut segments = LayeredSegmentBuilder::new();
        let mut generator = FixedDurationAudioGenerator {
            durations: vec![7.0, 2.0, 100.0].into_iter(),
        };

        append_media_batch(
            &mut turn,
            &mut parent,
            &mut segments,
            &mut generator,
            3,
            MediaKind::Audio,
            "input_audio",
        )
        .unwrap();

        assert_eq!(
            turn.audio_duration_seconds,
            Some(7.0),
            "audio_duration_seconds must equal the first batch item's duration, \
             not the sum of every item in the batch"
        );
    }

    #[test]
    fn append_media_batch_skips_generator_declining_to_produce_media() {
        // Python ground truth, confirmed by real execution against
        // VideoConfig(duration=0.1, fps=1, width=8, height=6, synth_type=
        // "grid_clock"): `_generate_frames` computes
        // `total_frames = int(duration * fps) == 0`, `_generate_grid_clock_
        // frames` returns an empty list without error, and
        // `_encode_frames_to_base64` returns `""` for that empty list. The
        // composer's `if data:` then skips appending, but still
        // unconditionally appends the (now-empty) Video content group to
        // `turn.videos`.
        // `append_media_batch` must mirror both: skip the declined item,
        // and still push a content group with zero handles instead of
        // erroring or omitting the group.
        let mut turn = Turn::default();
        let mut parent: Option<Handle> = None;
        let mut segments = LayeredSegmentBuilder::new();
        let mut generator = EmptyMediaGenerator;

        append_media_batch(
            &mut turn,
            &mut parent,
            &mut segments,
            &mut generator,
            2,
            MediaKind::Video,
            "video_url",
        )
        .unwrap();

        assert_eq!(
            turn.content.len(),
            1,
            "an empty content group is still pushed"
        );
        let group = &turn.content[0];
        assert_eq!(group.kind, MediaKind::Video);
        assert_eq!(group.name, "video_url");
        assert!(
            group.handles.is_empty(),
            "no handles are interned when every generate() call returns None"
        );
    }
}
