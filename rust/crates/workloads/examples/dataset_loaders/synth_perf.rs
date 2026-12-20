// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Perf+parity driver: build synthetic datasets through the native loader and
//! emit a language-neutral content hash plus timing per case.
//!
//! Companion to the Python oracle driver: both consume the same
//! engine-neutral case matrix (goldens config shape) and hash the projected
//! conversations with the same length-prefixed SHA-256 scheme, so
//! a hash mismatch is a byte-level parity break and the per-case timings are the
//! generation-performance comparison.
//!
//! Usage:
//! ```bash
//! cargo run -p aiperf-workloads --release --example dataset_loaders_synth_perf -- \
//!     --cases perf_cases.json --output rust_results.json [--reps 3] [--only a,b]
//! ```

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::str::FromStr;
use std::time::Instant;

use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::rng::{RngRoot, SamplingDistribution};
use aiperf_core::segment_store::segment::{ContentMetadata, MediaKind};
use aiperf_core::tokenizers::HuggingFaceTokenizer;
use aiperf_core::tokenizers::NativeTiktokenTokenizer;
use aiperf_core::tokenizers::TiktokenEncoding;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::loaders::LoaderRegistry;
use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
use aiperf_workloads::dataset::model::{ContentGroup, Turn};
use aiperf_workloads::dataset::synthesis::generator::{
    SyntheticAudioConfig, SyntheticAudioFormat, SyntheticDatasetConfig, SyntheticImageConfig,
    SyntheticImageFormat, SyntheticImageSource, SyntheticPrefixConfig, SyntheticPromptConfig,
    SyntheticRankingsConfig, SyntheticVideoConfig, SyntheticVideoFormat, SyntheticVideoPattern,
};
use aiperf_workloads::dataset::{Dataset, DatasetSource, LoadConfig};
use base64::Engine;
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};

#[derive(Deserialize)]
struct CasesFile {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    seed: u64,
    config: CaseConfig,
}

#[derive(Deserialize)]
struct CaseConfig {
    entries: usize,
    turns: Option<Dist>,
    turn_delay: Option<TurnDelay>,
    prompts: Option<Prompts>,
    prefix: Option<Prefix>,
    images: Option<Images>,
    audio: Option<Audio>,
    video: Option<Video>,
    rankings: Option<Rankings>,
}

#[derive(Deserialize)]
struct Dist {
    kind: String,
    mean: f64,
    stddev: f64,
}

#[derive(Deserialize)]
struct TurnDelay {
    dist: Dist,
    ratio: f64,
}

#[derive(Deserialize)]
struct Prompts {
    isl: Dist,
    osl: Option<Dist>,
}

#[derive(Deserialize)]
struct Prefix {
    pool_size: usize,
    length: usize,
}

#[derive(Deserialize)]
struct Images {
    batch_size: usize,
    width: Dist,
    height: Dist,
    format: String,
    source: String,
}

#[derive(Deserialize)]
struct Audio {
    batch_size: usize,
    length: Dist,
    format: String,
    sample_rates_hz: Vec<u32>,
    depths: Vec<u16>,
    channels: u16,
}

#[derive(Deserialize)]
struct Video {
    batch_size: usize,
    duration: f64,
    fps: u32,
    width: u32,
    height: u32,
    synth_type: String,
    format: String,
    codec: String,
}

#[derive(Deserialize)]
struct Rankings {
    passages: Dist,
    passage_tokens: Dist,
    query_tokens: Dist,
}

fn dist(value: &Dist) -> SamplingDistribution {
    match value.kind.as_str() {
        "fixed" => SamplingDistribution::fixed(value.mean),
        "normal" => SamplingDistribution::normal(value.mean, value.stddev),
        other => panic!("unknown distribution kind {other:?}"),
    }
    .expect("corpus distributions are valid")
}

fn synthetic_config(config: &CaseConfig) -> SyntheticDatasetConfig {
    SyntheticDatasetConfig {
        entries: config.entries,
        turns: config
            .turns
            .as_ref()
            .map(dist)
            .unwrap_or_else(|| SamplingDistribution::fixed(1.0).unwrap()),
        turn_delay_ms: config
            .turn_delay
            .as_ref()
            .map(|delay| dist(&delay.dist))
            .unwrap_or_else(|| SamplingDistribution::fixed(0.0).unwrap()),
        turn_delay_ratio: config.turn_delay.as_ref().map_or(1.0, |d| d.ratio),
        prompts: config
            .prompts
            .as_ref()
            .map(|prompts| SyntheticPromptConfig {
                input_tokens: dist(&prompts.isl),
                ..SyntheticPromptConfig::default()
            }),
        prefixes: config
            .prefix
            .as_ref()
            .map_or_else(SyntheticPrefixConfig::default, |prefix| {
                SyntheticPrefixConfig {
                    pool_size: Some(prefix.pool_size),
                    prefix_tokens: Some(prefix.length),
                    ..SyntheticPrefixConfig::default()
                }
            }),
        images: config.images.as_ref().map(|images| {
            assert_eq!(images.format, "png");
            assert_eq!(images.source, "noise");
            SyntheticImageConfig {
                batch_size: images.batch_size,
                width: dist(&images.width),
                height: dist(&images.height),
                format: SyntheticImageFormat::Png,
                source: SyntheticImageSource::Noise,
                ..SyntheticImageConfig::default()
            }
        }),
        audio: config.audio.as_ref().map(|audio| {
            assert_eq!(audio.format, "wav");
            SyntheticAudioConfig {
                batch_size: audio.batch_size,
                duration_seconds: dist(&audio.length),
                format: SyntheticAudioFormat::Wav,
                sample_rates_hz: audio.sample_rates_hz.clone(),
                bit_depths: audio.depths.clone(),
                channels: audio.channels,
            }
        }),
        video: config.video.as_ref().map(|video| {
            assert_eq!(video.synth_type, "moving_shapes");
            assert_eq!(video.format, "webm");
            SyntheticVideoConfig {
                batch_size: video.batch_size,
                dimensions_enabled: true,
                width: video.width,
                height: video.height,
                duration_seconds: video.duration,
                frames_per_second: video.fps,
                format: SyntheticVideoFormat::WebM,
                codec: video.codec.clone(),
                pattern: SyntheticVideoPattern::MovingShapes,
                ..SyntheticVideoConfig::default()
            }
        }),
        rankings: config
            .rankings
            .as_ref()
            .map(|rankings| SyntheticRankingsConfig {
                passages: dist(&rankings.passages),
                passage_tokens: dist(&rankings.passage_tokens),
                query_tokens: dist(&rankings.query_tokens),
            }),
    }
}

/// Language-neutral length-prefixed SHA-256 over the projected conversations
/// (mirrors the Python driver's `Hasher` exactly).
struct Hasher(Sha256);

impl Hasher {
    fn new() -> Self {
        Self(Sha256::new())
    }

    fn u8(&mut self, value: u8) {
        self.0.update([value]);
    }

    fn s(&mut self, value: &str) {
        self.0.update((value.len() as u64).to_be_bytes());
        self.0.update(value.as_bytes());
    }

    fn i64(&mut self, value: i64) {
        self.0.update(value.to_be_bytes());
    }

    fn f64(&mut self, value: f64) {
        self.0.update(value.to_bits().to_be_bytes());
    }

    fn opt_s(&mut self, value: Option<&str>) {
        match value {
            None => self.u8(0),
            Some(value) => {
                self.u8(1);
                self.s(value);
            }
        }
    }

    fn opt_i64(&mut self, value: Option<i64>) {
        match value {
            None => self.u8(0),
            Some(value) => {
                self.u8(1);
                self.i64(value);
            }
        }
    }

    fn opt_f64(&mut self, value: Option<f64>) {
        match value {
            None => self.u8(0),
            Some(value) => {
                self.u8(1);
                self.f64(value);
            }
        }
    }

    fn hexdigest(self) -> String {
        format!("{:x}", self.0.finalize())
    }
}

#[derive(Default, serde::Serialize)]
struct Counts {
    entries: u64,
    turns: u64,
    texts: u64,
    text_chars: u64,
    images: u64,
    image_pixels: u64,
    audios: u64,
    audio_payload_bytes: u64,
    videos: u64,
}

fn resolve_text(dataset: &Dataset, handle: Handle) -> String {
    match dataset
        .segments()
        .required_node(handle)
        .expect("handle resolves")
        .metadata
    {
        ContentMetadata::Text { .. } => String::from_utf8(
            dataset
                .segments()
                .bytes(dataset.segments().view(handle).unwrap())
                .unwrap()
                .to_vec(),
        )
        .expect("text is UTF-8"),
        other => panic!("expected a text payload, got {other:?}"),
    }
}

fn resolve_media_wire(dataset: &Dataset, handle: Handle) -> String {
    match dataset
        .segments()
        .required_node(handle)
        .expect("handle resolves")
        .metadata
    {
        ContentMetadata::Media { .. } => String::from_utf8(
            dataset
                .segments()
                .bytes(dataset.segments().view(handle).unwrap())
                .unwrap()
                .to_vec(),
        )
        .expect("media wire strings are UTF-8"),
        other => panic!("expected a media payload, got {other:?}"),
    }
}

fn hash_turn(dataset: &Dataset, hasher: &mut Hasher, counts: &mut Counts, turn: &Turn) {
    hasher.opt_s(turn.model.as_ref().map(|m| m.as_str()));
    hasher.opt_s(turn.role.as_deref());
    hasher.opt_f64(turn.timestamp_ms);
    hasher.opt_f64(turn.delay_ms);
    hasher.opt_i64(turn.max_tokens.map(i64::from));

    let groups_of = |kind: MediaKind| -> Vec<&ContentGroup> {
        turn.content
            .iter()
            .filter(|group| group.kind == kind)
            .collect()
    };

    let text_groups = groups_of(MediaKind::Text);
    hasher.i64(text_groups.len() as i64);
    for group in text_groups {
        hasher.s(&group.name);
        hasher.i64(group.handles.len() as i64);
        for handle in &group.handles {
            let text = resolve_text(dataset, *handle);
            counts.texts += 1;
            // Unicode scalar count, matching Python's `len(str)` on the oracle side.
            counts.text_chars += text.chars().count() as u64;
            hasher.s(&text);
        }
    }

    let image_groups = groups_of(MediaKind::Image);
    hasher.i64(image_groups.len() as i64);
    for group in image_groups {
        hasher.s(&group.name);
        hasher.i64(group.handles.len() as i64);
        for handle in &group.handles {
            let wire = resolve_media_wire(dataset, *handle);
            let comma = wire.find(',').expect("image wire has a comma");
            let wire_prefix = &wire[..=comma];
            let raw = base64::engine::general_purpose::STANDARD
                .decode(&wire[comma + 1..])
                .expect("image payload is base64");
            let decoded = image::load_from_memory(&raw)
                .expect("image payload decodes")
                .to_rgb8();
            let digest = format!("{:x}", Sha256::digest(decoded.as_raw()));
            counts.images += 1;
            counts.image_pixels += u64::from(decoded.width()) * u64::from(decoded.height());
            hasher.s(wire_prefix);
            hasher.i64(i64::from(decoded.width()));
            hasher.i64(i64::from(decoded.height()));
            hasher.s(&digest);
        }
    }

    let audio_groups = groups_of(MediaKind::Audio);
    hasher.i64(audio_groups.len() as i64);
    for group in audio_groups {
        hasher.s(&group.name);
        hasher.i64(group.handles.len() as i64);
        for handle in &group.handles {
            let wire = resolve_media_wire(dataset, *handle);
            let comma = wire.find(',').expect("audio wire has a comma");
            counts.audios += 1;
            counts.audio_payload_bytes += base64::engine::general_purpose::STANDARD
                .decode(&wire[comma + 1..])
                .expect("audio payload is base64")
                .len() as u64;
            hasher.s(&wire);
        }
    }

    let video_groups = groups_of(MediaKind::Video);
    hasher.i64(video_groups.len() as i64);
    for group in video_groups {
        hasher.s(&group.name);
        hasher.i64(group.handles.len() as i64);
        for handle in &group.handles {
            let wire = resolve_media_wire(dataset, *handle);
            let comma = wire.find(',').expect("video wire has a comma");
            counts.videos += 1;
            hasher.s(&wire[..=comma]);
        }
    }

    hasher.opt_f64(turn.audio_duration_seconds);
}

fn hash_dataset(dataset: &Dataset) -> (String, Counts) {
    let mut hasher = Hasher::new();
    let mut counts = Counts::default();
    let conversations = dataset.conversations();
    hasher.i64(conversations.len() as i64);
    for conversation in conversations {
        counts.entries += 1;
        hasher.s(conversation.session_id.as_str());
        hasher.i64(conversation.turns.len() as i64);
        for turn in &conversation.turns {
            counts.turns += 1;
            hash_turn(dataset, &mut hasher, &mut counts, turn);
        }
    }
    (hasher.hexdigest(), counts)
}

#[derive(serde::Serialize)]
struct CaseResult {
    seed: u64,
    reps: Vec<f64>,
    best_seconds: f64,
    content_sha256: String,
    counts: Counts,
}

fn main() {
    // Prove the shipped default RNG backend.
    // SAFETY: runs before the Tokio runtime (and its worker threads) exist.
    unsafe { std::env::remove_var("AIPERF_RNG_BACKEND") };
    tokio::runtime::Runtime::new()
        .expect("tokio runtime builds")
        .block_on(run());
}

async fn run() {
    let mut cases_path = None;
    let mut output_path = None;
    let mut reps = 3_usize;
    let mut only: Option<Vec<String>> = None;
    let mut tokenizer_spec = "cl100k_base".to_string();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--cases" => cases_path = Some(args.next().expect("--cases value")),
            "--output" => output_path = Some(args.next().expect("--output value")),
            "--reps" => {
                reps = args
                    .next()
                    .expect("--reps value")
                    .parse()
                    .expect("reps usize")
            }
            "--tokenizer" => {
                tokenizer_spec = args.next().expect("--tokenizer value");
            }
            "--only" => {
                only = Some(
                    args.next()
                        .expect("--only value")
                        .split(',')
                        .map(str::to_owned)
                        .collect(),
                )
            }
            other => panic!("unknown argument {other:?}"),
        }
    }
    let cases_path = cases_path.expect("--cases is required");
    let output_path = output_path.expect("--output is required");

    let cases: CasesFile =
        serde_json::from_str(&std::fs::read_to_string(&cases_path).expect("cases file reads"))
            .expect("cases file parses");

    let tokenizer: Box<dyn TextTokenizer> = match tokenizer_spec.split_once(':') {
        // Bare names must resolve to a known built-in tiktoken encoding; a typo
        // must never silently benchmark the wrong tokenizer.
        None => Box::new(TiktokenTokenizer::new(
            TiktokenEncoding::from_str(&tokenizer_spec).expect("known tiktoken encoding name"),
        )),
        Some(("hf", directory)) => Box::new(
            HuggingFaceTokenizer::from_directory(directory).expect("HF tokenizer directory loads"),
        ),
        Some(("native", directory)) => Box::new(
            NativeTiktokenTokenizer::from_directory(directory)
                .expect("native tiktoken model directory loads"),
        ),
        Some((other, _)) => panic!("unknown tokenizer scheme {other:?} (want hf: or native:)"),
    };

    let mut results = serde_json::Map::new();
    for case in &cases.cases {
        if let Some(only) = &only
            && !only.contains(&case.name)
        {
            continue;
        }
        let is_rankings = case.config.rankings.is_some();
        let marker = if is_rankings {
            json!({"__aiperf_synthetic_rankings": true})
        } else {
            json!({"__aiperf_synthetic": true})
        };
        let format = if is_rankings {
            "synthetic_rankings"
        } else {
            "synthetic"
        };

        let mut digest = None;
        let mut counts = None;
        let mut reps_seconds = Vec::new();
        for _ in 0..reps {
            let registry = LoaderRegistry::with_core_formats().expect("core formats register");
            let load = LoadConfig::new(DatasetSource::Inline(marker.clone()));
            let mut compose = ComposeConfig::new("test-model", RngRoot::new(Some(case.seed)));
            compose.synthetic_config = Some(synthetic_config(&case.config));
            compose.output_length_distribution = case
                .config
                .prompts
                .as_ref()
                .and_then(|prompts| prompts.osl.as_ref())
                .map(dist);

            let start = Instant::now();
            let dataset = registry
                .build_dataset(Some(format), &load, &compose, tokenizer.as_ref())
                .await
                .unwrap_or_else(|error| panic!("{}: build_dataset: {error}", case.name));
            let elapsed = start.elapsed().as_secs_f64();

            let (case_digest, case_counts) = hash_dataset(&dataset);
            match &digest {
                None => {
                    digest = Some(case_digest);
                    counts = Some(case_counts);
                }
                Some(previous) => assert_eq!(
                    *previous, case_digest,
                    "{}: non-deterministic across reps",
                    case.name
                ),
            }
            reps_seconds.push(elapsed);
            eprintln!("{}: rep total={elapsed:.3}s", case.name);
        }

        let best = reps_seconds.iter().copied().fold(f64::INFINITY, f64::min);
        results.insert(
            case.name.clone(),
            serde_json::to_value(CaseResult {
                seed: case.seed,
                reps: reps_seconds,
                best_seconds: best,
                content_sha256: digest.expect("at least one rep"),
                counts: counts.expect("at least one rep"),
            })
            .expect("result serializes"),
        );
    }

    let document = json!({"driver": "rust", "cases": results});
    std::fs::write(
        &output_path,
        format!(
            "{}\n",
            serde_json::to_string_pretty(&document).expect("render")
        ),
    )
    .expect("output writes");
    eprintln!("wrote {output_path}");
}
