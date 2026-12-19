// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hugging Face automatic-speech-recognition dataset format.
//!
//! Provides a configurable audio column, decode-disabled raw bytes, WAV
//! normalization, probed duration metadata (absent when the probe fails but
//! the clip still decodes), the fixed transcription prompt, a 30-second
//! default cap, and row skipping for absent/invalid/long audio. Path-backed
//! rows are probed from a bounded header prefix (WAV and native FLAC natively,
//! ffprobe for anything else) ahead of any full read, matching the oracle's
//! `sf.info`-first order; when that bounded read already reached
//! end of file, its buffer is the clip and serves as the body instead of a
//! second read. A probe that cannot run at all — a missing ffprobe for audio
//! neither header can answer — fails the load instead of silently loading a
//! subset of the corpus. Remote audio
//! assets use the injected dataset fetcher and therefore the same
//! Clock-injected hyper stack as row downloads; under a cache-only acquisition
//! policy a remote clip is refused before that fetcher is touched, failing the
//! load.

/// Package handle applying this crate's ASR dataset-format bundle.
#[derive(Clone, Copy, Debug, Default)]
pub struct BuiltinAsrDatasetFormats;

/// Private marker selecting this bundle's dataset-format registrations.
struct BuiltinAsrDatasetFormatsMarker;

/// The bundle selector a built-in ASR dataset-format declaration names.
pub(crate) fn builtin_asr_dataset_formats_bundle_type_id() -> std::any::TypeId {
    std::any::TypeId::of::<BuiltinAsrDatasetFormatsMarker>()
}

impl BuiltinAsrDatasetFormats {
    /// Apply this bundle's dataset-format registrations to `registry`.
    pub fn apply(
        registry: &mut crate::dataset::loaders::LoaderRegistry,
    ) -> crate::dataset::Result<()> {
        crate::dataset::loaders::apply_dataset_format_bundle::<BuiltinAsrDatasetFormatsMarker>(
            registry,
        )
    }
}

/// Link anchor for this crate's dataset-format registrations.
///
/// A crate that composes the dataset-format registry calls this so the linker
/// keeps this crate, and with it every format it registers, in the binary.
#[inline(never)]
pub fn link() {
    std::hint::black_box(BuiltinAsrDatasetFormats);
}

use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use serde_json::Value;
use smallvec::smallvec;

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::fetch::DatasetFetcher;
use crate::dataset::loaders::compose::{ComposeConfig, Composer, SessionIdGenerator};
use crate::dataset::synthesis::generator::{
    audio_duration_seconds, ffprobe_path_duration, flac_duration, wav_duration, wav_prefix_duration,
};

pub mod audio;
use crate::dataset::huggingface::{load_public_rows, load_public_rows_capped};
use crate::dataset::loader::{DatasetLoader, DatasetProbe, DatasetSource, LoadConfig, RawRow};
use crate::dataset::media::decode_embedded_audio;
use crate::dataset::model::{ContentGroup, Conversation, Turn};

use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::segment_store::{LayeredSegmentBuilder, MediaKind};

const ASR_PROMPT: &str = "Transcribe this audio.";
const DEFAULT_MAX_DURATION_SECONDS: f64 = 30.0;
const NORMALIZED_AUDIO_FIELD: &str = "__aiperf_asr_wav";
const DURATION_FIELD: &str = "__aiperf_asr_duration_seconds";
/// Bytes read from a path-backed file for the header probe: WAV
/// durations come from the `data` chunk header inside this prefix, clamped
/// to the file's actual length (libsndfile's `min(declared, actual)`,
/// verified against the oracle by execution), so a header whose `data`
/// chunk's 8-byte header does not end within the prefix is unreadable and
/// the row is skipped — a bounded-read capability boundary (not a security
/// boundary) that the oracle's seeking `sf.info` and the full-buffer
/// parse do not have.
const PATH_HEADER_PROBE_BYTES: usize = 256 * 1024;

/// Path-backed file I/O accounting for one load.
///
/// The counters exist so a test can prove how many times a clip is read;
/// they are per-loader-instance rather than process-global so parallel tests
/// cannot observe each other. In a non-test build this is a zero-sized value
/// whose recording methods compile to nothing.
#[derive(Debug, Clone, Default)]
struct PathIo {
    #[cfg(test)]
    counts: Arc<PathIoCounts>,
}

#[cfg(test)]
#[derive(Debug, Default)]
struct PathIoCounts {
    /// Header-probe opens of a path-backed clip.
    probe_opens: AtomicUsize,
    /// Whole-file reads of a path-backed clip (the second read today).
    full_reads: AtomicUsize,
}

impl PathIo {
    fn probe_opened(&self) {
        #[cfg(test)]
        self.counts.probe_opens.fetch_add(1, Ordering::Relaxed);
    }

    fn full_read(&self) {
        #[cfg(test)]
        self.counts.full_reads.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
impl PathIo {
    fn probe_opens(&self) -> usize {
        self.counts.probe_opens.load(Ordering::Relaxed)
    }

    fn full_reads(&self) -> usize {
        self.counts.full_reads.load(Ordering::Relaxed)
    }
}

/// Hugging Face ASR loader and audio normalizer.
#[derive(Debug, Clone, Default)]
pub struct HfAsrDatasetLoader {
    /// Test seam mirroring the upstream loader's mocks: the
    /// in-memory duration probe can be forced to report unknown so the
    /// decodable-with-unknown-duration path is pinned without an ffprobe
    /// fixture.
    #[cfg(test)]
    force_unknown_duration: bool,
    /// Process-local injection for dependency failures without mutating env.
    #[cfg(test)]
    decoder_library: Option<PathBuf>,
    /// Path-backed I/O accounting: a zero-sized no-op in a shipped build.
    path_io: PathIo,
}

/// Why the ASR loader dropped rows, counted per cause.
///
/// The causes are counted apart because each calls for a different user
/// action, and the single "absent, invalid, or over-30s" total this replaces
/// told the user none of them: a missing column means the wrong
/// `audio_column`; a failed download is a network, proxy, or credential
/// problem; an over-cap clip means the corpus is simply too long; an
/// undecodable clip means corrupt or unsupported audio.
#[derive(Debug, Default)]
struct SkipReasons {
    /// The row has no `audio_column` member at all.
    missing_column: usize,
    /// The audio value carries no usable `bytes`/`src`/`path`/string reference.
    unreferenceable: usize,
    /// The reference is present but its embedded payload could not be decoded.
    invalid_reference: usize,
    /// A remote audio body could not be downloaded.
    fetch_failed: usize,
    /// First download failure, bounded and already redacted by the fetcher.
    fetch_error: Option<String>,
    /// A path-backed clip's duration probe failed, so the row was skipped
    /// without ever being read.
    unreadable_duration: usize,
    /// The probed duration exceeded the configured cap.
    over_max_duration: usize,
    /// A path-backed clip's full read failed after its probe admitted it.
    read_failed: usize,
    /// The audio decoded but was not a supported/corrupt-free clip.
    invalid_audio: usize,
    /// First audio-decoding failure detail, shared by both invalid causes.
    decode_error: Option<String>,
}

/// Longest failure detail carried into the skip summary.
const MAX_SKIP_DETAIL_CHARS: usize = 400;

impl SkipReasons {
    fn total(&self) -> usize {
        self.missing_column
            + self.unreferenceable
            + self.invalid_reference
            + self.fetch_failed
            + self.unreadable_duration
            + self.over_max_duration
            + self.read_failed
            + self.invalid_audio
    }

    /// Keep the first detail for a cause: later rows usually repeat it, and one
    /// example is what makes the summary actionable.
    fn record_detail(slot: &mut Option<String>, detail: impl Into<String>) {
        if slot.is_none() {
            let detail = detail.into();
            *slot = Some(match detail.char_indices().nth(MAX_SKIP_DETAIL_CHARS) {
                Some((end, _)) => format!("{}…", &detail[..end]),
                None => detail,
            });
        }
    }

    /// Render the non-zero causes, in the order a user is most likely to act on
    /// them. Zero causes are omitted so the summary names only what happened.
    fn describe(&self, max_duration: f64, audio_column: &str) -> String {
        if self.total() == 0 {
            return format!("the source returned no rows with an {audio_column:?} column");
        }
        let mut parts = Vec::new();
        let mut push = |count: usize, label: String| {
            if count > 0 {
                parts.push(format!("{count} {label}"));
            }
        };
        push(
            self.missing_column,
            format!("missing the {audio_column:?} column"),
        );
        push(
            self.unreferenceable,
            "with no usable audio reference".into(),
        );
        push(
            self.invalid_reference,
            match &self.decode_error {
                Some(error) => {
                    format!("with an undecodable embedded audio payload (first: {error})")
                }
                None => "with an undecodable embedded audio payload".into(),
            },
        );
        push(
            self.fetch_failed,
            match &self.fetch_error {
                Some(error) => format!("whose remote audio download failed (first: {error})"),
                None => "whose remote audio download failed".into(),
            },
        );
        push(
            self.unreadable_duration,
            "whose path-backed audio duration could not be probed".into(),
        );
        push(
            self.over_max_duration,
            format!("over the {max_duration}s duration cap"),
        );
        push(
            self.read_failed,
            "whose path-backed audio file could not be read".into(),
        );
        push(
            self.invalid_audio,
            match &self.decode_error {
                Some(error) => format!("with undecodable audio (first: {error})"),
                None => "with undecodable audio".into(),
            },
        );
        parts.join(", ")
    }
}

#[derive(Default)]
struct DecoderOmissions {
    counts: [usize; 3],
    details: [Option<String>; 3],
}

impl DecoderOmissions {
    fn record(&mut self, class: audio::DependencyClass, detail: String) {
        let index = class.index();
        self.counts[index] += 1;
        if self.details[index].is_none() {
            self.details[index] = Some(detail);
        }
    }

    fn warn(&self) {
        for class in audio::DependencyClass::ALL {
            let index = class.index();
            if let Some(detail) = &self.details[index] {
                tracing::warn!(class = class.name(), omitted_rows = self.counts[index], diagnostic = %detail, "ASR omitted audio rows because a native decoder dependency failed");
            }
        }
    }

    fn diagnostic(&self) -> Option<String> {
        let details: Vec<_> = audio::DependencyClass::ALL
            .into_iter()
            .filter_map(|class| {
                let index = class.index();
                self.details[index]
                    .as_ref()
                    .map(|detail| format!("{}={}: {detail}", class.name(), self.counts[index]))
            })
            .collect();
        (!details.is_empty())
            .then(|| format!("ASR decoder dependency omissions: {}", details.join("; ")))
    }

    fn total(&self) -> usize {
        self.counts.iter().sum()
    }
}

/// ASR row-to-conversation composer.
#[derive(Debug, Clone, Copy, Default)]
pub struct HfAsrComposer;

#[async_trait]
impl DatasetLoader for HfAsrDatasetLoader {
    fn name(&self) -> &str {
        "hf_asr"
    }

    fn can_load(&self, probe: &DatasetProbe) -> bool {
        probe
            .value
            .as_ref()
            .and_then(|value| value.get("__aiperf_hf_asr"))
            .and_then(Value::as_bool)
            == Some(true)
    }

    // `load_public_rows` reads a local Parquet file through
    // `jsonl_or_json_rows`, so this format accepts one even though it is not a
    // Parquet-native loader. It takes a single file, never a shard directory.
    fn reads_parquet(&self) -> bool {
        true
    }
    fn reads_parquet_directories(&self) -> bool {
        false
    }

    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        let audio_column = config
            .options
            .get("audio_column")
            .and_then(Value::as_str)
            .unwrap_or("audio");
        let max_duration = config
            .options
            .get("max_audio_duration_seconds")
            .and_then(Value::as_f64)
            .unwrap_or(DEFAULT_MAX_DURATION_SECONDS);
        if !max_duration.is_finite() || max_duration <= 0.0 {
            return Err(DatasetError::Validation(
                "max_audio_duration_seconds must be finite and positive".into(),
            ));
        }
        let max_conversations = config
            .options
            .get("max_conversations")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok());
        // A zero cap is not "load nothing": it is a nonsensical bound that the
        // growing window cannot satisfy, and on a Hugging Face source it would
        // otherwise reach `validate_hugging_face_coordinates` and be reported
        // as "Hugging Face max_rows must be positive" — naming an option the
        // author never set. Reject it here, by its own name, before any read.
        if max_conversations == Some(0) {
            return Err(DatasetError::Validation(
                "ASR max_conversations must be positive when configured".into(),
            ));
        }
        // The conversation cap bounds the *read*, not just the output. A row
        // can be skipped (absent, invalid, or over-long audio), so the read
        // window starts at the cap and grows geometrically until the cap is
        // met or the source is exhausted. Every window is a prefix of the
        // next, and `processed` skips the rows an earlier window already
        // handled, so each row is classified exactly once and the retained
        // rows are the same first-N survivors the uncapped read produces.
        //
        // This holds for a Hugging Face source too. The registry clears the
        // source's own `max_rows` for a filtering loader like this one, so the
        // cap has to be re-established here: without it `load_public_rows`
        // reads the whole reported split and every row of it is fetched,
        // probed, and normalized before the fold below applies the cap. A
        // Hugging Face source reads its bound from
        // `DatasetSource::HuggingFace::max_rows`, not `LoadConfig::max_rows`,
        // so both are set on the attempt.
        //
        // Cost regime (accepted trade-off): each window re-reads the split from
        // offset 0 rather than resuming where the previous window stopped. For
        // a local file that is a cheap re-decode. For a Hugging Face source it
        // is a fresh acquisition per window, and an unpinned Dataset Viewer
        // `/rows` page is never cached (`rows_page_cache_key` returns `None`
        // without a pinned revision), so every page is re-fetched. The page
        // count is therefore the sum of the window sizes, not the size of the
        // final window: a 20,000-row split with a 1,000-row cap and ~5 %
        // survival reads 1,000 + 2,000 + 4,000 + 8,000 + 16,000 + 20,000 =
        // 51,000 rows, i.e. 510 page requests versus a single whole-split read
        // of
        // 200. The cap is a clear win when most rows survive (the common case:
        // one or two windows) and becomes a slowdown plus a Viewer throttle
        // risk when the split has to be read nearly to the end —
        // `ROWS_PAGE_CONCURRENCY`'s own documentation records Viewer throttling
        // between 75 and 300 requests on one shared egress.
        //
        // An alternative exists in the same crate: `load_public_rows_windowed`
        // with an `HfLoadCursor` pages a single acquisition forward instead of
        // re-acquiring from offset 0, which would avoid both the request
        // amplification and the splice (the Hugging Face and Mooncake loaders
        // already use it). It is not usable here: its revision-pinned branch
        // deliberately falls back to a full `load_public_rows` and truncates
        // afterwards, so a pinned source would lose the bound this cap exists
        // to provide, and its cursor is keyed on already-resolved coordinates,
        // so a source whose subset or split is unresolved re-resolves and
        // re-reads page 0 on every call instead of advancing.
        //
        // Source identity (accepted limitation): every window calls
        // `load_hugging_face_rows` again. A transient non-429 Viewer error on a
        // later window falls back to the repository artifacts at `main` — a
        // different acquisition, with stored column values instead of Viewer
        // asset references. Because each window re-reads from offset 0 and
        // `skip(start)` lines rows up by position, a fallback on window k would
        // splice rows from two different sequences, duplicating or dropping
        // rows. A single acquisition cannot mix sources within one load. The
        // fallback is not silent — `warn_dataset_viewer_fallback` emits a
        // warning at every fallback site — but that warning describes only the
        // representation change (base64 `data:` URLs instead of Viewer asset
        // references); it does not say that rows from two acquisitions were
        // spliced, so an operator reading the log would conclude the
        // mixed-source condition was disclosed and handled. This is documented
        // rather than pinned: pinning the source across windows would need the
        // acquisition path plumbed out of `load_hugging_face_rows`. A split
        // small enough to need only one window, or a Viewer that stays up for
        // the whole load, is unaffected; a mid-load Viewer failure is already
        // an abnormal run.
        let mut skips = SkipReasons::default();
        let mut decoder_omissions = DecoderOmissions::default();
        // Shared by every phase-1 task: cloning an `Arc<str>` is a refcount
        // bump, so the per-row fan-out adds no per-row string allocation.
        let shared_audio_column: Arc<str> = Arc::from(audio_column);
        let bearer_token = config.bearer_token.as_deref().map(Arc::<str>::from);
        let mut normalized: Vec<RawRow> = Vec::new();
        let mut processed = 0_usize;
        let mut read_cap = max_conversations;
        loop {
            let rows = match read_cap {
                Some(cap) => {
                    let mut attempt = config.clone();
                    attempt.max_rows = Some(cap);
                    if let DatasetSource::HuggingFace { max_rows, .. } = &mut attempt.source {
                        *max_rows = Some(cap);
                    }
                    load_public_rows_capped(&attempt).await?
                }
                None => load_public_rows(config).await?,
            };
            let exhausted = read_cap.is_none_or(|cap| rows.len() < cap);
            let start = processed;
            processed = rows.len();
            // Phase 1 (concurrent, order-preserving): classify each row, fetch
            // a remote clip, and probe its duration. Every row's work is
            // independent I/O — a remote fetch, a header probe, or an ffprobe
            // subprocess — so a bounded window across the executor turns a
            // serial per-row latency into a small multiple of the slowest row.
            // Rows are prepared in [`ASR_BATCH_ROWS`] chunks so the decoded
            // clips retained between the fan-out and the fold stay bounded;
            // outcomes are stored in their row's slot and folded in row order,
            // so the accepted prefix, the skip counters, and the first reported
            // failure are exactly what a serial pass over the same read window
            // produces. A fatal row (a probe that cannot run, or a remote clip
            // under cache-only acquisition) anywhere in that window fails the
            // load, even past the point where a conversation cap would have
            // stopped a serial pass: the load fails closed. The CPU-bound
            // normalize-and-frame step is deferred to phase 2 so it can run
            // concurrently: on a wide row group that step is the load's
            // second-largest cost after the source read itself.
            //
            // The window is a prefix of the previous one, so the rows an
            // earlier window already classified are skipped rather than moved
            // out of the vector, and the remainder is consumed as an owning
            // iterator: [`row_chunks`] advances each row exactly once, so the
            // traversal is linear in the corpus. Draining the vector's front
            // instead re-moves every remaining row per chunk, which is
            // quadratic in the corpus and invisible at the batch-sized
            // benchmarks.
            let rows = rows.into_iter().skip(start);
            let mut ready: Vec<ReadyClip> = Vec::with_capacity(ASR_BATCH_ROWS);
            let mut outcomes: Vec<ClipOutcome> = Vec::with_capacity(ASR_BATCH_ROWS);
            for chunk in row_chunks(rows, ASR_BATCH_ROWS) {
                // Flush the survivors of the previous chunk before this
                // chunk's clips are decoded, so the clips retained in `ready`
                // and this chunk's decoded clips never coexist: peak retention
                // stays [`ASR_BATCH_ROWS`], not the 2x that a full next chunk
                // alongside a nearly-full `ready` reaches. Limiting the next
                // chunk to `ASR_BATCH_ROWS - ready.len()` would instead collapse
                // to one-row chunks whenever survivors accumulate behind
                // skipped rows, stalling phase 1's concurrency window.
                if !ready.is_empty() {
                    outcomes.extend(
                        normalize_clips(self, max_duration, std::mem::take(&mut ready)).await?,
                    );
                }
                let phase1 = prepare_clips(
                    self,
                    &config.fetcher,
                    config.acquisition.is_cache_only(),
                    bearer_token.clone(),
                    max_duration,
                    &shared_audio_column,
                    chunk,
                )
                .await?;
                fold_phase1_outcomes(
                    self,
                    max_duration,
                    phase1,
                    &mut ready,
                    &mut outcomes,
                    &mut skips,
                )
                .await?;
            }
            // Phase 2 (concurrent, order-preserving): normalize each clip and frame
            // it on the blocking pool. The per-clip work is independent and
            // CPU-bound, so it runs concurrently instead of serially on the load's
            // executor thread; the results keep the phase-1 order. Batches were
            // already normalized above; this flushes the remainder.
            if !ready.is_empty() {
                outcomes.extend(normalize_clips(self, max_duration, ready).await?);
            }
            // Phase 3 (ordered): fold the outcomes back into the retained rows,
            // applying the conversation cap to the accepted prefix exactly as a
            // serial pass would.
            for outcome in outcomes {
                match outcome {
                    ClipOutcome::Normalized(row) => {
                        normalized.push(row);
                        if max_conversations.is_some_and(|cap| normalized.len() >= cap) {
                            break;
                        }
                    }
                    ClipOutcome::Dependency { class, detail } => {
                        decoder_omissions.record(class, detail);
                    }
                    ClipOutcome::InvalidAudio { detail } => {
                        skips.invalid_audio += 1;
                        SkipReasons::record_detail(&mut skips.decode_error, detail);
                    }
                    ClipOutcome::OverMaxDuration => {
                        skips.over_max_duration += 1;
                    }
                    ClipOutcome::NotObject { origin } => {
                        return Err(DatasetError::Validation(format!(
                            "{origin}: ASR row must be an object"
                        )));
                    }
                }
            }
            if max_conversations.is_none_or(|cap| normalized.len() >= cap) || exhausted {
                break;
            }
            read_cap = read_cap.map(|cap| cap.saturating_mul(2));
        }
        // Rows actually classified across every read window; the last window
        // reads the whole source when the cap was never met.
        let row_count = processed;
        decoder_omissions.warn();
        // One summary names every cause that actually dropped rows, so a
        // partial skip is reported too instead of only a total failure.
        let skipped = skips.total() + decoder_omissions.total();
        if skipped > 0 {
            let mut causes = Vec::new();
            if skips.total() > 0 {
                causes.push(skips.describe(max_duration, audio_column));
            }
            if let Some(diagnostic) = decoder_omissions.diagnostic() {
                causes.push(diagnostic);
            }
            let causes = causes.join("; ");
            if normalized.is_empty() {
                return Err(DatasetError::Validation(format!(
                    "ASR dataset produced no conversations; skipped {skipped} of {row_count} audio rows from column {audio_column:?}: {causes}"
                )));
            }
            tracing::warn!(
                skipped,
                loaded = normalized.len(),
                causes = %causes,
                "ASR skipped audio rows"
            );
        } else if normalized.is_empty() {
            return Err(DatasetError::Validation(format!(
                "ASR dataset produced no conversations; {}",
                skips.describe(max_duration, audio_column)
            )));
        }
        Ok(normalized)
    }

    fn preferred_sampling_strategy(&self) -> &str {
        "sequential"
    }
}

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::asr::BuiltinAsrDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "HfAsrDatasetLoader",
        },
        id: "hf_asr",
        registration_order: 5,
        register: |registry| registry.register_declared(
            "hf_asr",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(HfAsrDatasetLoader::default()),
                ::std::sync::Arc::new(HfAsrComposer),
            )
        ),
    }
);

/// One row whose clip is already in memory and whose duration was probed in
/// phase 1, waiting for the CPU-bound normalize-and-frame step.
struct ReadyClip {
    row: RawRow,
    raw: Bytes,
    duration: Option<f64>,
}

/// Why phase 1 dropped a row, or why it failed the whole load.
///
/// The skip causes carry their detail instead of a counter so the fold can
/// record the first detail in row order, exactly as the serial loop did.
enum Phase1Skip {
    /// The row has no `audio_column` member at all.
    MissingColumn,
    /// The audio value carries no usable `bytes`/`src`/`path`/string reference.
    Unreferenceable,
    /// The reference is present but its embedded payload could not be decoded.
    InvalidReference(String),
    /// A remote audio body could not be downloaded.
    FetchFailed(String),
    /// A path-backed clip's duration probe failed, so the row was skipped
    /// without ever being read.
    UnreadableDuration,
    /// The probed duration exceeded the configured cap.
    OverMaxDuration,
    /// A path-backed clip's full read failed after its probe admitted it.
    ReadFailed,
    /// The duration probe could not run at all (a missing ffprobe), or a
    /// cache-only load met a remote clip it must not fetch: fatal for the
    /// whole load, and the first such row in row order is reported.
    Fatal(DatasetError),
}

/// Phase 1's per-row result: the prepared clip, or why the row was dropped.
///
/// A `Result` keeps the large [`ReadyClip`] out of the skip variants without
/// paying a box allocation for every prepared row.
type Phase1Row = std::result::Result<ReadyClip, Phase1Skip>;

/// The result of normalizing one [`ReadyClip`].
enum ClipOutcome {
    /// The clip was normalized and the row now carries its framed payload.
    Normalized(RawRow),
    /// The decoder dependency was missing, unloadable, or incompatible.
    Dependency {
        class: audio::DependencyClass,
        detail: String,
    },
    /// The clip was corrupt or unsupported.
    InvalidAudio { detail: String },
    /// An in-memory clip whose probe failed still enforced the duration cap.
    OverMaxDuration,
    /// The row's value was not a JSON object.
    NotObject { origin: String },
}

/// Normalize and frame one clip, the CPU-bound half of the loader's row loop.
///
/// The exported duration is the probe's, not a post-decode measurement: the
/// oracle reports `sf.info`'s duration and keeps a decodable row whose probe
/// failed with `audio_duration_seconds=None`. The transcode's own duration is
/// therefore not exported — but it still enforces the cap for an in-memory clip
/// whose probe failed: the oracle's seekable `BytesIO` probe measures e.g.
/// Ogg/Opus where the pipe-fed ffprobe probe cannot, so without this gate an
/// over-limit clip would survive with an absent duration.
fn process_clip(
    loader: &HfAsrDatasetLoader,
    max_duration: f64,
    mut clip: ReadyClip,
) -> ClipOutcome {
    let (wav, decoded_duration) = match loader.normalize_audio(&clip.raw) {
        Ok(value) => value,
        Err(audio::NormalizationError::Dependency { class, detail }) => {
            return ClipOutcome::Dependency { class, detail };
        }
        // Corrupt or unsupported audio skips the row; unlike a dependency
        // failure it is not reported as a decoder omission.
        Err(audio::NormalizationError::Audio(error)) => {
            return ClipOutcome::InvalidAudio {
                detail: error.to_string(),
            };
        }
    };
    if clip.duration.is_none() && decoded_duration > max_duration {
        return ClipOutcome::OverMaxDuration;
    }
    let Some(object) = clip.row.value.as_object_mut() else {
        return ClipOutcome::NotObject {
            origin: clip.row.origin.to_string(),
        };
    };
    // Frame the normalized clip once, here: `wav,` followed by the canonical
    // standard base64 of the WAV bytes. The composer interns this text as-is, so
    // building the framed payload at the writer (in one exactly-sized
    // allocation) removes the composer's copy of the clip and its decode of a
    // value nothing read.
    let encoded_len = wav.len().div_ceil(3) * 4;
    let mut framed = String::with_capacity(4 + encoded_len);
    framed.push_str("wav,");
    STANDARD.encode_string(&wav, &mut framed);
    object.insert(NORMALIZED_AUDIO_FIELD.into(), Value::String(framed));
    object.insert(
        DURATION_FIELD.into(),
        clip.duration.map_or(Value::Null, Value::from),
    );
    ClipOutcome::Normalized(clip.row)
}

/// How many clips are prepared (phase 1) or normalized (phase 2) concurrently.
///
/// Both phases do independent per-clip work, so a bounded window turns a serial
/// per-clip cost into a small multiple of the slowest clip. Phase 1's work is
/// I/O (a remote fetch, a header probe, or an ffprobe subprocess) and phase 2's
/// is CPU-bound on the blocking pool; the window is deliberately modest because
/// each in-flight clip holds its own decoded and framed buffers, so an unbounded
/// fan-out would trade wall time for peak memory (and, in phase 1, for a
/// subprocess storm).
const CLIP_CONCURRENCY: usize = 32;

/// How many clips phase 1 collects before they are handed to phase 2.
///
/// Phase 1 holds each clip's decoded bytes until the batch is flushed, so this
/// is the bound on that retention: without it the decoded corpus is resident
/// for the whole of phase 1, which on a 13,100-clip LibriSpeech corpus is
/// ~1.8 GB above the single-clip cost. A batch is several times
/// `CLIP_CONCURRENCY` so the blocking-pool window stays saturated.
const ASR_BATCH_ROWS: usize = 256;

/// Yield bounded chunks from an owning row iterator.
///
/// The chunker must consume its source once. Draining a `Vec`'s front instead
/// re-moves every remaining row on each chunk — roughly `N²/(2·size)` row moves
/// — which is quadratic in the corpus and invisible at the 256-row batch size
/// the calibration benches use. An owning iterator advances each row exactly
/// once, so the traversal stays linear in the row count.
fn row_chunks<T>(mut rows: impl Iterator<Item = T>, size: usize) -> impl Iterator<Item = Vec<T>> {
    std::iter::from_fn(move || {
        let chunk: Vec<T> = rows.by_ref().take(size).collect();
        (!chunk.is_empty()).then_some(chunk)
    })
}

/// Normalize every ready clip concurrently, returning the outcomes in the order
/// the clips were collected.
async fn normalize_clips(
    loader: &HfAsrDatasetLoader,
    max_duration: f64,
    ready: Vec<ReadyClip>,
) -> Result<Vec<ClipOutcome>> {
    let total = ready.len();
    let mut outcomes: Vec<Option<ClipOutcome>> = (0..total).map(|_| None).collect();
    let mut queue: std::collections::VecDeque<ReadyClip> = ready.into();
    let mut tasks = tokio::task::JoinSet::new();
    let mut next_index = 0usize;
    let mut in_flight = 0usize;
    while !queue.is_empty() || in_flight > 0 {
        while in_flight < CLIP_CONCURRENCY {
            let Some(clip) = queue.pop_front() else {
                break;
            };
            let loader = loader.clone();
            let index = next_index;
            next_index += 1;
            tasks.spawn_blocking(move || (index, process_clip(&loader, max_duration, clip)));
            in_flight += 1;
        }
        let Some(joined) = tasks.join_next().await else {
            break;
        };
        let (index, outcome) = joined.map_err(|error| {
            DatasetError::Validation(format!("ASR clip normalization task failed: {error}"))
        })?;
        outcomes[index] = Some(outcome);
        in_flight -= 1;
    }
    outcomes
        .into_iter()
        .map(|outcome| {
            outcome.ok_or_else(|| {
                DatasetError::Validation(
                    "ASR clip normalization finished without an outcome for every clip".to_string(),
                )
            })
        })
        .collect()
}

/// Prepare every row of one read window concurrently, returning one outcome per
/// row in row order.
///
/// Each row's work is independent I/O — a remote fetch, a header probe, or an
/// ffprobe subprocess — so a bounded window of [`CLIP_CONCURRENCY`] rows keeps
/// the executor busy without spawning an unbounded number of subprocesses.
/// Outcomes are written to their row's slot as they complete, so the caller
/// folds them in row order rather than completion order.
async fn prepare_clips(
    loader: &HfAsrDatasetLoader,
    fetcher: &Arc<dyn DatasetFetcher>,
    cache_only: bool,
    bearer_token: Option<Arc<str>>,
    max_duration: f64,
    audio_column: &Arc<str>,
    rows: Vec<RawRow>,
) -> Result<Vec<Phase1Row>> {
    let total = rows.len();
    let mut outcomes: Vec<Option<Phase1Row>> = (0..total).map(|_| None).collect();
    let mut queue: std::collections::VecDeque<(usize, RawRow)> =
        rows.into_iter().enumerate().collect();
    let mut tasks = tokio::task::JoinSet::new();
    let mut in_flight = 0usize;
    while !queue.is_empty() || in_flight > 0 {
        while in_flight < CLIP_CONCURRENCY {
            let Some((index, row)) = queue.pop_front() else {
                break;
            };
            let loader = loader.clone();
            let fetcher = Arc::clone(fetcher);
            let bearer_token = bearer_token.clone();
            let audio_column = Arc::clone(audio_column);
            tasks.spawn(async move {
                let outcome = prepare_clip(
                    &loader,
                    &fetcher,
                    cache_only,
                    bearer_token.as_deref(),
                    max_duration,
                    &audio_column,
                    row,
                )
                .await;
                (index, outcome)
            });
            in_flight += 1;
        }
        let Some(joined) = tasks.join_next().await else {
            break;
        };
        let (index, outcome) = joined.map_err(|error| {
            DatasetError::Validation(format!("ASR clip preparation task failed: {error}"))
        })?;
        outcomes[index] = Some(outcome);
        in_flight -= 1;
    }
    outcomes
        .into_iter()
        .map(|outcome| {
            outcome.ok_or_else(|| {
                DatasetError::Validation(
                    "ASR clip preparation finished without an outcome for every row".to_string(),
                )
            })
        })
        .collect()
}

/// Classify one row, fetch its remote clip, and probe its duration: phase 1 for
/// a single row, with the per-row logic of the serial loop it replaces.
///
/// Under a cache-only acquisition policy (`cache_only`) a remote clip has no
/// verified cache identity, so it is refused before the fetcher is touched —
/// neither its response cache nor the network is consulted. The refusal is
/// fatal for the whole load rather than a skipped row: silently dropping the
/// remote rows would benchmark a different corpus than the one authored.
async fn prepare_clip(
    loader: &HfAsrDatasetLoader,
    fetcher: &Arc<dyn DatasetFetcher>,
    cache_only: bool,
    bearer_token: Option<&str>,
    max_duration: f64,
    audio_column: &str,
    row: RawRow,
) -> Phase1Row {
    let Some(audio) = row.value.get(audio_column) else {
        return Err(Phase1Skip::MissingColumn);
    };
    let Some(source) = (match classify_audio_source(audio) {
        Ok(source) => source,
        Err(error) => return Err(Phase1Skip::InvalidReference(error.to_string())),
    }) else {
        return Err(Phase1Skip::Unreferenceable);
    };
    // A remote body is fetched whole through the injected fetcher, then probed
    // in memory like embedded bytes.
    let (embedded, path): (Option<Bytes>, Option<PathBuf>) = match source {
        AudioSource::InMemory(raw) => (Some(raw), None),
        AudioSource::PathBacked(path) => (None, Some(path)),
        AudioSource::Remote(url) if cache_only => {
            return Err(Phase1Skip::Fatal(DatasetError::Validation(format!(
                "offline mode: {}: remote audio {:?} cannot be acquired under the cache-only \
                 acquisition policy; embed the audio or reference a local file instead",
                row.origin,
                aiperf_core::model::exchange::redact::redact_url(&url)
            ))));
        }
        AudioSource::Remote(url) => {
            let cache_key = format!("hf-audio:{}", blake3::hash(url.as_bytes()).to_hex());
            match fetcher.fetch(&url, &cache_key, bearer_token).await {
                Ok(bytes) => (Some(bytes), None),
                Err(error) => return Err(Phase1Skip::FetchFailed(error.to_string())),
            }
        }
    };
    // The oracle probes the duration before any full read of a path-backed file
    // (`sf.info` under `asyncio.to_thread`) and applies both skip gates ahead of
    // the read: a path-backed row whose duration is unreadable is
    // skipped without being opened for content, as is any row whose probed
    // duration exceeds the cap.
    let (duration, path_probe): (Option<f64>, Option<PathProbe>) = match (&embedded, &path) {
        (Some(raw), _) => match loader.probe_in_memory(raw).await {
            Ok(duration) => (duration, None),
            Err(error) => {
                return Err(Phase1Skip::Fatal(probe_dependency_error(
                    "an in-memory",
                    error,
                )));
            }
        },
        (None, Some(path)) => match probe_path_duration(path, &loader.path_io).await {
            Ok(probe) => (probe.as_ref().and_then(|probe| probe.duration), probe),
            Err(error) => {
                return Err(Phase1Skip::Fatal(probe_dependency_error(
                    "a path-backed",
                    error,
                )));
            }
        },
        // Classification always yields bytes or a path.
        (None, None) => (None, None),
    };
    if duration.is_none() && path.is_some() {
        return Err(Phase1Skip::UnreadableDuration);
    }
    if duration.is_some_and(|duration| duration > max_duration) {
        return Err(Phase1Skip::OverMaxDuration);
    }
    let raw = match (embedded, path) {
        (Some(raw), _) => raw,
        (None, Some(path)) => match loader.read_path_bytes(&path, path_probe).await {
            Ok(raw) => raw,
            // The oracle's `aiofiles` read failure (OSError/ValueError) skips
            // the row and continues.
            Err(_) => return Err(Phase1Skip::ReadFailed),
        },
        // Classification always yields bytes or a path.
        (None, None) => return Err(Phase1Skip::Unreferenceable),
    };
    Ok(ReadyClip { row, raw, duration })
}

/// Fold one chunk's phase-1 outcomes back in row order.
///
/// The only state carried between iterations is the skip counters, so folding
/// after the fan-out is equivalent to folding during it; the first fatal probe
/// error in row order is the one reported, exactly as the serial loop would
/// report it. A full normalize batch is flushed as soon as it fills, so the
/// decoded clips retained here stay bounded by [`ASR_BATCH_ROWS`].
async fn fold_phase1_outcomes(
    loader: &HfAsrDatasetLoader,
    max_duration: f64,
    phase1: Vec<Phase1Row>,
    ready: &mut Vec<ReadyClip>,
    outcomes: &mut Vec<ClipOutcome>,
    skips: &mut SkipReasons,
) -> Result<()> {
    for outcome in phase1 {
        match outcome {
            Ok(clip) => {
                ready.push(clip);
                if ready.len() >= ASR_BATCH_ROWS {
                    outcomes.extend(
                        normalize_clips(loader, max_duration, std::mem::take(ready)).await?,
                    );
                }
            }
            Err(Phase1Skip::MissingColumn) => skips.missing_column += 1,
            Err(Phase1Skip::Unreferenceable) => skips.unreferenceable += 1,
            Err(Phase1Skip::InvalidReference(detail)) => {
                skips.invalid_reference += 1;
                SkipReasons::record_detail(&mut skips.decode_error, detail);
            }
            Err(Phase1Skip::FetchFailed(detail)) => {
                skips.fetch_failed += 1;
                SkipReasons::record_detail(&mut skips.fetch_error, detail);
            }
            Err(Phase1Skip::UnreadableDuration) => skips.unreadable_duration += 1,
            Err(Phase1Skip::OverMaxDuration) => skips.over_max_duration += 1,
            Err(Phase1Skip::ReadFailed) => skips.read_failed += 1,
            Err(Phase1Skip::Fatal(error)) => return Err(error),
        }
    }
    Ok(())
}

impl Composer for HfAsrComposer {
    fn compose(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        _programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
    ) -> Result<Vec<Conversation>> {
        let prompt_tokens = tokenizer.encode(ASR_PROMPT)?;
        let mut finalizer = config.finalizer()?;
        let mut conversations = Vec::with_capacity(rows.len());
        for row in rows {
            let mut object = match row.value {
                Value::Object(object) => object,
                _ => {
                    return Err(DatasetError::Validation(format!(
                        "{}: ASR row must be an object",
                        row.origin
                    )));
                }
            };
            let framed = match object.remove(NORMALIZED_AUDIO_FIELD) {
                Some(Value::String(framed)) => framed,
                _ => {
                    return Err(DatasetError::Validation(format!(
                        "{}: ASR loader did not normalize audio",
                        row.origin
                    )));
                }
            };
            // The loader frames `wav,` plus the canonical base64 of the
            // normalized clip, and it is the only writer of
            // `NORMALIZED_AUDIO_FIELD`: the payload is canonical by
            // construction, so the composer interns it as-is. `Bytes::from`
            // moves the exactly-sized string without copying, and
            // `normalized_audio_is_canonical_base64` pins the write-side
            // invariant instead of re-scanning every clip here.
            // The probed duration is metadata, not a decode prerequisite:
            // the oracle keeps a decodable row whose duration probe failed
            // and exports `audio_duration_seconds=None`.
            let duration = object.get(DURATION_FIELD).and_then(Value::as_f64);
            // `ASR_PROMPT` is a `&'static str` and therefore already valid
            // UTF-8; the byte-taking entry point would re-validate the same
            // constant on every row.
            let prompt = segments.intern_text_str(
                "user",
                ASR_PROMPT,
                u32::try_from(prompt_tokens.len())
                    .map_err(|_| DatasetError::Validation("text token count exceeds u32".into()))?,
            )?;
            let audio = segments.intern_media(MediaKind::Audio, Bytes::from(framed))?;
            let mut turn = Turn {
                role: Some("user".into()),
                input_tokens: Some(prompt_tokens.len() as u64),
                audio_duration_seconds: duration,
                content: smallvec![
                    ContentGroup {
                        kind: MediaKind::Text,
                        name: "text".into(),
                        handles: smallvec![prompt],
                        uuids: smallvec![],
                        intentional_empty: false,
                    },
                    ContentGroup {
                        kind: MediaKind::Audio,
                        name: "input_audio".into(),
                        handles: smallvec![audio],
                        uuids: smallvec![],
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

/// One ASR row's audio payload source after classification.
enum AudioSource {
    /// Raw audio bytes already in memory: the row's `bytes` member or an
    /// inline data/base64 string (and, after the fetch step, a remote body).
    InMemory(Bytes),
    /// A remote URL, fetched whole through the injected fetcher and then
    /// probed in memory.
    Remote(String),
    /// A local file path, probed before any full read (the oracle's
    /// `sf.info`-first order).
    PathBacked(PathBuf),
}

/// Classify one row's audio value into its payload source without touching
/// the filesystem or the network.
fn classify_audio_source(value: &Value) -> Result<Option<AudioSource>> {
    // The HuggingFace datasets-server serves an Audio column as a single-element
    // array (`[{"src": <signed url>}]`); unwrap it to the inner audio object.
    let value = match value {
        Value::Array(items) => match items.first() {
            Some(item) => item,
            None => return Ok(None),
        },
        other => other,
    };
    let reference = match value {
        // A plain string audio value (URL, data URI, or path) is a native
        // leniency for JSONL-authored rows: the oracle skips non-dict rows
        // because HF `datasets` never produces them.
        Value::String(value) => Some(value.as_str()),
        Value::Object(object) => {
            // The oracle's `if not raw_bytes` truthiness: a null, empty, or
            // absent `bytes` falls through to the path. Treating a
            // non-string `bytes` as absent is a deliberate lenient
            // divergence — the oracle's `io.BytesIO(<non-bytes>)` raises an
            // uncaught TypeError that aborts the whole conversion.
            if let Some(bytes) = object.get("bytes").and_then(Value::as_str)
                && !bytes.is_empty()
            {
                return decode_embedded_audio(bytes).map(|raw| Some(AudioSource::InMemory(raw)));
            }
            // The first non-empty string of `src`/`path`, not the first
            // present key: a present-but-null `src` must not hide a usable
            // `path`, and the oracle's truthiness idiom treats an empty
            // string as absent.
            object
                .get("src")
                .and_then(Value::as_str)
                .filter(|src| !src.is_empty())
                .or_else(|| {
                    object
                        .get("path")
                        .and_then(Value::as_str)
                        .filter(|path| !path.is_empty())
                })
        }
        _ => None,
    };
    let Some(reference) = reference else {
        return Ok(None);
    };
    if reference.starts_with("data:") || looks_like_base64_audio(reference) {
        return decode_embedded_audio(reference).map(|raw| Some(AudioSource::InMemory(raw)));
    }
    if reference.contains("://") {
        return Ok(Some(AudioSource::Remote(reference.to_owned())));
    }
    Ok(Some(AudioSource::PathBacked(PathBuf::from(reference))))
}

impl HfAsrDatasetLoader {
    fn normalize_audio(
        &self,
        raw: &[u8],
    ) -> std::result::Result<(Bytes, f64), audio::NormalizationError> {
        #[cfg(test)]
        if let Some(path) = &self.decoder_library {
            return audio::normalize_with_library(raw, Some(path));
        }
        audio::normalize(raw)
    }

    /// Probe in-memory audio bytes (embedded or fetched) for its duration,
    /// mirroring the oracle's `asyncio.to_thread` wrap of its duration probe.
    /// The probe is informational for in-memory rows: `None` keeps
    /// the row and exports an absent duration when the payload still decodes.
    ///
    /// The oracle hands the whole probe to a worker thread because its
    /// `sf.info` path can block; here only the ffprobe fallback can. A WAV
    /// clip's duration is an O(1) header walk over bytes already in memory, and
    /// so is a native FLAC stream's, so both run on the calling worker: the
    /// per-row task hop is a cross-thread round trip that buys no concurrency
    /// for the walk itself and dominates it. Phase 1 already runs rows
    /// concurrently, so the walk's own concurrency comes from that window. The
    /// ffprobe fallback below is a subprocess with a stdin writer thread, so it
    /// stays on the blocking pool.
    ///
    /// `Ok(None)` is a clip whose duration ffprobe could not read; `Err` is
    /// reserved for a probe that could not run at all, because a missing
    /// ffprobe must not be exported as a corpus that has no durations.
    async fn probe_in_memory(&self, raw: &Bytes) -> Result<Option<f64>> {
        #[cfg(test)]
        if self.force_unknown_duration {
            return Ok(None);
        }
        match wav_duration(raw) {
            Ok(Some(duration)) => return Ok(Some(duration)),
            // A malformed WAV is an unreadable duration, exactly as
            // `audio_duration_seconds` reports it.
            Err(_) => return Ok(None),
            // Not WAV: a FLAC header or the subprocess probe below decides.
            Ok(None) => {}
        }
        // A native FLAC stream declares its sample count in STREAMINFO, so its
        // duration is an O(1) header read over bytes already in memory — the
        // same value the ffprobe subprocess reports, without the process, the
        // second full read of the clip into its stdin, and the blocking-pool
        // hop. Compressed ASR corpora are FLAC, so this is the common case.
        if let Some(duration) = flac_duration(raw) {
            return Ok(Some(duration));
        }
        let raw = raw.clone();
        match tokio::task::spawn_blocking(move || audio_duration_seconds(&raw)).await {
            Ok(Ok(duration)) => Ok(Some(duration)),
            // ffprobe ran and could not read this clip: an unreadable
            // duration, not a dependency failure.
            Ok(Err(DatasetError::Validation(_))) => Ok(None),
            // `run_filter` reports a spawn failure as `DatasetError::Io`.
            Ok(Err(error)) => Err(error),
            Err(join) => Err(DatasetError::Io(std::io::Error::other(format!(
                "ASR duration probe task failed: {join}"
            )))),
        }
    }

    /// Read a path-backed clip's body after the probe admitted it — the
    /// oracle's `aiofiles` read, which runs only after its `sf.info` probe
    /// succeeds. When the probe's bounded read already covered the
    /// whole clip, that buffer *is* the clip: returning it avoids re-opening
    /// the file and holding a second copy of the same bytes, and the
    /// probe-before-read order is unchanged.
    async fn read_path_bytes(
        &self,
        path: &Path,
        probe: Option<PathProbe>,
    ) -> std::io::Result<Bytes> {
        if let Some(PathProbe {
            file_len, prefix, ..
        }) = probe
        {
            if probe_covers_clip(file_len, prefix.len()) {
                return Ok(Bytes::from(prefix));
            }
            // Release the header prefix before the full read so the peak is
            // the clip body alone, not the body plus a 256 KiB copy of it.
            drop(prefix);
        }
        let bytes = tokio::fs::read(path).await?;
        self.path_io.full_read();
        Ok(Bytes::from(bytes))
    }
}

/// Whether the probe's bounded read already covered the whole clip, so its
/// prefix can be returned as the clip body.
///
/// A prefix shorter than the probe bound means the read hit end of file at
/// read time, which is sound regardless of the earlier metadata length. At the
/// bound the read cannot distinguish "exactly the bound" from "longer", so
/// reuse there needs the pre-open length to agree with the prefix.
///
/// The metadata length is sampled before the file is opened, so it is only an
/// upper bound on the read-time length while the file does not grow. A file
/// that grows between the stat and the read is caught unless it was exactly
/// [`PATH_HEADER_PROBE_BYTES`] when statted; that residual is accepted because
/// closing it would cost the exact-bound reuse, and it needs the file to be
/// precisely that size at stat time and to grow in the window before the read.
fn probe_covers_clip(file_len: u64, prefix_len: usize) -> bool {
    prefix_len < PATH_HEADER_PROBE_BYTES || file_len == prefix_len as u64
}

/// A path-backed clip's probe result: its duration and the header prefix the
/// probe read on the way there.
struct PathProbe {
    duration: Option<f64>,
    /// The file's length when it was statted, before the probe opened it.
    /// Together with `prefix.len()` it decides whether the bounded read
    /// covered the whole clip; see [`probe_covers_clip`].
    file_len: u64,
    prefix: Vec<u8>,
}

/// Probe a path-backed clip's duration without reading its body: a bounded
/// header prefix plus the file's metadata length decide WAV files (the
/// declared `data` length clamped to what the file holds, the oracle's
/// `sf.info` behavior), a native FLAC stream's STREAMINFO block decides FLAC,
/// and anything else goes to ffprobe on the path.
///
/// `Ok(None)` means the file could not be probed at all — its metadata, open,
/// or WAV header failed — and the caller skips the row without ever reading it;
/// a probe that succeeds with an unreadable duration returns a
/// `PathProbe` whose `duration` is `None`. `Err` is reserved for a probe that
/// could not run at all (ffprobe missing or unlaunchable): a host without the
/// tool must not silently load a subset of the corpus. The prefix comes back
/// with the duration so the caller can reuse it as the clip body when the
/// bounded read already covered the file.
async fn probe_path_duration(path: &Path, io: &PathIo) -> Result<Option<PathProbe>> {
    // Stat before opening: a FIFO/socket/device is not a clip, and opening a
    // FIFO for read would block a blocking-pool thread waiting for a writer.
    // `metadata` follows symlinks, which the HF cache's
    // snapshot→blob links require.
    let Ok(metadata) = tokio::fs::metadata(path).await else {
        return Ok(None);
    };
    if !metadata.is_file() {
        return Ok(None);
    }
    let file_len = metadata.len();
    let mut prefix = Vec::new();
    {
        let Ok(file) = tokio::fs::File::open(path).await else {
            return Ok(None);
        };
        io.probe_opened();
        use tokio::io::AsyncReadExt;
        if file
            .take(PATH_HEADER_PROBE_BYTES as u64)
            .read_to_end(&mut prefix)
            .await
            .is_err()
        {
            return Ok(None);
        }
    }
    let duration = match wav_prefix_duration(&prefix, file_len) {
        Ok(Some(duration)) => Some(duration),
        // A native FLAC stream's STREAMINFO sits in the same prefix the WAV
        // walk just declined, so its duration is an O(1) header read over
        // bytes already in hand — the value `ffprobe_path_duration` reports,
        // without a per-clip process. Whatever the header cannot answer
        // (Ogg-FLAC, a non-STREAMINFO first block, an unknown sample count, a
        // zero rate) still takes the subprocess probe.
        Ok(None) => match flac_duration(&prefix) {
            Some(duration) => Some(duration),
            None => {
                let path = path.to_path_buf();
                match tokio::task::spawn_blocking(move || ffprobe_path_duration(&path)).await {
                    Ok(Ok(duration)) => Some(duration),
                    // ffprobe ran and could not read this file: an unreadable
                    // duration, not a dependency failure.
                    Ok(Err(DatasetError::Validation(_))) => None,
                    // `ffprobe_path_duration` reports a spawn failure as
                    // `DatasetError::Io`.
                    Ok(Err(error)) => return Err(error),
                    Err(join) => {
                        return Err(DatasetError::Io(std::io::Error::other(format!(
                            "ASR duration probe task failed: {join}"
                        ))));
                    }
                }
            }
        },
        Err(_) => return Ok(None),
    };
    Ok(Some(PathProbe {
        duration,
        file_len,
        prefix,
    }))
}

/// Make a probe dependency failure actionable at the load boundary.
///
/// A probe that cannot run is not a property of the clip: without ffprobe the
/// loader would otherwise drop every non-WAV/non-FLAC path-backed row (or
/// export absent durations for in-memory clips) and benchmark a subset of the
/// corpus while reporting nothing. WAV and native FLAC durations never reach
/// the subprocess, so failing closed here costs only genuinely exotic audio.
fn probe_dependency_error(route: &str, error: DatasetError) -> DatasetError {
    DatasetError::Io(std::io::Error::other(format!(
        "ASR cannot probe {route} clip's duration: {error}. \
         Install ffprobe, or use WAV/FLAC audio whose duration is read natively"
    )))
}

fn looks_like_base64_audio(value: &str) -> bool {
    value.starts_with("wav,") || value.starts_with("mp3,")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::fetch::FetchOutcome;
    use crate::dataset::loader::DatasetSource;
    use aiperf_core::segment_store::SegmentStore;
    use std::sync::Arc;

    /// A fetcher that refuses every download with one fixed diagnostic, so the
    /// skip summary's download-failure cause can be pinned without a network.
    struct FailingFetcher(&'static str);

    #[async_trait]
    impl crate::dataset::fetch::DatasetFetcher for FailingFetcher {
        async fn fetch(
            &self,
            _url: &str,
            _cache_key: &str,
            _bearer_token: Option<&str>,
        ) -> Result<Bytes> {
            Err(DatasetError::Validation(self.0.to_owned()))
        }

        async fn fetch_uncached(
            &self,
            _url: &str,
            _bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> Result<Bytes> {
            Err(DatasetError::Validation(self.0.to_owned()))
        }

        async fn fetch_conditional(
            &self,
            _url: &str,
            _bearer_token: Option<&str>,
            _validator: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> Result<FetchOutcome> {
            Err(DatasetError::Validation(self.0.to_owned()))
        }
    }

    /// Load one JSONL dataset of `rows` with `fetcher`, returning the loader
    /// result so a refusal can be inspected.
    fn load_rows(
        loader: &HfAsrDatasetLoader,
        dataset_dir: &Path,
        rows: &[Value],
        fetcher: Arc<dyn crate::dataset::fetch::DatasetFetcher>,
    ) -> Result<Vec<RawRow>> {
        let mut jsonl = String::new();
        for row in rows {
            jsonl.push_str(&row.to_string());
            jsonl.push('\n');
        }
        let dataset = dataset_dir.join("hf_asr.jsonl");
        std::fs::write(&dataset, jsonl).expect("write the dataset");
        let mut config = LoadConfig::new(DatasetSource::Path(dataset));
        config.fetcher = fetcher;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("build the loader runtime");
        runtime.block_on(loader.load(&config))
    }

    /// The default in-process fetcher for a test that must not touch the
    /// network: every download is refused.
    fn offline_fetcher() -> Arc<dyn crate::dataset::fetch::DatasetFetcher> {
        Arc::new(FailingFetcher("offline test fetcher"))
    }

    /// The row index a test URL names, e.g. `.../clip-3.wav` -> `3`.
    fn row_index(url: &str) -> u32 {
        url.rsplit('/')
            .next()
            .and_then(|name| name.strip_suffix(".wav"))
            .and_then(|name| name.strip_prefix("clip-"))
            .and_then(|digits| digits.parse().ok())
            .expect("the test URL names its row index")
    }

    /// A fetcher whose row 0 waits until every other row has been fetched, so
    /// the phase-1 fan-out completes in the reverse of row order. Each row
    /// either gets a distinct WAV clip (sized by its index) or, with `fail`, a
    /// distinct download error.
    struct ReversingFetcher {
        rows: u32,
        done: Arc<tokio::sync::Semaphore>,
        fail: bool,
    }

    impl ReversingFetcher {
        fn new(rows: u32, fail: bool) -> Self {
            Self {
                rows,
                done: Arc::new(tokio::sync::Semaphore::new(0)),
                fail,
            }
        }

        /// Wait for the other rows to finish, so row 0 completes last.
        async fn hold_row_zero_until_the_rest(&self, index: u32) {
            if index == 0 {
                self.done
                    .acquire_many(self.rows - 1)
                    .await
                    .expect("the test semaphore is never closed")
                    .forget();
            } else {
                self.done.add_permits(1);
            }
        }
    }

    #[async_trait]
    impl crate::dataset::fetch::DatasetFetcher for ReversingFetcher {
        async fn fetch(
            &self,
            url: &str,
            _cache_key: &str,
            _bearer_token: Option<&str>,
        ) -> Result<Bytes> {
            let index = row_index(url);
            self.hold_row_zero_until_the_rest(index).await;
            if self.fail {
                return Err(DatasetError::Validation(format!(
                    "row {index} download failed"
                )));
            }
            // Distinct lengths, so a reordered row is visible in its duration.
            Ok(Bytes::from(pcm16_wav(44 + (index as usize + 1) * 3200)))
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            _bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> Result<Bytes> {
            self.fetch(url, "", None).await
        }
    }

    #[test]
    fn concurrent_phase_one_preserves_row_order() {
        let dir = aiperf_test_support::scratch::tempdir();
        let rows: Vec<Value> = (0..8)
            .map(|index| {
                serde_json::json!({
                    "__aiperf_hf_asr": true,
                    "audio": [{"src": format!("https://example.invalid/clip-{index}.wav")}],
                })
            })
            .collect();
        let loaded = load_rows(
            &HfAsrDatasetLoader::default(),
            dir.path(),
            &rows,
            Arc::new(ReversingFetcher::new(8, false)),
        )
        .expect("every row fetches");
        assert_eq!(loaded.len(), 8, "every row is retained");
        for (index, row) in loaded.iter().enumerate() {
            // pcm16_wav(44 + (i + 1) * 3200) is (i + 1) * 1600 mono PCM16
            // frames at 16 kHz; mirror the loader's own division so the
            // comparison is exact rather than a re-derived decimal.
            let expected = ((index + 1) * 1600) as f64 / 16_000.0;
            assert_eq!(
                row.value.get(DURATION_FIELD).and_then(Value::as_f64),
                Some(expected),
                "row {index} kept its own clip although the fan-out completed in reverse"
            );
        }
    }

    /// A fetcher that serves a synthetic Dataset Viewer `/rows` page and the
    /// asset URLs it hands out, recording the furthest row any page asked for.
    ///
    /// The page reports a `num_rows_total` and serves a short page at the end
    /// of the split, so a read is bounded by the loader's own conversation cap
    /// or by the split's end — never by the fetcher.
    struct RowsPageFetcher {
        total: usize,
        /// When set, a row whose index is `n - 1` modulo `n` is served a clip
        /// over the test's duration cap, so the loader's read window has to
        /// grow to reach the conversation cap. Unset serves every row a clip
        /// whose duration is `(index + 1) * 0.1 s`.
        over_long_every: Option<usize>,
        /// Highest `offset + length` any `/rows` request asked for.
        furthest_row: AtomicUsize,
        /// Rows actually served across every page.
        served_rows: AtomicUsize,
    }

    impl RowsPageFetcher {
        fn new(total: usize) -> Self {
            Self {
                total,
                over_long_every: None,
                furthest_row: AtomicUsize::new(0),
                served_rows: AtomicUsize::new(0),
            }
        }

        /// Serve an over-cap clip for every `n`th row, so the loader cannot
        /// meet a conversation cap from its first read window.
        fn with_over_long_every(mut self, n: usize) -> Self {
            self.over_long_every = Some(n);
            self
        }

        fn serve(&self, url: &str) -> Result<Bytes> {
            if url.starts_with("https://datasets-server.huggingface.co/rows") {
                let mut offset = 0_usize;
                let mut length = 100_usize;
                let query = url.split_once('?').map_or("", |(_, query)| query);
                for pair in query.split('&') {
                    let Some((key, value)) = pair.split_once('=') else {
                        continue;
                    };
                    match key {
                        "offset" => offset = value.parse().expect("numeric offset"),
                        "length" => length = value.parse().expect("numeric length"),
                        _ => {}
                    }
                }
                self.furthest_row
                    .fetch_max(offset + length, Ordering::Relaxed);
                // A real Viewer serves a short page at the end of the split
                // rather than the requested length, which is what makes the
                // loader see the source as exhausted.
                let end = (offset + length).min(self.total);
                self.served_rows.fetch_add(end - offset, Ordering::Relaxed);
                let rows: Vec<Value> = (offset..end)
                    .map(|index| {
                        serde_json::json!({
                            "row": {
                                "audio": [{
                                    "src": format!("https://example.invalid/clip-{index}.wav")
                                }],
                                "text": format!("row {index}"),
                            }
                        })
                    })
                    .collect();
                return Ok(Bytes::from(
                    serde_json::json!({
                        "num_rows_total": self.total,
                        "rows": rows,
                    })
                    .to_string(),
                ));
            }
            let index = row_index(url) as usize;
            let total_bytes = match self.over_long_every {
                // 0.1 s for a surviving row, 1.0 s for an over-cap row; the
                // tests that use this mode set a 0.5 s duration cap.
                Some(every) if index % every == every - 1 => 44 + 16_000 * 2,
                Some(_) => 44 + 1_600 * 2,
                None => 44 + (index + 1) * 3200,
            };
            Ok(Bytes::from(pcm16_wav(total_bytes)))
        }
    }

    #[async_trait]
    impl crate::dataset::fetch::DatasetFetcher for RowsPageFetcher {
        async fn fetch(
            &self,
            url: &str,
            _cache_key: &str,
            _bearer_token: Option<&str>,
        ) -> Result<Bytes> {
            self.serve(url)
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            _bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> Result<Bytes> {
            self.serve(url)
        }
    }

    /// A Hugging Face `/rows` config whose source cap is cleared exactly as the
    /// registry clears it for a filtering loader, so the loader must restore it
    /// from `max_conversations`.
    fn hf_rows_config(fetcher: Arc<RowsPageFetcher>, max_conversations: u64) -> LoadConfig {
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/asr".into(),
            config: "clean".into(),
            split: "test".into(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = fetcher;
        config
            .options
            .insert("max_conversations".into(), Value::from(max_conversations));
        config
    }

    /// Run the loader on `config` on a current-thread runtime.
    fn load_hf(config: LoadConfig) -> Result<Vec<RawRow>> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("build the loader runtime");
        runtime.block_on(HfAsrDatasetLoader::default().load(&config))
    }

    /// A Hugging Face source is read only as far as the conversation cap needs.
    ///
    /// The registry clears a filtering loader's source cap, so the loader must
    /// re-establish it; without that the whole reported split is fetched,
    /// probed, and normalized before the fold applies the cap. The page here
    /// claims 1,000 rows, so a bounded read is visible as a small
    /// `furthest_row` rather than as a truncated output.
    #[test]
    fn hugging_face_source_read_is_bounded_by_the_conversation_cap() {
        let fetcher = Arc::new(RowsPageFetcher::new(1_000));
        let loaded =
            load_hf(hf_rows_config(fetcher.clone(), 10)).expect("the synthetic split loads");
        assert_eq!(loaded.len(), 10, "the cap bounds the retained rows");
        assert_eq!(
            fetcher.furthest_row.load(Ordering::Relaxed),
            10,
            "the source read stops at the cap instead of reading the whole split"
        );
        assert_eq!(
            fetcher.served_rows.load(Ordering::Relaxed),
            10,
            "no page beyond the cap is fetched"
        );
    }

    /// A read window that cannot meet the cap from its first page grows until
    /// it does.
    ///
    /// Every third row is over the duration cap, so the first 10-row window
    /// retains only 7 and the loader must double to 20. Without the growth the
    /// load would return 7 rows; with it the cap is met from the second window.
    #[test]
    fn the_read_window_grows_until_the_conversation_cap_is_met() {
        let fetcher = Arc::new(RowsPageFetcher::new(1_000).with_over_long_every(3));
        let mut config = hf_rows_config(fetcher.clone(), 10);
        config
            .options
            .insert("max_audio_duration_seconds".into(), Value::from(0.5));
        let loaded = load_hf(config).expect("the synthetic split loads");
        assert_eq!(loaded.len(), 10, "the cap bounds the retained rows");
        assert_eq!(
            fetcher.furthest_row.load(Ordering::Relaxed),
            20,
            "the window doubled from 10 to 20 because the first window retained only 7"
        );
        assert_eq!(
            fetcher.served_rows.load(Ordering::Relaxed),
            30,
            "the 10-row window and the 20-row window are both read"
        );
    }

    /// A split shorter than the doubled window ends the read as exhausted
    /// instead of growing again.
    ///
    /// The split has 15 rows and every second one is over the duration cap, so
    /// the first 10-row window retains 5 and the loader doubles to 20. The
    /// Viewer serves the remaining 5 rows as a short page, which must be read
    /// as the split's end rather than as a full 20-row window.
    #[test]
    fn a_split_shorter_than_the_doubled_window_is_exhausted() {
        let fetcher = Arc::new(RowsPageFetcher::new(15).with_over_long_every(2));
        let mut config = hf_rows_config(fetcher.clone(), 10);
        config
            .options
            .insert("max_audio_duration_seconds".into(), Value::from(0.5));
        let loaded = load_hf(config).expect("the synthetic split loads");
        assert_eq!(loaded.len(), 8, "only the under-cap rows survive");
        assert_eq!(
            fetcher.furthest_row.load(Ordering::Relaxed),
            20,
            "the window doubled once and stopped at the split's end"
        );
        assert_eq!(
            fetcher.served_rows.load(Ordering::Relaxed),
            25,
            "10 rows from the first window and 15 from the second"
        );
    }

    /// A zero conversation cap is rejected by the option the author set, not by
    /// the Hugging Face `max_rows` the loader copies it into.
    #[test]
    fn zero_max_conversations_is_rejected_by_its_own_name() {
        let fetcher = Arc::new(RowsPageFetcher::new(1_000));
        let error = load_hf(hf_rows_config(fetcher, 0)).expect_err("a zero cap is rejected");
        let message = error.to_string();
        assert!(
            message.contains("max_conversations must be positive"),
            "the configured option must be named: {message}"
        );
        assert!(
            !message.contains("max_rows"),
            "the copied source cap must not be blamed: {message}"
        );
    }

    #[test]
    fn the_first_fetch_failure_in_row_order_is_reported() {
        let dir = aiperf_test_support::scratch::tempdir();
        let rows: Vec<Value> = (0..3)
            .map(|index| {
                serde_json::json!({
                    "__aiperf_hf_asr": true,
                    "audio": [{"src": format!("https://example.invalid/clip-{index}.wav")}],
                })
            })
            .collect();
        let error = load_rows(
            &HfAsrDatasetLoader::default(),
            dir.path(),
            &rows,
            Arc::new(ReversingFetcher::new(3, true)),
        )
        .expect_err("every download fails");
        let message = error.to_string();
        assert!(
            message.contains("3 whose remote audio download failed"),
            "every failure is counted: {message}"
        );
        assert!(
            message.contains("row 0 download failed"),
            "the first failure in row order is reported: {message}"
        );
        assert!(
            !message.contains("row 1 download failed")
                && !message.contains("row 2 download failed"),
            "a later row's failure must not replace the first: {message}"
        );
    }

    /// A fetcher that counts every download it is asked for and refuses it.
    struct CountingFetcher(AtomicUsize);

    #[async_trait]
    impl crate::dataset::fetch::DatasetFetcher for CountingFetcher {
        async fn fetch(
            &self,
            _url: &str,
            _cache_key: &str,
            _bearer_token: Option<&str>,
        ) -> Result<Bytes> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Err(DatasetError::Validation("counted fetch".into()))
        }

        async fn fetch_uncached(
            &self,
            _url: &str,
            _bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> Result<Bytes> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Err(DatasetError::Validation("counted fetch".into()))
        }
    }

    /// Under a cache-only policy every remote clip is refused before the
    /// fetcher is asked for anything, and the first remote row in row order is
    /// the one the fatal refusal names, however the concurrent fan-out lands.
    #[test]
    fn cache_only_refuses_the_first_remote_clip_in_row_order_without_fetching() {
        let dir = aiperf_test_support::scratch::tempdir();
        let rows: Vec<Value> = (0..4)
            .map(|index| {
                serde_json::json!({
                    "__aiperf_hf_asr": true,
                    "audio": [{"src": format!("https://example.invalid/clip-{index}.wav")}],
                })
            })
            .collect();
        let mut jsonl = String::new();
        for row in &rows {
            jsonl.push_str(&row.to_string());
            jsonl.push('\n');
        }
        let dataset = dir.path().join("hf_asr.jsonl");
        std::fs::write(&dataset, jsonl).expect("write the dataset");
        let fetcher = Arc::new(CountingFetcher(AtomicUsize::new(0)));
        let mut config = LoadConfig::new(DatasetSource::Path(dataset));
        config.fetcher = fetcher.clone();
        config.acquisition = crate::dataset::loader::AcquisitionPolicy::CacheOnly {
            hf_endpoint: crate::dataset::loader::hugging_face_endpoint(),
            hf_hub_cache: None,
            remote_cache_dir: None,
        };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("build the loader runtime");
        let error = runtime
            .block_on(HfAsrDatasetLoader::default().load(&config))
            .expect_err("a cache-only remote clip fails the load");
        assert!(matches!(error, DatasetError::Validation(_)), "{error:?}");
        let message = error.to_string();
        assert!(
            message.contains("cache-only acquisition policy") && message.contains("clip-0.wav"),
            "the first remote row in row order is named: {message}"
        );
        for later in ["clip-1.wav", "clip-2.wav", "clip-3.wav"] {
            assert!(
                !message.contains(later),
                "a later row must not replace the first: {message}"
            );
        }
        assert_eq!(
            fetcher.0.load(Ordering::SeqCst),
            0,
            "cache-only acquisition asked the fetcher for a remote clip"
        );
    }

    #[test]
    fn missing_audio_column_is_named_separately_from_duration() {
        let dir = aiperf_test_support::scratch::tempdir();
        let rows = vec![
            serde_json::json!({"__aiperf_hf_asr": true, "text": "a"}),
            serde_json::json!({"__aiperf_hf_asr": true, "text": "b"}),
        ];
        let error = load_rows(
            &HfAsrDatasetLoader::default(),
            dir.path(),
            &rows,
            offline_fetcher(),
        )
        .expect_err("no row carries audio");
        let message = error.to_string();
        assert!(
            message.contains("2 missing the \"audio\" column"),
            "the missing column must be named: {message}"
        );
        assert!(
            !message.contains("duration cap"),
            "a missing column must not be blamed on the duration cap: {message}"
        );
    }

    #[test]
    fn over_cap_clips_are_named_separately_from_absent_audio() {
        let dir = aiperf_test_support::scratch::tempdir();
        let clips = dir.path().join("wavs");
        std::fs::create_dir(&clips).expect("create the clip directory");
        // 16 kHz mono PCM16: 32_000 bytes per second, so 31 s is over the cap.
        let path = clips.join("long.wav");
        std::fs::write(&path, pcm16_wav(32_000 * 31)).expect("write the clip");
        let rows = vec![serde_json::json!({
            "__aiperf_hf_asr": true,
            "audio": {"path": path},
        })];
        let error = load_rows(
            &HfAsrDatasetLoader::default(),
            dir.path(),
            &rows,
            offline_fetcher(),
        )
        .expect_err("the only clip is over the cap");
        let message = error.to_string();
        assert!(
            message.contains("1 over the 30s duration cap"),
            "the duration cap must be named: {message}"
        );
        assert!(
            !message.contains("missing the \"audio\" column"),
            "an over-cap clip must not be reported as absent: {message}"
        );
    }

    #[test]
    fn failed_remote_downloads_are_named_with_the_first_error() {
        let dir = aiperf_test_support::scratch::tempdir();
        let rows = vec![serde_json::json!({
            "__aiperf_hf_asr": true,
            "audio": [{"src": "https://example.invalid/clip.flac", "type": "audio/flac"}],
        })];
        let error = load_rows(
            &HfAsrDatasetLoader::default(),
            dir.path(),
            &rows,
            Arc::new(FailingFetcher("HTTP 403 from the asset host")),
        )
        .expect_err("the only row's download fails");
        let message = error.to_string();
        assert!(
            message.contains("1 whose remote audio download failed"),
            "the download failure must be named: {message}"
        );
        assert!(
            message.contains("HTTP 403 from the asset host"),
            "the first download error must be carried into the summary: {message}"
        );
        assert!(
            !message.contains("duration cap") && !message.contains("undecodable"),
            "a download failure must not be blamed on the clip: {message}"
        );
    }

    /// ASR drops rows it cannot decode or that exceed the duration cap after
    /// reading the source, so the registry must not let `max_rows` bound the
    /// read: a cap applied first would drop rows the filter would have kept.
    #[test]
    fn asr_does_not_bound_the_source_read() {
        assert!(!HfAsrDatasetLoader::default().row_cap_bounds_source_read());
    }

    /// Oracle-captured normalization cases (`soundfile 0.13.1`,
    /// `libsndfile 1.2.2`): each case's `source` is the input clip and its
    /// `payload` is `wav,` followed by the oracle's normalized WAV.
    const ORACLE_FIXTURE: &[u8] =
        include_bytes!("../../tests/dataset_asr/fixtures/hf_asr.json.zst");

    /// A deterministic PCM16 mono 16 kHz WAV of exactly `total_bytes` bytes.
    ///
    /// Sized to the byte rather than the frame so a clip can land exactly on
    /// the header-probe boundary.
    fn pcm16_wav(total_bytes: usize) -> Vec<u8> {
        const HEADER_BYTES: usize = 44;
        assert!(total_bytes >= HEADER_BYTES && total_bytes.is_multiple_of(2));
        let data_len = total_bytes - HEADER_BYTES;
        let mut wav = Vec::with_capacity(total_bytes);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(
            &u32::try_from(36 + data_len)
                .expect("clip fits u32")
                .to_le_bytes(),
        );
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16_u32.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1_u16.to_le_bytes()); // mono
        wav.extend_from_slice(&16_000_u32.to_le_bytes());
        wav.extend_from_slice(&32_000_u32.to_le_bytes()); // byte rate
        wav.extend_from_slice(&2_u16.to_le_bytes()); // block align
        wav.extend_from_slice(&16_u16.to_le_bytes()); // bits per sample
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(
            &u32::try_from(data_len)
                .expect("clip fits u32")
                .to_le_bytes(),
        );
        for frame in 0..data_len / 2 {
            let sample = i16::try_from((frame * 37) % 2000).expect("in range") - 1000;
            wav.extend_from_slice(&sample.to_le_bytes());
        }
        assert_eq!(wav.len(), total_bytes);
        wav
    }

    /// Write one path-backed JSONL dataset over `clips` and load it.
    fn load_path_backed(
        loader: &HfAsrDatasetLoader,
        dataset_dir: &Path,
        clips: &[(String, PathBuf)],
    ) -> Vec<RawRow> {
        let mut jsonl = String::new();
        for (name, path) in clips {
            let row = serde_json::json!({
                "__aiperf_hf_asr": true,
                "transcription": name,
                "audio": {"path": path},
            });
            jsonl.push_str(&row.to_string());
            jsonl.push('\n');
        }
        let dataset = dataset_dir.join("hf_asr.jsonl");
        std::fs::write(&dataset, jsonl).expect("write the path-backed dataset");
        let config = LoadConfig::new(DatasetSource::Path(dataset));
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("build the loader runtime");
        runtime
            .block_on(loader.load(&config))
            .expect("path-backed clips load")
    }

    /// The normalized clip the loader stored for one row, decoded from the
    /// framed payload's canonical base64.
    fn normalized_clip(row: &RawRow) -> Vec<u8> {
        let framed = row
            .value
            .get(NORMALIZED_AUDIO_FIELD)
            .and_then(Value::as_str)
            .expect("a loaded row carries its normalized clip");
        let encoded = framed
            .strip_prefix("wav,")
            .expect("the loader frames the clip as wav,<base64>");
        STANDARD.decode(encoded).expect("canonical base64")
    }

    /// The composer frames the loader's `__aiperf_asr_wav` text as-is, so the
    /// loader must write canonical standard base64: `STANDARD.decode` accepts
    /// exactly what `STANDARD.encode` produced, and re-encoding the decoded
    /// bytes reproduces the stored text. This invariant lets the composer use
    /// the stored base64 without decoding every clip.
    #[test]
    fn normalized_audio_is_canonical_base64() {
        let dir = aiperf_test_support::scratch::tempdir();
        let clips = dir.path().join("wavs");
        std::fs::create_dir(&clips).expect("create the clip directory");
        let path = clips.join("clip.wav");
        std::fs::write(&path, pcm16_wav(4096)).expect("write the clip");
        let rows = load_path_backed(
            &HfAsrDatasetLoader::default(),
            dir.path(),
            &[("clip".to_owned(), path)],
        );
        assert_eq!(rows.len(), 1, "the in-cap clip is retained");
        let framed = rows[0]
            .value
            .get(NORMALIZED_AUDIO_FIELD)
            .and_then(Value::as_str)
            .expect("a loaded row carries its normalized clip");
        let encoded = framed
            .strip_prefix("wav,")
            .expect("the loader frames the clip as wav,<base64>");
        let decoded = STANDARD
            .decode(encoded)
            .expect("the loader writes canonical standard base64");
        assert_eq!(
            STANDARD.encode(&decoded),
            encoded,
            "the stored text must re-encode to exactly itself"
        );
    }

    #[test]
    fn composer_rejects_a_row_the_loader_did_not_normalize() {
        let config = ComposeConfig::new("model", aiperf_core::rng::RngRoot::new(Some(5)));
        let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
        // The composer trusts the loader's canonical base64, so the only
        // payload contract it enforces is that the loader wrote one at all.
        for value in [
            serde_json::json!({}),
            serde_json::json!({NORMALIZED_AUDIO_FIELD: 7}),
        ] {
            let row = RawRow {
                source_scope: None,
                value,
                wire: None,
                session_id: None,
                group_key: None,
                typed: None,
                origin: crate::dataset::loader::RowOrigin::Inline { index: 0 },
            };
            let mut segments = LayeredSegmentBuilder::new();
            let error = HfAsrComposer
                .compose(
                    vec![row],
                    &config,
                    &tokenizer,
                    &mut segments,
                    &mut aiperf_core::segment_store::program::ProgramBuilder::new(),
                    &mut SessionIdGenerator::new("session"),
                )
                .expect_err("an unnormalized row must be rejected");
            assert!(matches!(error, DatasetError::Validation(_)), "{error}");
            let message = error.to_string();
            assert!(message.contains("inline record 0"), "{message}");
            assert!(message.contains("did not normalize audio"), "{message}");
            assert_eq!(segments.freeze().expect("freeze segments").len(), 0);
        }
    }

    #[test]
    fn probe_reuse_condition_tracks_the_read_time_length() {
        const CAP: usize = PATH_HEADER_PROBE_BYTES;
        // (length when statted, length at read time, reuse the prefix?)
        let cases = [
            (CAP - 4096, CAP - 4096, true, "unchanged below the bound"),
            (CAP, CAP, true, "exactly on the bound"),
            (CAP + 1, CAP + 1, false, "one byte above the bound"),
            (CAP, CAP - 1, true, "shrinks below the bound"),
            (CAP + 4096, CAP + 4096, false, "unchanged above the bound"),
            (
                CAP + 8192,
                CAP + 4096,
                false,
                "shrinks but stays above the bound",
            ),
            (CAP - 4096, CAP - 1, true, "grows but stays below the bound"),
            (CAP - 4096, CAP + 4096, false, "grows past the bound"),
            (
                CAP,
                CAP + 4096,
                true,
                "accepted residual: statted on the bound, then grew",
            ),
        ];
        for (file_len, read_len, reuse, case) in cases {
            assert_eq!(
                probe_covers_clip(file_len as u64, read_len.min(CAP)),
                reuse,
                "case {case}: file_len={file_len}, read_len={read_len}"
            );
        }
    }

    #[test]
    fn path_backed_clips_are_read_once_below_the_probe_size() {
        let dir = aiperf_test_support::scratch::tempdir();
        let clips = dir.path().join("wavs");
        std::fs::create_dir(&clips).expect("create the clip directory");
        // One clip strictly below the probe bound, one exactly on it, one
        // above it. The first two fit entirely in the probe's bounded read.
        let cases = [
            ("below", PATH_HEADER_PROBE_BYTES - 4096),
            ("at", PATH_HEADER_PROBE_BYTES),
            ("above", PATH_HEADER_PROBE_BYTES + 64 * 1024),
        ];
        let mut paths = Vec::new();
        for (name, total_bytes) in cases {
            let path = clips.join(format!("{name}.wav"));
            std::fs::write(&path, pcm16_wav(total_bytes)).expect("write the clip");
            paths.push((name.to_owned(), path));
        }

        let loader = HfAsrDatasetLoader::default();
        let rows = load_path_backed(&loader, dir.path(), &paths);

        assert_eq!(rows.len(), paths.len(), "every in-cap clip is retained");
        // Each clip is opened once for its header probe...
        assert_eq!(loader.path_io.probe_opens(), paths.len());
        // ...and only the clip the prefix could not cover is read a second
        // time.
        assert_eq!(
            loader.path_io.full_reads(),
            1,
            "clips within the probe prefix must not be re-read"
        );

        for (row, (name, path)) in rows.iter().zip(&paths) {
            let (expected, _) = audio::normalize(&std::fs::read(path).expect("read the clip"))
                .expect("the clip normalizes");
            assert_eq!(
                normalized_clip(row),
                expected.to_vec(),
                "clip {name} must normalize to the same bytes as a direct read"
            );
        }
    }

    #[test]
    fn path_backed_oracle_fixture_clips_normalize_identically() {
        let fixture: Value =
            serde_json::from_slice(&aiperf_core::fsio::test_util::decode(ORACLE_FIXTURE))
                .expect("the oracle fixture is valid JSON");
        let dir = aiperf_test_support::scratch::tempdir();
        let clips = dir.path().join("wavs");
        std::fs::create_dir(&clips).expect("create the clip directory");

        let mut paths = Vec::new();
        let mut expected = Vec::new();
        for case in fixture["cases"].as_array().expect("fixture cases") {
            if case["requires_decoder"].as_bool() == Some(true) {
                continue;
            }
            let name = case["name"].as_str().expect("case name").to_owned();
            let source = STANDARD
                .decode(case["source"].as_str().expect("case source"))
                .expect("canonical base64 source");
            let payload = case["payload"].as_str().expect("case payload");
            let payload = payload
                .strip_prefix("wav,")
                .expect("the oracle payload is a normalized WAV");
            let path = clips.join(format!("{name}.wav"));
            std::fs::write(&path, source).expect("write the clip");
            paths.push((name, path));
            expected.push(STANDARD.decode(payload).expect("canonical base64 payload"));
        }
        assert!(paths.len() > 1, "the fixture carries path-backed WAV cases");

        let loader = HfAsrDatasetLoader::default();
        let rows = load_path_backed(&loader, dir.path(), &paths);
        assert_eq!(rows.len(), paths.len(), "every oracle WAV case loads");

        let mut hasher = blake3::Hasher::new();
        for ((name, _), (row, expected)) in paths.iter().zip(rows.iter().zip(&expected)) {
            let normalized = normalized_clip(row);
            assert_eq!(
                normalized, *expected,
                "oracle case {name} must normalize to the recorded bytes"
            );
            hasher.update(name.as_bytes());
            hasher.update(&normalized);
        }
        eprintln!(
            "asr oracle fixture normalized checksum: {}",
            hasher.finalize().to_hex()
        );
    }

    /// The oracle fixture's source bytes for one named case.
    fn fixture_clip(name: &str) -> Vec<u8> {
        let fixture: Value =
            serde_json::from_slice(&aiperf_core::fsio::test_util::decode(ORACLE_FIXTURE))
                .expect("the oracle fixture is valid JSON");
        STANDARD
            .decode(
                fixture["cases"]
                    .as_array()
                    .expect("fixture cases")
                    .iter()
                    .find(|case| case["name"] == name)
                    .and_then(|case| case["source"].as_str())
                    .unwrap_or_else(|| panic!("the fixture carries case {name}")),
            )
            .expect("canonical base64 source")
    }

    fn current_thread_runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("build the loader runtime")
    }

    /// A path-backed FLAC clip's duration comes from STREAMINFO, in-process,
    /// and is the value ffprobe reports for the same file.
    #[test]
    fn path_backed_flac_duration_comes_from_streaminfo() {
        let dir = aiperf_test_support::scratch::tempdir();
        let path = dir.path().join("clip.flac");
        let clip = fixture_clip("flac_pcm_24_1ch");
        std::fs::write(&path, &clip).expect("write the FLAC clip");

        let probe = current_thread_runtime()
            .block_on(probe_path_duration(&path, &PathIo::default()))
            .expect("a FLAC header probe cannot fail")
            .expect("the file is a clip");
        let duration = probe.duration.expect("STREAMINFO declares the duration");
        assert_eq!(
            duration,
            flac_duration(&clip).expect("the header answers"),
            "the probe must read STREAMINFO"
        );
        // When the tool is present, the header value must be the one the
        // subprocess would have reported — the fast path replaces it, it does
        // not approximate it.
        if let Ok(reported) = ffprobe_path_duration(&path) {
            assert_eq!(
                duration, reported,
                "STREAMINFO must equal ffprobe's format=duration"
            );
        } else {
            eprintln!("skipping the ffprobe parity leg: this host has no usable ffprobe");
        }
    }

    /// The probe dependency failure is an `Io` error whose cause names the tool.
    ///
    /// `DatasetError::Io` renders only the class label on purpose
    /// (`io_conversion_renders_the_message_once`): the `std::io::Error`
    /// stays reachable through `Error::source()` instead of being printed twice.
    /// `probe_dependency_error` puts the tool and its remedy in that cause, so
    /// the assertions follow the cause rather than the `Display` string — which
    /// contains only the class label, not "ffprobe".
    fn probe_dependency_cause(error: &DatasetError) -> String {
        let source = std::error::Error::source(error).expect("the io::Error must remain the cause");
        source.to_string()
    }

    /// A host without `ffprobe` must not silently load a subset of the corpus.
    ///
    /// The child process runs with a `PATH` that cannot resolve `ffprobe`, so
    /// every probe that would spawn it fails exactly as it does on a host
    /// where the tool is not installed. WAV and native FLAC never reach the
    /// subprocess; anything else must be an error, not a dropped row or an
    /// exported null duration.
    #[test]
    fn a_host_without_ffprobe_fails_closed_instead_of_dropping_rows() {
        const NAME: &str = concat!(
            module_path!(),
            "::a_host_without_ffprobe_fails_closed_instead_of_dropping_rows"
        );
        if aiperf_test_support::isolation::ran_in_child(
            NAME,
            &[("PATH", Some("/nonexistent-aiperf-test-bin"))],
        ) {
            return;
        }

        let dir = aiperf_test_support::scratch::tempdir();
        let runtime = current_thread_runtime();

        // A native FLAC clip is answered by its header, so it loads with no
        // subprocess at all.
        let flac_path = dir.path().join("clip.flac");
        let flac = fixture_clip("flac_pcm_24_1ch");
        std::fs::write(&flac_path, &flac).expect("write the FLAC clip");
        let probe = runtime
            .block_on(probe_path_duration(&flac_path, &PathIo::default()))
            .expect("a FLAC header probe never launches ffprobe")
            .expect("the file is a clip");
        assert_eq!(
            probe.duration,
            flac_duration(&flac),
            "STREAMINFO decides a path-backed FLAC duration"
        );

        // A format neither header answers cannot be probed, and a missing
        // tool must surface as a load error rather than a silent skip.
        let ogg_path = dir.path().join("clip.opus");
        let ogg = fixture_clip("ogg_opus_1ch");
        std::fs::write(&ogg_path, &ogg).expect("write the Ogg clip");
        let error = match runtime.block_on(probe_path_duration(&ogg_path, &PathIo::default())) {
            Err(error) => error,
            Ok(_) => panic!("a missing ffprobe is a dependency failure"),
        };
        assert!(
            probe_dependency_cause(&error).contains("ffprobe"),
            "the probe must report the missing tool: {error}"
        );
        // At the load boundary the error names the tool and the fix, so an
        // operator can act on it instead of guessing why rows vanished.
        let error = load_rows(
            &HfAsrDatasetLoader::default(),
            dir.path(),
            &[serde_json::json!({
                "__aiperf_hf_asr": true,
                "audio": {"path": ogg_path},
            })],
            offline_fetcher(),
        )
        .expect_err("a missing ffprobe must fail the load, not drop the row");
        let message = probe_dependency_cause(&error);
        assert!(
            message.contains("ffprobe") && message.contains("Install ffprobe"),
            "the load error must name the missing tool and how to fix it: {message}"
        );

        // The in-memory route fails closed for the same reason instead of
        // exporting an absent duration.
        let error = runtime
            .block_on(HfAsrDatasetLoader::default().probe_in_memory(&Bytes::from(ogg.clone())))
            .expect_err("a missing ffprobe is a dependency failure");
        assert!(
            probe_dependency_cause(&error).contains("ffprobe"),
            "the in-memory probe must report the missing tool: {error}"
        );
        let error = load_rows(
            &HfAsrDatasetLoader::default(),
            dir.path(),
            &[serde_json::json!({
                "__aiperf_hf_asr": true,
                "audio": {"bytes": STANDARD.encode(&ogg)},
            })],
            offline_fetcher(),
        )
        .expect_err("a missing ffprobe must fail the load, not export a null duration");
        let message = probe_dependency_cause(&error);
        assert!(
            message.contains("ffprobe") && message.contains("Install ffprobe"),
            "the in-memory load error must name the missing tool: {message}"
        );

        // Whole-load: the FLAC row is retained, with the header's duration.
        if audio::resolved_decoder_version().is_some() {
            let rows = load_path_backed(
                &HfAsrDatasetLoader::default(),
                dir.path(),
                &[("flac".to_owned(), flac_path.clone())],
            );
            assert_eq!(rows.len(), 1, "a FLAC row loads on a host with no ffprobe");
            assert_eq!(
                rows[0].value.get(DURATION_FIELD).and_then(Value::as_f64),
                flac_duration(&flac),
                "the exported duration is STREAMINFO's"
            );
        } else {
            eprintln!(
                "skipping the whole-load FLAC assertion: no libsndfile decoder resolves here"
            );
        }
    }

    /// With `ffprobe` present, both routes keep exactly the result they had
    /// before the fail-closed change: the subprocess still decides what it can
    /// read, and a clip it cannot read is still an absent duration rather than
    /// an error.
    #[test]
    fn with_ffprobe_present_both_routes_keep_their_previous_result() {
        let dir = aiperf_test_support::scratch::tempdir();
        let ogg_path = dir.path().join("clip.opus");
        let ogg = fixture_clip("ogg_opus_1ch");
        std::fs::write(&ogg_path, &ogg).expect("write the Ogg clip");

        let Ok(previous_path) = ffprobe_path_duration(&ogg_path) else {
            eprintln!("skipping: this host has no usable ffprobe");
            return;
        };
        let runtime = current_thread_runtime();
        let probe = runtime
            .block_on(probe_path_duration(&ogg_path, &PathIo::default()))
            .expect("a present ffprobe is not a dependency failure")
            .expect("the file is a clip");
        assert_eq!(
            probe.duration,
            Some(previous_path),
            "a present ffprobe still decides a non-native path-backed duration"
        );

        let previous_in_memory = audio_duration_seconds(&ogg).ok();
        let now = runtime
            .block_on(HfAsrDatasetLoader::default().probe_in_memory(&Bytes::from(ogg)))
            .expect("a present ffprobe is not a dependency failure");
        assert_eq!(
            now, previous_in_memory,
            "a present ffprobe keeps the previous in-memory probe result"
        );
    }

    /// The chunker must stream its source: each row is read once, the batches
    /// concatenate to the source sequence in order, and the source is never
    /// advanced more than one batch ahead of delivery.
    ///
    /// The traversal this replaced drained the vector's front per chunk, which
    /// re-moved every remaining row: a million-row split cost roughly 1.95
    /// billion row moves before finishing, and the 256/512-row calibration
    /// benches could not see it. Counting advances rather than elapsed time
    /// keeps the assertion deterministic.
    ///
    /// A move out of a `Vec` is not observable from Rust, so this test cannot
    /// count row moves directly, and the total advance count alone does not
    /// rule out a chunker that collected its source into a vector and then
    /// drained that vector's front: the collect advances each row exactly once
    /// too. What the per-batch delivery/advance comparison establishes is the
    /// property that makes the front-drain impossible here — the source is
    /// consumed incrementally. A collect-then-front-drain chunker advances the
    /// entire source before yielding its first batch, which that comparison
    /// rejects.
    #[test]
    fn chunking_an_owning_row_iterator_streams_each_row_once_in_order() {
        const ROWS: usize = 100_000;
        // A collect-then-front-drain chunker has advanced all `ROWS` rows when
        // it yields its first `ASR_BATCH_ROWS`-row batch, so the per-batch bound
        // below rejects it only while `ROWS > 2 * ASR_BATCH_ROWS`. Raising the
        // batch-size tuning knob past that must fail here, not silently vacate
        // the assertion.
        const _: () = assert!(ROWS > 2 * ASR_BATCH_ROWS);
        let advances = std::cell::Cell::new(0_usize);
        let source = (0..ROWS).inspect(|_| advances.set(advances.get() + 1));
        let mut delivered = 0_usize;
        let mut chunks: Vec<Vec<usize>> = Vec::new();
        for chunk in row_chunks(source, ASR_BATCH_ROWS) {
            delivered += chunk.len();
            let advanced = advances.get();
            assert!(
                advanced <= delivered + ASR_BATCH_ROWS,
                "the source advanced {advanced} times to deliver {delivered} rows: \
                 a chunker that collects its source before yielding the first batch \
                 and drains that vector's front per batch is quadratic in the corpus"
            );
            chunks.push(chunk);
        }
        let advanced = advances.get();
        assert_eq!(delivered, ROWS, "every row is delivered exactly once");
        assert_eq!(
            advanced, ROWS,
            "the traversal advanced {advanced} times for {ROWS} rows: a chunker \
             that re-scans its remainder is quadratic in the corpus"
        );
        assert_eq!(
            chunks.concat(),
            (0..ROWS).collect::<Vec<_>>(),
            "the batches concatenate to the source sequence, in order"
        );
        assert!(
            chunks.iter().all(|chunk| chunk.len() <= ASR_BATCH_ROWS),
            "no chunk exceeds the batch bound"
        );
        assert_eq!(
            chunks.len(),
            ROWS.div_ceil(ASR_BATCH_ROWS),
            "a full corpus splits into the minimal number of batches"
        );
    }

    /// `default_media_column` is the one owner of the format → media mapping,
    /// and the registry forwards each loader's `declares_hf_media()` into
    /// `LoadConfig`. The two must agree: if the mapping's `"hf_asr"` key
    /// drifted from this loader's name, `auto` would silently inline base64
    /// media.
    #[test]
    fn hf_asr_declares_hf_media_through_the_shared_mapping() {
        use crate::dataset::loader::DatasetLoader as _;
        // The default `declares_hf_media` is exactly
        // `default_media_column(self.name()).is_some()`, so this assertion
        // already pins the mapping's `"hf_asr"` key to this loader's name.
        assert!(HfAsrDatasetLoader::default().declares_hf_media());
    }
}
