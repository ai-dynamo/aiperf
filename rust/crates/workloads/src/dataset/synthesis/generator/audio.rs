// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native synthetic audio and source-audio normalization.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;

use aiperf_core::rng::namespace::{
    DATASET_AUDIO_DATA, DATASET_AUDIO_DURATION, DATASET_AUDIO_FORMAT,
};
use aiperf_core::rng::{
    ConfiguredRandomGenerator, RandomGenerator, RngRoot, RuntimeRandomGenerator,
    SamplingDistribution,
};
use bytes::Bytes;

use super::{GeneratedMedia, SyntheticAudioConfig, SyntheticAudioFormat, SyntheticMediaGenerator};
use crate::dataset::error::{DatasetError, Result};
use crate::dataset::media::synthetic::{
    InlineSyntheticMediaPublisher, SyntheticMediaFormat, SyntheticMediaPublisher,
};
use aiperf_core::segment_store::segment::MediaKind;

const MP3_SAMPLE_RATES: &[u32] = &[
    8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000,
];
const SUPPORTED_DEPTHS: &[u16] = &[8, 16, 24, 32];
const AUDIO_DURATION_FLOOR: f64 = 0.01;

/// Rust-native Gaussian-noise audio generator.
pub struct NativeAudioGenerator {
    config: SyntheticAudioConfig,
    duration_rng: ConfiguredRandomGenerator,
    format_rng: ConfiguredRandomGenerator,
    data_rng: ConfiguredRandomGenerator,
    publisher: Arc<dyn SyntheticMediaPublisher>,
}

impl NativeAudioGenerator {
    /// Validate audio geometry and initialize independent deterministic RNG streams.
    pub fn new(config: SyntheticAudioConfig, root: RngRoot) -> Result<Self> {
        Self::new_with_publisher(config, root, Arc::new(InlineSyntheticMediaPublisher))
    }

    /// Validate audio geometry and bind an injected final publication policy.
    pub fn new_with_publisher(
        config: SyntheticAudioConfig,
        root: RngRoot,
        publisher: Arc<dyn SyntheticMediaPublisher>,
    ) -> Result<Self> {
        validate_config(&config)?;
        Ok(Self {
            config,
            duration_rng: root.derive_generator(DATASET_AUDIO_DURATION),
            format_rng: root.derive_generator(DATASET_AUDIO_FORMAT),
            data_rng: root.derive_generator(DATASET_AUDIO_DATA),
            publisher,
        })
    }

    pub(crate) fn generate_wav(
        &mut self,
        duration_seconds: f64,
        sample_rate_hz: u32,
        bit_depth: u16,
        channels: u16,
    ) -> Result<Bytes> {
        generate_noise_wav(
            &mut self.data_rng,
            duration_seconds,
            sample_rate_hz,
            bit_depth,
            channels,
        )
    }
}

impl SyntheticMediaGenerator for NativeAudioGenerator {
    fn generate(&mut self) -> Result<Option<GeneratedMedia>> {
        let duration = match &self.config.duration_seconds {
            SamplingDistribution::Normal(normal) => {
                sample_audio_duration(&mut self.duration_rng, normal.mean, normal.stddev)?
                    .clamp(
                        normal.min.unwrap_or(f64::NEG_INFINITY),
                        normal.max.unwrap_or(f64::INFINITY),
                    )
                    .max(AUDIO_DURATION_FLOOR)
            }
            distribution => distribution
                .sample(&mut self.duration_rng)
                .map_err(|error| DatasetError::Validation(error.to_string()))?
                .max(AUDIO_DURATION_FLOOR),
        };
        let sample_rate_hz = *numpy_select(&mut self.format_rng, &self.config.sample_rates_hz)?;
        let bit_depth = *numpy_select(&mut self.format_rng, &self.config.bit_depths)?;
        let wav = self.generate_wav(duration, sample_rate_hz, bit_depth, self.config.channels)?;
        let (format, encoded) = match self.config.format {
            SyntheticAudioFormat::Wav => (SyntheticMediaFormat::AudioWav, wav),
            SyntheticAudioFormat::Mp3 => (SyntheticMediaFormat::AudioMp3, encode_mp3(&wav)?),
        };
        Ok(Some(GeneratedMedia {
            kind: MediaKind::Audio,
            wire: self.publisher.publish(format, encoded)?,
            duration_seconds: Some(duration),
        }))
    }
}

fn sample_audio_duration(rng: &mut impl RandomGenerator, mean: f64, stddev: f64) -> Result<f64> {
    rng.sample_normal(mean, stddev, AUDIO_DURATION_FLOOR, f64::INFINITY)
        .map_err(|error| DatasetError::Validation(error.to_string()))
}

/// Select one element with the oracle's `RandomGenerator.numpy_choice`:
/// a uniform
/// with-replacement scalar draw on the generator's numpy PCG64 stream, not
/// `choice`'s CPython stream. Multi-element sample-rate/depth lists must
/// reproduce the oracle's seeded selection sequence; single-element lists
/// are value-identical under either stream. Construction validation already
/// rejects empty lists; the guard keeps this helper total on its own.
fn numpy_select<'a, T>(rng: &mut impl RandomGenerator, values: &'a [T]) -> Result<&'a T> {
    if values.is_empty() {
        return Err(DatasetError::Validation(
            "audio sample-rate and bit-depth lists must be non-empty".into(),
        ));
    }
    let index = rng.numpy_choice_uniform(values.len() as i64, 1)[0];
    Ok(&values[index as usize])
}

/// Return the duration of WAV/FFmpeg-readable audio bytes.
pub fn audio_duration_seconds(raw: &[u8]) -> Result<f64> {
    if let Some(duration) = wav_duration(raw)? {
        return Ok(duration);
    }
    let output = run_filter(
        "ffprobe",
        &[
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            "pipe:0",
        ],
        raw,
    )?;
    parse_ffprobe_duration(&output)
}

/// Parse and validate ffprobe's `format=duration` output.
fn parse_ffprobe_duration(output: &[u8]) -> Result<f64> {
    let duration = std::str::from_utf8(output)
        .map_err(|error| DatasetError::Validation(format!("ffprobe returned non-UTF-8: {error}")))?
        .trim()
        .parse::<f64>()
        .map_err(|error| DatasetError::Validation(format!("invalid ffprobe duration: {error}")))?;
    if !duration.is_finite() || duration < 0.0 {
        return Err(DatasetError::Validation(format!(
            "invalid audio duration {duration}"
        )));
    }
    Ok(duration)
}

/// Compute a clip's duration from a WAV header prefix plus the file's total
/// length — the header probe for path-backed rows ahead of any full read
/// The `data` chunk's declared length is clamped to the bytes
/// the file actually holds past the data header
/// (`min(declared, file_len - data_offset)`), which is libsndfile's
/// behavior, verified by execution against the pinned oracle: a header
/// declaring 31 s over a 0.5 s body reports 0.5 s there, not 31 s. The
/// clamp is the oracle's `sf.info` semantics; the remaining duration
/// arithmetic is the formula shared with `wav_duration`. `wav_duration`
/// itself cannot serve here: it clamps `data` to the *prefix* buffer, which would understate the duration of
/// any file whose body extends past the prefix.
///
/// Returns `Ok(None)` for non-WAVE input so the caller can fall back to
/// ffprobe. A malformed header — or one whose `data` chunk header lies beyond
/// the prefix — is `Err`, i.e. an unreadable duration: the bounded prefix is
/// the disclosed boundary the oracle's seeking `sf.info` does not have.
pub fn wav_prefix_duration(prefix: &[u8], file_len: u64) -> Result<Option<f64>> {
    if prefix.len() < 12 || &prefix[..4] != b"RIFF" || &prefix[8..12] != b"WAVE" {
        return Ok(None);
    }
    let mut cursor = 12;
    let mut byte_rate = None;
    let mut data_len = None;
    // The walk needs only chunk headers (and the fmt body up to byte_rate);
    // chunk bodies may extend past the prefix — a chunk whose header starts
    // past the prefix simply ends the walk.
    while let Some(header) = prefix.get(cursor..).and_then(<[u8]>::first_chunk::<8>) {
        let id = &header[..4];
        let len = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
        cursor += 8;
        if id == b"fmt " {
            if len < 16 || cursor + 12 > prefix.len() {
                return Err(DatasetError::Validation(
                    "WAV fmt chunk is too short or truncated".into(),
                ));
            }
            // Invariant: the guard above admits only a fmt body whose
            // byte_rate field is fully inside the prefix.
            byte_rate = Some(u32::from_le_bytes([
                prefix[cursor + 8],
                prefix[cursor + 9],
                prefix[cursor + 10],
                prefix[cursor + 11],
            ]));
        } else if id == b"data" {
            // libsndfile clamps the declared length to the bytes the file
            // actually holds past the data header (verified against the
            // oracle's sf.info by execution).
            let held = file_len.saturating_sub(cursor as u64);
            data_len = Some((len as u64).min(held));
        }
        if byte_rate.is_some() && data_len.is_some() {
            break;
        }
        let declared_end = cursor
            .checked_add(len)
            .ok_or_else(|| DatasetError::Validation("WAV chunk length overflow".into()))?;
        cursor = declared_end + (len & 1);
    }
    let byte_rate =
        byte_rate.ok_or_else(|| DatasetError::Validation("WAV has no fmt chunk".into()))?;
    let data_len = data_len.ok_or_else(|| {
        DatasetError::Validation("WAV data chunk header is beyond the probe prefix".into())
    })?;
    if byte_rate == 0 {
        return Err(DatasetError::Validation("WAV byte rate is zero".into()));
    }
    Ok(Some(data_len as f64 / f64::from(byte_rate)))
}

/// Probe an on-disk audio file's container duration with ffprobe — the
/// path-backed probe for non-WAV clips. The file is opened by
/// ffprobe itself; nothing is materialized into the process.
pub fn ffprobe_path_duration(path: &Path) -> Result<f64> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        // The `file:` prefix keeps a dataset-authored path that starts with
        // '-' from parsing as an option, or one containing a protocol
        // separator from parsing as a URL.
        .arg({
            let mut prefixed = std::ffi::OsString::from("file:");
            prefixed.push(path);
            prefixed
        })
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|error| {
            DatasetError::Io(std::io::Error::new(
                error.kind(),
                format!("failed to launch ffprobe: {error}"),
            ))
        })?;
    if !output.status.success() {
        return Err(DatasetError::Validation(format!(
            "ffprobe failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    if output.stdout.is_empty() {
        return Err(DatasetError::Validation(
            "ffprobe produced no output".into(),
        ));
    }
    parse_ffprobe_duration(&output.stdout)
}

/// Decode any FFmpeg-readable audio into PCM WAV and return its exact duration.
/// RIFF/WAVE input is already a WAV container and is returned verbatim.
pub fn transcode_audio_to_wav(raw: &[u8]) -> Result<(Bytes, f64)> {
    if let Some(duration) = wav_duration(raw)? {
        return Ok((Bytes::copy_from_slice(raw), duration));
    }
    let wav = run_filter(
        "ffmpeg",
        &[
            "-v",
            "error",
            "-i",
            "pipe:0",
            "-f",
            "wav",
            "-acodec",
            "pcm_s16le",
            "pipe:1",
        ],
        raw,
    )?;
    let duration = wav_duration(&wav)?
        .ok_or_else(|| DatasetError::Validation("FFmpeg returned an invalid WAV stream".into()))?;
    Ok((Bytes::from(wav), duration))
}

pub(crate) fn generate_noise_wav(
    rng: &mut impl RuntimeRandomGenerator,
    duration_seconds: f64,
    sample_rate_hz: u32,
    bit_depth: u16,
    channels: u16,
) -> Result<Bytes> {
    if !duration_seconds.is_finite() || duration_seconds < 0.01 {
        return Err(DatasetError::Validation(format!(
            "audio duration must be finite and at least 0.01 seconds, got {duration_seconds}"
        )));
    }
    validate_pcm(sample_rate_hz, bit_depth, channels)?;
    let frames = (duration_seconds * f64::from(sample_rate_hz)).floor();
    if frames >= usize::MAX as f64 {
        return Err(DatasetError::Validation(
            "audio sample count exceeds addressable memory".into(),
        ));
    }
    let frames = frames as usize;
    let samples = frames
        .checked_mul(usize::from(channels))
        .ok_or_else(|| DatasetError::Validation("audio sample count overflow".into()))?;
    let bytes_per_sample = usize::from(bit_depth / 8);
    let data_len = samples
        .checked_mul(bytes_per_sample)
        .ok_or_else(|| DatasetError::Validation("audio byte count overflow".into()))?;
    let data_len_u32 = u32::try_from(data_len)
        .map_err(|_| DatasetError::Validation("WAV data exceeds the 4 GiB RIFF limit".into()))?;
    let block_align = channels
        .checked_mul(bit_depth / 8)
        .ok_or_else(|| DatasetError::Validation("WAV block alignment overflow".into()))?;
    let byte_rate = sample_rate_hz
        .checked_mul(u32::from(block_align))
        .ok_or_else(|| DatasetError::Validation("WAV byte rate overflow".into()))?;

    // RIFF chunks are word-aligned; the padding is not part of the data size.
    let padding = data_len_u32 & 1;
    let riff_len = data_len_u32
        .checked_add(36 + padding)
        .ok_or_else(|| DatasetError::Validation("WAV exceeds the 4 GiB RIFF limit".into()))?;
    let mut wav = Vec::with_capacity(44 + data_len + padding as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_len.to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&channels.to_le_bytes());
    wav.extend_from_slice(&sample_rate_hz.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&bit_depth.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len_u32.to_le_bytes());

    match bit_depth {
        8 => append_noise_pcm(&mut wav, rng, samples, |sample| {
            [((sample + 1.0) * 127.5).round() as u8]
        }),
        16 => append_noise_pcm(&mut wav, rng, samples, |sample| {
            ((sample * f64::from(i16::MAX)) as i16).to_le_bytes()
        }),
        24 => append_noise_pcm(&mut wav, rng, samples, |sample| {
            // libsndfile takes the high three bytes of full-scale int32 input:
            // truncate toward zero first, then arithmetic-shift (floor for negatives).
            let value = ((sample * f64::from(i32::MAX)) as i32) >> 8;
            let bytes = value.to_le_bytes();
            [bytes[0], bytes[1], bytes[2]]
        }),
        32 => append_noise_pcm(&mut wav, rng, samples, |sample| {
            ((sample * f64::from(i32::MAX)) as i32).to_le_bytes()
        }),
        other => {
            return Err(DatasetError::Validation(format!(
                "unsupported PCM bit depth {other}"
            )));
        }
    }
    debug_assert_eq!(
        wav.len(),
        44 + data_len,
        "PCM bytes must match the WAV header"
    );
    if padding != 0 {
        wav.push(0);
    }
    Ok(Bytes::from(wav))
}

fn append_noise_pcm<const N: usize>(
    wav: &mut Vec<u8>,
    rng: &mut impl RuntimeRandomGenerator,
    samples: usize,
    encode: impl Fn(f64) -> [u8; N],
) {
    for _ in 0..samples {
        // These fixed normal parameters are valid by construction. Keep scalar
        // draws (including their order/count), without revalidating each sample.
        let sample = rng.normal(0.0, 0.3).clamp(-1.0, 1.0);
        wav.extend_from_slice(&encode(sample));
    }
}

fn validate_config(config: &SyntheticAudioConfig) -> Result<()> {
    if config.batch_size == 0 {
        return Err(DatasetError::Validation(
            "an audio generator requires batch_size > 0".into(),
        ));
    }
    if config.duration_seconds.expected_value() < 0.01 {
        return Err(DatasetError::Validation(
            "audio duration expected value must be at least 0.01 seconds".into(),
        ));
    }
    if config.sample_rates_hz.is_empty() || config.bit_depths.is_empty() {
        return Err(DatasetError::Validation(
            "audio sample-rate and bit-depth lists must be non-empty".into(),
        ));
    }
    for sample_rate in &config.sample_rates_hz {
        validate_pcm(*sample_rate, config.bit_depths[0], config.channels)?;
        if config.format == SyntheticAudioFormat::Mp3 && !MP3_SAMPLE_RATES.contains(sample_rate) {
            return Err(DatasetError::Validation(format!(
                "MP3 does not support sample rate {sample_rate}; supported rates are {MP3_SAMPLE_RATES:?}"
            )));
        }
    }
    for depth in &config.bit_depths {
        validate_pcm(config.sample_rates_hz[0], *depth, config.channels)?;
    }
    Ok(())
}

fn validate_pcm(sample_rate_hz: u32, bit_depth: u16, channels: u16) -> Result<()> {
    if sample_rate_hz == 0 {
        return Err(DatasetError::Validation(
            "audio sample rate must be positive".into(),
        ));
    }
    if !SUPPORTED_DEPTHS.contains(&bit_depth) {
        return Err(DatasetError::Validation(format!(
            "unsupported audio bit depth {bit_depth}; expected one of {SUPPORTED_DEPTHS:?}"
        )));
    }
    if !(1..=2).contains(&channels) {
        return Err(DatasetError::Validation(format!(
            "audio channels must be 1 or 2, got {channels}"
        )));
    }
    Ok(())
}

/// The pure in-memory WAV fast path of [`audio_duration_seconds`]: a header
/// walk over bytes the caller already holds, with no I/O and no subprocess.
///
/// `Ok(Some(_))` is a WAV clip's duration, `Ok(None)` means the bytes are not
/// WAV and the caller must fall back to [`audio_duration_seconds`]'s ffprobe
/// probe, and `Err` is a malformed WAV (an unreadable duration).
///
/// Exposed so a caller that must decide *where* the probe runs — on the async
/// worker for this O(1) walk, or on the blocking pool for the ffprobe
/// subprocess — can take the cheap branch without paying a task hop first.
pub fn wav_duration(raw: &[u8]) -> Result<Option<f64>> {
    if raw.len() < 12 || &raw[..4] != b"RIFF" || &raw[8..12] != b"WAVE" {
        return Ok(None);
    }
    let mut cursor = 12;
    let mut byte_rate = None;
    let mut data_len = None;
    while let Some(header) = raw.get(cursor..).and_then(<[u8]>::first_chunk::<8>) {
        let id = &header[..4];
        let len = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
        cursor += 8;
        let declared_end = cursor
            .checked_add(len)
            .ok_or_else(|| DatasetError::Validation("WAV chunk length overflow".into()))?;
        // FFmpeg uses 0xffff_ffff for a non-seekable pipe's RIFF/data size.
        // In that legal streaming form, the data chunk consumes the remainder.
        let streaming_data = id == b"data" && declared_end > raw.len();
        let end = if streaming_data {
            raw.len()
        } else {
            declared_end
        };
        if end > raw.len() {
            return Err(DatasetError::Validation(
                "WAV chunk extends past end of input".into(),
            ));
        }
        if id == b"fmt " {
            if len < 16 {
                return Err(DatasetError::Validation(
                    "WAV fmt chunk is too short".into(),
                ));
            }
            // `len >= 16` and the chunk ends within the input, so the
            // byte_rate field is in bounds.
            byte_rate = Some(u32::from_le_bytes([
                raw[cursor + 8],
                raw[cursor + 9],
                raw[cursor + 10],
                raw[cursor + 11],
            ]));
        } else if id == b"data" {
            data_len = Some(end - cursor);
        }
        if streaming_data {
            break;
        }
        cursor = end + (len & 1);
    }
    let byte_rate =
        byte_rate.ok_or_else(|| DatasetError::Validation("WAV has no fmt chunk".into()))?;
    let data_len =
        data_len.ok_or_else(|| DatasetError::Validation("WAV has no data chunk".into()))?;
    if byte_rate == 0 {
        return Err(DatasetError::Validation("WAV byte rate is zero".into()));
    }
    Ok(Some(data_len as f64 / f64::from(byte_rate)))
}

/// The duration of a native FLAC stream, read from its STREAMINFO header.
///
/// This is the value [`audio_duration_seconds`] reaches through the ffprobe
/// subprocess, computed without one: ffprobe reports `format=duration` for
/// FLAC as STREAMINFO's total-sample count rescaled to the microsecond time
/// base (`av_rescale_q` with `AV_ROUND_NEAR_INF`, i.e. round half away from
/// zero) and printed as `seconds.microseconds`, so the value is exactly
/// `round(total_samples * 1_000_000 / sample_rate) / 1_000_000`.
///
/// `None` means the bytes are not a native FLAC stream with a declared
/// sample count — an Ogg-encapsulated FLAC, a stream whose STREAMINFO is not
/// the first metadata block, or a header with an unknown length — and the
/// caller must fall back to the subprocess probe. The parse is a bounded
/// header read over bytes the caller already holds: no I/O, no allocation.
pub fn flac_duration(raw: &[u8]) -> Option<f64> {
    /// `fLaC` magic plus the STREAMINFO block header and its fixed body.
    const HEADER_BYTES: usize = 8 + 34;
    if raw.len() < HEADER_BYTES || &raw[..4] != b"fLaC" {
        return None;
    }
    // STREAMINFO is the first metadata block and is never the last one, so
    // its type must be 0 and its "last block" bit must be clear.
    if raw[4] & 0x7f != 0 {
        return None;
    }
    let body = &raw[8..HEADER_BYTES];
    // The 64 bits after the four fixed-width size fields pack, most
    // significant first: sample rate (20), channels - 1 (3), bits per
    // sample - 1 (5), total samples (36).
    let packed = u64::from_be_bytes(body[10..18].try_into().ok()?);
    let rate = packed >> 44;
    let total_samples = packed & 0x0f_ffff_ffff;
    // A zero rate or a zero "unknown" sample count is what ffprobe estimates
    // from the bitrate instead, which this header cannot reproduce.
    if rate == 0 || total_samples == 0 {
        return None;
    }
    let micros = (total_samples * 1_000_000 + rate / 2) / rate;
    Some(micros as f64 / 1_000_000.0)
}

fn encode_mp3(wav: &[u8]) -> Result<Bytes> {
    run_filter(
        "ffmpeg",
        &[
            "-v", "error", "-f", "wav", "-i", "pipe:0", "-f", "mp3", "pipe:1",
        ],
        wav,
    )
    .map(Bytes::from)
}

/// A filter's stdin writer thread the OS refused to start; the spawn's own
/// `io::Error` is the `source()`, so `kind()` and `raw_os_error()` survive.
#[derive(Debug, thiserror::Error)]
#[error("failed to start {program} stdin writer")]
struct StdinWriterStartError {
    program: String,
    source: std::io::Error,
}

fn run_filter(program: &str, args: &[&str], input: &[u8]) -> Result<Vec<u8>> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| {
            DatasetError::Io(std::io::Error::new(
                error.kind(),
                format!("failed to launch {program}: {error}"),
            ))
        })?;
    // Write stdin on a dedicated thread so the parent can drain stdout/stderr
    // concurrently: FFmpeg output larger than a pipe buffer (~64 KiB, i.e. any
    // audio longer than a couple of seconds) would otherwise deadlock, with the
    // child blocked writing stdout while we block writing stdin.
    let mut stdin = child.stdin.take().ok_or_else(|| {
        DatasetError::Io(std::io::Error::other(format!(
            "{program} was spawned without a stdin pipe"
        )))
    })?;
    let owned_input = input.to_vec();
    let writer = match std::thread::Builder::new()
        .name("aiperf-audio-filter-stdin".to_owned())
        .spawn(move || -> std::io::Result<()> {
            stdin.write_all(&owned_input)?;
            // Drop `stdin` to send EOF so the child can finish and close stdout.
            drop(stdin);
            Ok(())
        }) {
        Ok(writer) => writer,
        Err(error) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(DatasetError::Io(std::io::Error::new(
                error.kind(),
                StdinWriterStartError {
                    program: program.to_owned(),
                    source: error,
                },
            )));
        }
    };
    let output = child.wait_with_output()?;
    // A BrokenPipe here means the child closed stdin early (typically because it
    // failed); surface its stderr from the status check below instead of masking
    // it with the write error.
    let written = writer.join().map_err(|_| {
        DatasetError::Io(std::io::Error::other(format!(
            "{program} stdin writer thread panicked"
        )))
    })?;
    if let Err(error) = written
        && error.kind() != std::io::ErrorKind::BrokenPipe
    {
        return Err(DatasetError::Io(error));
    }
    if !output.status.success() {
        return Err(DatasetError::Validation(format!(
            "{program} failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    if output.stdout.is_empty() {
        return Err(DatasetError::Validation(format!(
            "{program} produced no output"
        )));
    }
    Ok(output.stdout)
}

#[cfg(test)]
mod tests {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;

    use super::*;

    #[test]
    fn normal_audio_duration_retries_below_floor_in_generator() {
        let root = RngRoot::new(Some(3));
        let mut raw_rng =
            aiperf_core::rng::PythonRandomGenerator::derive(3, "dataset.audio.duration");
        let first = raw_rng
            .sample_normal(0.02, 0.02, f64::NEG_INFINITY, f64::INFINITY)
            .unwrap();
        let accepted = raw_rng
            .sample_normal(0.02, 0.02, f64::NEG_INFINITY, f64::INFINITY)
            .unwrap();
        assert!((0.0..AUDIO_DURATION_FLOOR).contains(&first));
        assert_eq!((accepted * 48_000.0).floor() as usize, 1_309);

        let config = SyntheticAudioConfig {
            batch_size: 1,
            duration_seconds: SamplingDistribution::normal(0.02, 0.02).unwrap(),
            sample_rates_hz: vec![48_000],
            bit_depths: vec![16],
            channels: 1,
            ..SyntheticAudioConfig::default()
        };
        let mut generator = NativeAudioGenerator::new(config, root).unwrap();
        generator.duration_rng = ConfiguredRandomGenerator::Python(
            aiperf_core::rng::PythonRandomGenerator::derive(3, "dataset.audio.duration"),
        );
        let generated = generator.generate().unwrap().unwrap();
        assert_eq!(generated.duration_seconds, Some(accepted));
        let encoded = generated.wire.split(|byte| *byte == b',').nth(1).unwrap();
        let wav = STANDARD.decode(encoded).unwrap();
        assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()), 2_618);
    }

    #[test]
    fn bounded_python_normal_exhausts_retries_before_fallback() {
        let mut capped =
            aiperf_core::rng::PythonRandomGenerator::derive(3, "dataset.audio.duration");
        assert_eq!(
            capped
                .sample_normal(0.02, 0.02, 1_000.0, f64::INFINITY)
                .unwrap(),
            1_000.0
        );
        let mut control =
            aiperf_core::rng::PythonRandomGenerator::derive(3, "dataset.audio.duration");
        for _ in 0..10_000 {
            assert!(
                control
                    .sample_normal(0.02, 0.02, f64::NEG_INFINITY, f64::INFINITY)
                    .unwrap()
                    < 1_000.0
            );
        }
        assert_eq!(
            capped
                .sample_normal(0.02, 0.02, f64::NEG_INFINITY, f64::INFINITY)
                .unwrap(),
            control
                .sample_normal(0.02, 0.02, f64::NEG_INFINITY, f64::INFINITY)
                .unwrap()
        );
    }

    #[test]
    fn pcm_encoding_matches_checked_scalar_draws_for_both_backends() {
        for bit_depth in SUPPORTED_DEPTHS {
            for channels in [1, 2] {
                for is_python in [true, false] {
                    let make_rng = || {
                        if is_python {
                            ConfiguredRandomGenerator::Python(
                                aiperf_core::rng::PythonRandomGenerator::derive(
                                    42,
                                    "dataset.audio.data",
                                ),
                            )
                        } else {
                            ConfiguredRandomGenerator::Rust(
                                aiperf_core::rng::RustRandomGenerator::from_seed(Some(42)),
                            )
                        }
                    };
                    let mut rng = make_rng();
                    let mut reference = make_rng();
                    for _ in 0..3 {
                        let wav =
                            generate_noise_wav(&mut rng, 0.01003125, 48_000, *bit_depth, channels)
                                .unwrap();
                        let mut pcm = Vec::new();
                        for _ in 0..481 * usize::from(channels) {
                            let sample =
                                reference.normal_checked(0.0, 0.3).unwrap().clamp(-1.0, 1.0);
                            match bit_depth {
                                8 => pcm.push(((sample + 1.0) * 127.5).round() as u8),
                                16 => pcm.extend_from_slice(
                                    &((sample * f64::from(i16::MAX)) as i16).to_le_bytes(),
                                ),
                                24 => {
                                    let value = ((sample * f64::from(i32::MAX)) as i32) >> 8;
                                    pcm.extend_from_slice(&value.to_le_bytes()[..3]);
                                }
                                32 => pcm.extend_from_slice(
                                    &((sample * f64::from(i32::MAX)) as i32).to_le_bytes(),
                                ),
                                _ => panic!("unexpected test case"),
                            }
                        }
                        if pcm.len() & 1 != 0 {
                            pcm.push(0);
                        }
                        assert_eq!(&wav[44..], pcm);
                        assert_eq!(rng.random_u64(), reference.random_u64());
                    }
                }
            }
        }
    }

    #[test]
    fn format_selection_uses_the_oracle_numpy_choice_stream() {
        // The oracle selects sample rate and bit depth with
        // `RandomGenerator.numpy_choice` (uniform, with replacement, one
        // draw) on the format generator's numpy stream — rate first, then
        // depth. Pin that
        // routing: replaying the same draws on a fresh identically-derived
        // generator must reproduce the selected (rate, depth) sequence.
        let config = SyntheticAudioConfig {
            batch_size: 1,
            duration_seconds: aiperf_core::rng::SamplingDistribution::fixed(0.02).unwrap(),
            sample_rates_hz: vec![8_000, 16_000, 44_100, 48_000],
            bit_depths: vec![8, 16, 24, 32],
            channels: 2,
            ..SyntheticAudioConfig::default()
        };
        let mut generator = NativeAudioGenerator::new(config, RngRoot::new(Some(42))).unwrap();
        generator.format_rng = ConfiguredRandomGenerator::Python(
            aiperf_core::rng::PythonRandomGenerator::derive(42, "dataset.audio.format"),
        );
        let mut reference =
            aiperf_core::rng::PythonRandomGenerator::derive(42, "dataset.audio.format");
        for _ in 0..8 {
            let expected_rate = [8_000_u32, 16_000, 44_100, 48_000]
                [reference.numpy_choice_uniform(4, 1)[0] as usize];
            let expected_depth =
                [8_u16, 16, 24, 32][reference.numpy_choice_uniform(4, 1)[0] as usize];
            let generated = generator.generate().unwrap().unwrap();
            let encoded = generated.wire.strip_prefix(b"wav,").unwrap();
            let wav = STANDARD.decode(encoded).unwrap();
            assert_eq!(
                u32::from_le_bytes(wav[24..28].try_into().unwrap()),
                expected_rate
            );
            assert_eq!(
                u16::from_le_bytes(wav[34..36].try_into().unwrap()),
                expected_depth
            );
            assert_eq!(u16::from_le_bytes(wav[22..24].try_into().unwrap()), 2);
            let data_len = u32::from_le_bytes(wav[40..44].try_into().unwrap()) as usize;
            let frames = data_len / (usize::from(expected_depth / 8) * 2);
            assert_eq!(frames, (0.02 * f64::from(expected_rate)) as usize);
        }
    }

    #[test]
    fn empty_format_selection_lists_are_rejected_at_construction() {
        // The `62510dc2b` reference rejects empty sample_rates/depths in numpy
        // `choice` at generate time; `8bb6c2cd` rejects them in AudioConfig
        // validation. Config-v2 lowering validates nonempty sample-rate and depth
        // choices, regardless of audio enablement. This direct-construction
        // guard also protects callers bypassing that validation.
        for (rates, depths) in [(vec![], vec![16]), (vec![16_000], vec![]), (vec![], vec![])] {
            let config = SyntheticAudioConfig {
                batch_size: 1,
                duration_seconds: aiperf_core::rng::SamplingDistribution::fixed(0.02).unwrap(),
                sample_rates_hz: rates,
                bit_depths: depths,
                channels: 1,
                ..SyntheticAudioConfig::default()
            };
            let Err(error) = NativeAudioGenerator::new(config, RngRoot::new(Some(7))) else {
                panic!("empty selection lists must be rejected at construction");
            };
            assert!(
                error.to_string().contains("must be non-empty"),
                "unexpected construction error: {error}"
            );
        }
    }

    #[test]
    fn sub_floor_duration_mean_is_rejected_at_construction() {
        // Audio length must exceed 0.01 seconds. Python at 62510dc2b rejects
        // a sub-floor duration at the first generate() call; native rejects
        // the invalid configuration at construction, before any generation draw.
        let config = SyntheticAudioConfig {
            batch_size: 1,
            duration_seconds: aiperf_core::rng::SamplingDistribution::fixed(0.005).unwrap(),
            sample_rates_hz: vec![16_000],
            bit_depths: vec![16],
            channels: 1,
            ..SyntheticAudioConfig::default()
        };
        let Err(error) = NativeAudioGenerator::new(config, RngRoot::new(Some(42))) else {
            panic!("a sub-floor duration mean must be rejected at construction");
        };
        assert!(
            error.to_string().contains("at least 0.01 seconds"),
            "unexpected construction error: {error}"
        );
    }

    #[test]
    fn unsupported_mp3_rate_and_bit_depth_are_rejected_at_construction() {
        // Oracle (executed at the 62510dc2b pin) raises ConfigurationError at draw time; native validates every configured rate and depth at construction. MP3
        // permits 8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100 and
        // 48000 Hz; bit depth must be one of 8, 16, 24 or 32.
        let mp3_config = SyntheticAudioConfig {
            batch_size: 1,
            duration_seconds: aiperf_core::rng::SamplingDistribution::fixed(0.02).unwrap(),
            sample_rates_hz: vec![12_500],
            bit_depths: vec![16],
            channels: 1,
            format: SyntheticAudioFormat::Mp3,
        };
        let Err(error) = NativeAudioGenerator::new(mp3_config, RngRoot::new(Some(42))) else {
            panic!("an unsupported MP3 sample rate must be rejected at construction");
        };
        assert!(
            error
                .to_string()
                .contains("MP3 does not support sample rate 12500"),
            "unexpected construction error: {error}"
        );

        let depth_config = SyntheticAudioConfig {
            batch_size: 1,
            duration_seconds: aiperf_core::rng::SamplingDistribution::fixed(0.02).unwrap(),
            sample_rates_hz: vec![16_000],
            bit_depths: vec![12],
            channels: 1,
            ..SyntheticAudioConfig::default()
        };
        let Err(error) = NativeAudioGenerator::new(depth_config, RngRoot::new(Some(42))) else {
            panic!("an unsupported bit depth must be rejected at construction");
        };
        assert!(
            error.to_string().contains("unsupported audio bit depth 12"),
            "unexpected construction error: {error}"
        );
    }

    #[test]
    fn wav_generation_preserves_geometry_and_duration() {
        let config = SyntheticAudioConfig {
            batch_size: 1,
            duration_seconds: aiperf_core::rng::SamplingDistribution::fixed(0.025).unwrap(),
            sample_rates_hz: vec![8_000],
            bit_depths: vec![24],
            channels: 2,
            ..SyntheticAudioConfig::default()
        };
        let mut generator = NativeAudioGenerator::new(config, RngRoot::new(Some(4))).unwrap();
        let generated = generator.generate().unwrap().unwrap();
        let encoded = generated.wire.split(|byte| *byte == b',').nth(1).unwrap();
        let wav = STANDARD.decode(encoded).unwrap();
        assert_eq!(audio_duration_seconds(&wav).unwrap(), 0.025);
        let (normalized, duration) = transcode_audio_to_wav(&wav).unwrap();
        assert_eq!(normalized.as_ref(), wav);
        assert_eq!(duration, 0.025);
    }

    #[test]
    fn wav24_preserves_full_scale_amplitude_relative_to_wav32() {
        for channels in [1, 2] {
            let generate = |depth| {
                let config = SyntheticAudioConfig {
                    batch_size: 1,
                    duration_seconds: SamplingDistribution::fixed(0.1).unwrap(),
                    sample_rates_hz: vec![48_000],
                    bit_depths: vec![depth],
                    channels,
                    ..SyntheticAudioConfig::default()
                };
                let mut generator =
                    NativeAudioGenerator::new(config, RngRoot::new(Some(42))).unwrap();
                let generated = generator.generate().unwrap().unwrap();
                let encoded = generated.wire.strip_prefix(b"wav,").unwrap();
                STANDARD.decode(encoded).unwrap()
            };
            let wav24 = generate(24);
            let wav32 = generate(32);
            assert_eq!(
                u16::from_le_bytes(wav24[22..24].try_into().unwrap()),
                channels
            );
            assert_eq!(u16::from_le_bytes(wav24[34..36].try_into().unwrap()), 24);
            let (pcm24, remainder24) = wav24[44..].as_chunks::<3>();
            let (pcm32, remainder32) = wav32[44..].as_chunks::<4>();
            assert!(remainder24.is_empty());
            assert!(remainder32.is_empty());
            let samples24: Vec<_> = pcm24
                .iter()
                .map(|bytes| {
                    // Sign-extend the little-endian PCM-24 sample.
                    i32::from_le_bytes([0, bytes[0], bytes[1], bytes[2]]) >> 8
                })
                .collect();
            let samples32: Vec<_> = pcm32
                .iter()
                .map(|bytes| i32::from_le_bytes(*bytes))
                .collect();
            assert_eq!(samples24.len(), 4_800 * usize::from(channels));
            assert_eq!(samples24.len(), samples32.len());
            for (actual, reference) in samples24.iter().zip(&samples32) {
                assert_eq!(*actual, reference >> 8);
            }
            let rms = |samples: &[i32], full_scale: f64| {
                (samples
                    .iter()
                    .map(|sample| (f64::from(*sample) / full_scale).powi(2))
                    .sum::<f64>()
                    / samples.len() as f64)
                    .sqrt()
            };
            let rms24 = rms(&samples24, 8_388_608.0);
            let rms32 = rms(&samples32, 2_147_483_648.0);
            assert!((rms24 / rms32 - 1.0).abs() < 1e-3);
            assert!((rms24 - 0.3).abs() < 0.03, "PCM-24 RMS {rms24}");
        }
    }

    #[test]
    fn odd_pcm_data_is_word_padded_without_extending_duration() {
        for depth in [8, 24] {
            for channels in [1, 2] {
                let mut rng: ConfiguredRandomGenerator =
                    RngRoot::new(Some(42)).derive_generator("dataset.audio.data");
                let wav =
                    generate_noise_wav(&mut rng, 0.01003125, 48_000, depth, channels).unwrap();
                let data_len = 481 * usize::from(channels) * usize::from(depth / 8);
                let padding = data_len & 1;
                assert_eq!(wav.len(), 44 + data_len + padding);
                assert_eq!(
                    u32::from_le_bytes(wav[4..8].try_into().unwrap()) as usize,
                    wav.len() - 8
                );
                assert_eq!(
                    u32::from_le_bytes(wav[40..44].try_into().unwrap()) as usize,
                    data_len
                );
                if padding != 0 {
                    assert_eq!(wav.last(), Some(&0));
                }
                assert_eq!(audio_duration_seconds(&wav).unwrap(), 481.0 / 48_000.0);
            }
        }
    }

    #[test]
    fn wav_riff_length_overflow_is_rejected_before_allocation() {
        let mut rng: ConfiguredRandomGenerator =
            RngRoot::new(Some(42)).derive_generator("dataset.audio.data");
        let error = generate_noise_wav(&mut rng, 4_294_967_280.0, 1, 8, 1).unwrap_err();
        assert_eq!(
            error.to_string(),
            "invalid dataset: WAV exceeds the 4 GiB RIFF limit"
        );
    }

    /// Canonical PCM16 mono WAV at 16 kHz: header declares
    /// `declared_data_len`, body holds `actual_data_len` zero bytes.
    fn wav_header_fixture(declared_data_len: u32, actual_data_len: usize) -> Vec<u8> {
        let mut wav = Vec::with_capacity(44 + actual_data_len);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + declared_data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16_u32.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes());
        wav.extend_from_slice(&16_000_u32.to_le_bytes());
        wav.extend_from_slice(&32_000_u32.to_le_bytes());
        wav.extend_from_slice(&2_u16.to_le_bytes());
        wav.extend_from_slice(&16_u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&declared_data_len.to_le_bytes());
        wav.extend(std::iter::repeat_n(0, actual_data_len));
        wav
    }

    #[test]
    fn wav_prefix_duration_clamps_the_declared_length_to_the_file() {
        // 0.5 s at 32,000 bytes/s = 16,000 bytes of PCM.
        let wav = wav_header_fixture(16_000, 16_000);
        let file_len = wav.len() as u64;
        assert_eq!(wav_prefix_duration(&wav, file_len).unwrap(), Some(0.5));
        // A header prefix without the body still yields the exact duration
        // when the file's length says the body is present — the point of the
        // probe.
        assert_eq!(
            wav_prefix_duration(&wav[..512], file_len).unwrap(),
            Some(0.5)
        );
        // A header declaring 31 s over a 0.5 s body reports 0.5 s:
        // libsndfile clamps the declared length to the file's actual length
        // (verified against the oracle's sf.info by execution — the oracle
        // LOADS such a row).
        let mismatched = wav_header_fixture(31 * 32_000, 16_000);
        let mismatched_len = mismatched.len() as u64;
        assert_eq!(
            wav_prefix_duration(&mismatched[..512], mismatched_len).unwrap(),
            Some(0.5)
        );
        // ...and the same declaration backed by a full 31 s body reports
        // 31 s, so a genuinely over-limit clip still skips at the gate.
        let full = wav_header_fixture(31 * 32_000, (31 * 32_000) as usize);
        let full_len = full.len() as u64;
        assert_eq!(
            wav_prefix_duration(&full[..512], full_len).unwrap(),
            Some(31.0)
        );
        // wav_duration cannot serve as the prefix probe: on a prefix of a
        // well-formed file its buffer clamp understates the duration
        // (468 bytes held / 32,000 per second)...
        assert_eq!(wav_duration(&full[..512]).unwrap(), Some(0.014_625));
        // ...while agreeing with the clamped prefix probe on the mismatched
        // full buffer.
        assert_eq!(wav_duration(&mismatched).unwrap(), Some(0.5));
    }

    #[test]
    fn wav_prefix_duration_reports_non_wav_and_malformed_headers() {
        // Non-WAVE input is Ok(None) so the caller can fall back to ffprobe.
        assert_eq!(wav_prefix_duration(b"OggS........", 4096).unwrap(), None);
        assert_eq!(wav_prefix_duration(&[0u8; 256], 256).unwrap(), None);
        // A WAVE header whose data chunk header is beyond the prefix is an
        // unreadable duration (Err), not a clamped one.
        let mut padded = wav_header_fixture(16_000, 16_000);
        // Insert a 4 KiB junk chunk between fmt and data so data's header
        // leaves a short prefix.
        let mut junk = Vec::new();
        junk.extend_from_slice(b"JUNK");
        junk.extend_from_slice(&4096_u32.to_le_bytes());
        junk.extend(std::iter::repeat_n(0, 4096));
        padded.splice(36..36, junk);
        let padded_len = padded.len() as u64;
        assert!(wav_prefix_duration(&padded[..512], padded_len).is_err());
        // A truncated fmt body (byte_rate unreadable) is malformed.
        let wav = wav_header_fixture(16_000, 16_000);
        let wav_len = wav.len() as u64;
        assert!(wav_prefix_duration(&wav[..20], wav_len).is_err());
    }

    #[test]
    #[ignore = "requires ffmpeg for mp3 encoding"]
    fn ffmpeg_mp3_round_trip_is_decodable() {
        let config = SyntheticAudioConfig {
            batch_size: 1,
            duration_seconds: aiperf_core::rng::SamplingDistribution::fixed(0.1).unwrap(),
            format: SyntheticAudioFormat::Mp3,
            sample_rates_hz: vec![16_000],
            bit_depths: vec![16],
            channels: 1,
        };
        let mut generator = NativeAudioGenerator::new(config, RngRoot::new(Some(5))).unwrap();
        let generated = generator.generate().unwrap().unwrap();
        let mp3 = STANDARD
            .decode(generated.wire.split(|byte| *byte == b',').nth(1).unwrap())
            .unwrap();
        let (wav, duration) = transcode_audio_to_wav(&mp3).unwrap();
        assert!(wav.starts_with(b"RIFF"));
        assert!(duration >= 0.09);
    }

    /// A native FLAC stream whose STREAMINFO declares `total_samples` at
    /// `rate`, with `first_block_type` in place of STREAMINFO's type 0.
    fn flac_header(rate: u32, total_samples: u64, first_block_type: u8) -> Vec<u8> {
        let mut raw = Vec::new();
        raw.extend_from_slice(b"fLaC");
        raw.push(first_block_type);
        raw.extend_from_slice(&34_u32.to_be_bytes()[1..]);
        raw.extend_from_slice(&4096_u16.to_be_bytes()); // min block size
        raw.extend_from_slice(&4096_u16.to_be_bytes()); // max block size
        raw.extend_from_slice(&[0, 0, 0]); // min frame size
        raw.extend_from_slice(&[0, 0, 0]); // max frame size
        let packed = (u64::from(rate) << 44) | (1_u64 << 36) | total_samples;
        raw.extend_from_slice(&packed.to_be_bytes());
        raw.extend_from_slice(&[0; 16]); // MD5
        raw
    }

    /// The header duration must be the value ffprobe reports for FLAC:
    /// STREAMINFO's sample count rescaled to microseconds with
    /// `AV_ROUND_NEAR_INF` and printed as `seconds.microseconds`.
    #[test]
    fn flac_duration_matches_the_ffprobe_rescale() {
        for (rate, total_samples) in [
            (16_000_u32, 80_640_u64),
            (16_000, 80_641),
            (44_100, 222_264),
            (48_000, 1),
            (8_000, 7),
        ] {
            let expected = ((total_samples * 1_000_000 + u64::from(rate) / 2) / u64::from(rate))
                as f64
                / 1_000_000.0;
            assert_eq!(
                flac_duration(&flac_header(rate, total_samples, 0)),
                Some(expected),
                "rate={rate} total_samples={total_samples}"
            );
        }
    }

    /// Anything this header cannot reproduce must fall back to the subprocess
    /// probe rather than report a guessed duration.
    #[test]
    fn flac_duration_declines_what_the_header_cannot_answer() {
        assert_eq!(flac_duration(b"RIFF\0\0\0\0WAVEfmt "), None, "not FLAC");
        assert_eq!(flac_duration(b"OggS\0\0\0\0\0\0\0\0"), None, "Ogg-FLAC");
        assert_eq!(
            flac_duration(&flac_header(16_000, 80_640, 4)),
            None,
            "STREAMINFO is not the first metadata block"
        );
        assert_eq!(
            flac_duration(&flac_header(16_000, 0, 0)),
            None,
            "an unknown sample count is what ffprobe estimates from the bitrate"
        );
        assert_eq!(
            flac_duration(&flac_header(0, 80_640, 0)),
            None,
            "a zero sample rate has no duration"
        );
        let mut truncated = flac_header(16_000, 80_640, 0);
        truncated.truncate(20);
        assert_eq!(flac_duration(&truncated), None, "truncated header");
    }
}
