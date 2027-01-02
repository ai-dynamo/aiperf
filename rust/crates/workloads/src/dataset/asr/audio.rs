// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SoundFile-compatible ASR normalization, independent of synthetic audio encoding.
//!
//! Plain PCM/IEEE WAV is decoded directly. Other formats use the live engine's
//! registered libsndfile seekable decoder, not FFmpeg's different MP3 decoder
//! and WAV muxer. Native library loading stays outside the hosted closure.

use std::path::Path;

use crate::dataset::error::{DatasetError, Result};
use bytes::Bytes;

/// Build an invalid-audio error shared by direct and native decoding.
pub fn invalid(message: impl Into<String>) -> DatasetError {
    DatasetError::Validation(message.into())
}

/// Actionable dependency failures, distinct from invalid-audio skips.
#[derive(Debug, Clone, Copy)]
pub enum DependencyClass {
    /// No compatible native library was found.
    Missing,
    /// The selected native library could not be loaded.
    Unloadable,
    /// The loaded library does not expose the required decoder API.
    Incompatible,
}

impl DependencyClass {
    pub(crate) const ALL: [Self; 3] = [Self::Missing, Self::Unloadable, Self::Incompatible];

    pub(crate) fn index(self) -> usize {
        match self {
            Self::Missing => 0,
            Self::Unloadable => 1,
            Self::Incompatible => 2,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Missing => "missing",
            Self::Unloadable => "unloadable",
            Self::Incompatible => "incompatible",
        }
    }
}

/// Failure to normalize one ASR clip.
#[derive(Debug)]
pub enum NormalizationError {
    /// The native decoder dependency was absent or unusable.
    Dependency {
        /// Dependency failure category used by omission accounting.
        class: DependencyClass,
        /// Actionable diagnostic detail.
        detail: String,
    },
    /// The input was corrupt or unsupported.
    Audio(DatasetError),
}

impl From<DatasetError> for NormalizationError {
    fn from(error: DatasetError) -> Self {
        Self::Audio(error)
    }
}

impl std::fmt::Display for NormalizationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Dependency { detail, .. } => f.write_str(detail),
            Self::Audio(error) => error.fmt(f),
        }
    }
}

/// Canonical PCM16 WAV bytes and decoded duration, or a normalization failure.
pub type NormalizeResult = std::result::Result<(Bytes, f64), NormalizationError>;

/// Build an actionable native-decoder dependency failure.
pub fn dependency(class: DependencyClass, detail: impl Into<String>) -> NormalizationError {
    NormalizationError::Dependency {
        class,
        detail: format!(
            "{}; install soundfile==0.13.1 or set AIPERF_SNDFILE_LIBRARY to a compatible native libsndfile",
            detail.into()
        ),
    }
}

/// Decode and always rebuild a canonical PCM16 WAV, preserving rate and channels.
pub fn normalize(raw: &[u8]) -> NormalizeResult {
    normalize_with_library(raw, None)
}

// Explicit library injection keeps dependency-failure tests process-local.
pub(crate) fn normalize_with_library(raw: &[u8], library: Option<&Path>) -> NormalizeResult {
    if let Some(wav) = decode_wav(raw)? {
        return Ok(wav);
    }
    decode_sndfile(raw, library)
}

/// Canonical PCM16 WAV under construction.
///
/// The workload owns this format contract; the native engine decoder appends
/// samples through the same conversion used for direct IEEE floating-point WAV.
pub struct Wav {
    bytes: Vec<u8>,
    channels: u16,
    rate: u32,
}

impl Wav {
    /// Build the canonical header and reserve `samples` interleaved output
    /// samples' payload in one allocation.
    ///
    /// Both callers know the decoded size before appending anything — the
    /// WAV path parsed the whole clip, and the libsndfile path was told the
    /// frame count by `sf_open` — so neither needs a growing buffer.
    pub fn with_samples(channels: u16, rate: u32, samples: usize) -> Result<Self> {
        if channels == 0 || rate == 0 {
            return Err(invalid("invalid decoded audio geometry"));
        }
        let align = channels
            .checked_mul(2)
            .ok_or_else(|| invalid("WAV alignment overflow"))?;
        let byte_rate = rate
            .checked_mul(u32::from(align))
            .ok_or_else(|| invalid("WAV byte rate overflow"))?;
        let payload = samples
            .checked_mul(2)
            .ok_or_else(|| invalid("WAV sample count overflow"))?;
        if 44_usize
            .checked_add(payload)
            .is_none_or(|size| size > u32::MAX as usize)
        {
            return Err(invalid("decoded WAV exceeds the RIFF size limit"));
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(44 + payload)
            .map_err(|_| invalid("cannot allocate decoded WAV"))?;
        bytes.extend_from_slice(b"RIFF\0\0\0\0WAVEfmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&channels.to_le_bytes());
        bytes.extend_from_slice(&rate.to_le_bytes());
        bytes.extend_from_slice(&byte_rate.to_le_bytes());
        bytes.extend_from_slice(&align.to_le_bytes());
        bytes.extend_from_slice(&16_u16.to_le_bytes());
        bytes.extend_from_slice(b"data\0\0\0\0");
        Ok(Self {
            bytes,
            channels,
            rate,
        })
    }

    /// Append an already-canonical PCM16 payload.
    ///
    /// `with_samples` reserved exactly this many bytes, so this is one copy.
    /// Sample-loop decoding would be the identity here: `push` maps
    /// `sample / 32768.0` back through `round_ties_even(sample * 2^31)` and
    /// `>> 16`, which returns the same i16 for every value.
    fn extend_pcm16(&mut self, payload: &[u8]) {
        self.bytes.extend_from_slice(payload);
    }

    /// Append one floating-point sample using libsndfile's PCM16 conversion.
    pub fn push(&mut self, sample: f64) {
        // libsndfile 1.2.2 src/pcm.c:d2les_clip_array rounds at full-scale
        // int32 precision (lrint, default ties-to-even), then takes the high
        // 16 bits. Direct floor(sample * 32768) is wrong near boundaries.
        // The pinned SSE2 psf_lrint (src/common.h) uses CVTSD2SI, whose
        // indefinite integer for NaN is INT32_MIN, not Rust's NaN -> 0.
        // pcm.c's ordered clipping comparisons map +/-infinity to the bounds.
        let scaled = if sample.is_nan() || sample == f64::NEG_INFINITY {
            i32::MIN
        } else if sample == f64::INFINITY {
            i32::MAX
        } else {
            (sample * 2147483648.0).round_ties_even() as i32
        };
        let pcm = (scaled >> 16) as i16;
        self.bytes.extend_from_slice(&pcm.to_le_bytes());
    }

    /// Finalize RIFF lengths and return the WAV bytes and duration in seconds.
    pub fn finish(mut self) -> (Bytes, f64) {
        // reserve() enforces the RIFF limit before every append.
        let data_len = (self.bytes.len() - 44) as u32;
        self.bytes[4..8].copy_from_slice(&(data_len + 36).to_le_bytes());
        self.bytes[40..44].copy_from_slice(&data_len.to_le_bytes());
        let duration =
            f64::from(data_len) / (f64::from(self.channels) * 2.0 * f64::from(self.rate));
        (Bytes::from(self.bytes), duration)
    }
}

/// The PCM and IEEE-float sample encodings decoded natively; every other
/// encoding belongs to libsndfile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WavSampleEncoding {
    Pcm8,
    Pcm16,
    Pcm24,
    Pcm32,
    Float32,
    Float64,
}

fn decode_wav(raw: &[u8]) -> Result<Option<(Bytes, f64)>> {
    if raw.len() < 12 || &raw[..4] != b"RIFF" || &raw[8..12] != b"WAVE" {
        return Ok(None);
    }
    let mut cursor = 12_usize;
    let mut format: Option<&[u8; 16]> = None;
    let mut data = None;
    while let Some(header) = raw.get(cursor..).and_then(<[u8]>::first_chunk::<8>) {
        let id = &header[..4];
        if !id.iter().all(|byte| (0x20..0x7f).contains(byte)) {
            return Ok(None); // libsndfile stops/resynchronizes at bad markers
        }
        let len = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
        cursor += 8;
        let end = cursor
            .checked_add(len)
            .ok_or_else(|| invalid("WAV chunk size overflow"))?;
        if id == b"fmt " {
            if format.is_some() || data.is_some() || end > raw.len() {
                return Ok(None); // ambiguous/order-dependent headers belong to libsndfile
            }
            // The fields read below live in the first 16 bytes; a shorter
            // fmt chunk belongs to libsndfile.
            let Some(fmt) = raw[cursor..end].first_chunk::<16>() else {
                return Ok(None);
            };
            format = Some(fmt);
        } else if id == b"data" {
            if format.is_none() || data.is_some() {
                return Ok(None);
            }
            // Let libsndfile decide unclosed header repairs instead of interpreting
            // the undeclared tail as both sample data and possible chunk headers.
            if len == 0 && raw[4..8] == 8_u32.to_le_bytes() && raw.len() > 44 {
                return Ok(None);
            }
            let payload = &raw[cursor..end.min(raw.len())];
            if payload.starts_with(b"OggS") || payload.starts_with(b"wvpk") {
                return Ok(None); // wav.c sniffs these payloads as alternative codecs
            }
            data = Some(payload);
        } else if id == b"PEAK" {
            // wav.c requires fmt before PEAK; wavlike.c requires exactly
            // the 8-byte header plus one 8-byte peak record per channel.
            let Some(fmt) = format else { return Ok(None) };
            let channels = u16::from_le_bytes([fmt[2], fmt[3]]);
            if end > raw.len() || len != 8 + 8 * usize::from(channels) {
                return Ok(None);
            }
        } else if id == b"fact" && len < 4 {
            // libsndfile reads four bytes regardless of the declared length;
            // shorter fact chunks alter its parser position and can reject.
            return Ok(None);
        } else if end > raw.len() || !matches!(id, b"JUNK" | b"fact") {
            // Other printable markers can carry container-specific semantics
            // (e.g. a nested RIFF). Do not reproduce that parser heuristically.
            return Ok(None);
        }
        cursor = end
            .checked_add(len & 1)
            .ok_or_else(|| invalid("WAV chunk size overflow"))?;
    }
    let Some(fmt) = format else { return Ok(None) };
    let code = u16::from_le_bytes([fmt[0], fmt[1]]);
    let channels = u16::from_le_bytes([fmt[2], fmt[3]]);
    let rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
    let align = u16::from_le_bytes([fmt[12], fmt[13]]);
    let bits = u16::from_le_bytes([fmt[14], fmt[15]]);
    let encoding = match (code, bits) {
        (1, 8) => WavSampleEncoding::Pcm8,
        (1, 16) => WavSampleEncoding::Pcm16,
        (1, 24) => WavSampleEncoding::Pcm24,
        (1, 32) => WavSampleEncoding::Pcm32,
        (3, 32) => WavSampleEncoding::Float32,
        (3, 64) => WavSampleEncoding::Float64,
        _ => return Ok(None), // compressed/extensible WAV belongs to libsndfile
    };
    let width = usize::from(bits / 8);
    let expected_align = usize::from(channels)
        .checked_mul(width)
        .ok_or_else(|| invalid("WAV alignment overflow"))?;
    // wavlike.c repairs zero block alignment for PCM using channels * width.
    let has_repaired_alignment = code == 1 && align == 0;
    if channels == 0
        || channels > 1024
        || (!has_repaired_alignment && usize::from(align) != expected_align)
    {
        // wavlike.c's PCM/IEEE decoding derives width from bit depth, not
        // declared alignment. Delegate mismatches (including float align=0)
        // so admitted recordings are never mistaken for corrupt audio.
        return Ok(None);
    }
    let Some(data) = data else { return Ok(None) };
    let data = &data[..data.len() / expected_align * expected_align];
    let mut wav = Wav::with_samples(channels, rate, data.len() / width)?;
    if encoding == WavSampleEncoding::Pcm16 {
        wav.extend_pcm16(data);
    } else {
        for sample in data.chunks_exact(width) {
            // `chunks_exact(width)` yields exactly `bits / 8` bytes, so every
            // index below is in bounds and each fixed-size array is filled
            // without a fallible conversion.
            let value = match encoding {
                WavSampleEncoding::Pcm8 => (f64::from(sample[0]) - 128.0) / 128.0,
                WavSampleEncoding::Pcm16 => {
                    f64::from(i16::from_le_bytes([sample[0], sample[1]])) / 32768.0
                }
                WavSampleEncoding::Pcm24 => {
                    f64::from(i32::from_le_bytes([0, sample[0], sample[1], sample[2]]))
                        / 2147483648.0
                }
                WavSampleEncoding::Pcm32 => {
                    f64::from(i32::from_le_bytes([
                        sample[0], sample[1], sample[2], sample[3],
                    ])) / 2147483648.0
                }
                WavSampleEncoding::Float32 => f64::from(f32::from_le_bytes([
                    sample[0], sample[1], sample[2], sample[3],
                ])),
                WavSampleEncoding::Float64 => f64::from_le_bytes([
                    sample[0], sample[1], sample[2], sample[3], sample[4], sample[5], sample[6],
                    sample[7],
                ]),
            };
            wav.push(value);
        }
    }
    Ok(Some(wav.finish()))
}

/// Native decoder binding supplied by the live engine.
///
/// The function receives the optional explicit library path used by dependency
/// failure tests. Production callers pass `None` and use the process-wide
/// decoder cache in the implementation.
pub type DecodeNative = fn(&[u8], Option<&Path>) -> NormalizeResult;

/// One engine-owned native ASR decoder registration.
pub struct NativeDecoderRegistration {
    /// Decode compressed or non-canonical audio into the workload's WAV format.
    pub decode: DecodeNative,
    /// Resolve the native library and report its version for parity gating.
    pub resolved_version: fn() -> Option<String>,
}

/// Native ASR decoder implementations linked into this executable.
#[linkme::distributed_slice]
pub static NATIVE_DECODER_REGISTRATIONS: [NativeDecoderRegistration];

fn decode_sndfile(raw: &[u8], library: Option<&Path>) -> NormalizeResult {
    let mut registrations = NATIVE_DECODER_REGISTRATIONS.iter();
    let Some(decoder) = registrations.next() else {
        return Err(dependency(
            DependencyClass::Missing,
            "ASR compressed or non-PCM/IEEE WAV audio requires SoundFile 0.13.1's native library",
        ));
    };
    if registrations.next().is_some() {
        return Err(dependency(
            DependencyClass::Incompatible,
            "multiple native ASR decoder implementations are linked",
        ));
    }
    (decoder.decode)(raw, library)
}

/// The registered decoder's version, or `None` when no native decoder resolves.
#[cfg(test)]
pub(crate) fn resolved_decoder_version() -> Option<String> {
    NATIVE_DECODER_REGISTRATIONS
        .first()
        .and_then(|decoder| (decoder.resolved_version)())
}
