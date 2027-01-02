// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Synthetic-media publication seam shared by dataset generators and the server.
//!
//! Native generators own pixels, samples, frames, and codec invocation; the
//! publisher owns the final delivery representation. Dataset composition owns
//! this pure contract; live delivery implementations depend on it.

use aiperf_core::segment_store::segment::MediaKind;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;

use super::MediaPublishResult;

/// Encoded media container handed to a synthetic-media publisher.
///
/// Native generators own pixels, samples, frames, and codec invocation; this
/// value leaves the final delivery representation open. The default publisher
/// produces inline values, while an online content-server
/// publisher can persist image/video bytes and return URLs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyntheticMediaFormat {
    /// PNG image.
    ImagePng,
    /// JPEG image.
    ImageJpeg,
    /// PCM WAV audio.
    AudioWav,
    /// MP3 audio.
    AudioMp3,
    /// MP4 video.
    VideoMp4,
    /// WebM video.
    VideoWebM,
}

impl SyntheticMediaFormat {
    /// Media category represented by this encoded container.
    pub const fn kind(self) -> MediaKind {
        match self {
            Self::ImagePng | Self::ImageJpeg => MediaKind::Image,
            Self::AudioWav | Self::AudioMp3 => MediaKind::Audio,
            Self::VideoMp4 | Self::VideoWebM => MediaKind::Video,
        }
    }

    /// Stable filename extension without a leading dot.
    pub const fn extension(self) -> &'static str {
        match self {
            Self::ImagePng => "png",
            Self::ImageJpeg => "jpeg",
            Self::AudioWav => "wav",
            Self::AudioMp3 => "mp3",
            Self::VideoMp4 => "mp4",
            Self::VideoWebM => "webm",
        }
    }

    /// MIME type used by inline data URIs and HTTP responses.
    pub const fn mime_type(self) -> &'static str {
        match self {
            Self::ImagePng => "image/png",
            Self::ImageJpeg => "image/jpeg",
            Self::AudioWav => "audio/wav",
            Self::AudioMp3 => "audio/mpeg",
            Self::VideoMp4 => "video/mp4",
            Self::VideoWebM => "video/webm",
        }
    }
}

/// Final publication policy for one encoded synthetic media value.
///
/// This is intentionally separate from the generator-factory seam: a
/// distribution may replace image generation, media publication, or both.
/// Implementations return the exact endpoint-ready bytes interned by the
/// composer.
pub trait SyntheticMediaPublisher: Send + Sync {
    /// Publish one complete encoded media object.
    fn publish(&self, format: SyntheticMediaFormat, encoded: Bytes) -> MediaPublishResult<Bytes>;
}

/// Default publisher retaining image/video data URIs and `format,base64` audio.
#[derive(Debug, Clone, Copy, Default)]
pub struct InlineSyntheticMediaPublisher;

impl SyntheticMediaPublisher for InlineSyntheticMediaPublisher {
    fn publish(&self, format: SyntheticMediaFormat, encoded: Bytes) -> MediaPublishResult<Bytes> {
        // Build the wire value in a single allocation: append the base64
        // payload straight into the final buffer instead of encoding into an
        // intermediate String and copying it a second time through `format!`.
        // Tests below pin byte equality against an independent reference
        // construction.
        let prefix = inline_prefix(format);
        let encoded_len = encoded.len().div_ceil(3) * 4; // STANDARD pads
        let mut wire = String::with_capacity(prefix.len() + encoded_len);
        wire.push_str(prefix);
        STANDARD.encode_string(encoded, &mut wire);
        Ok(Bytes::from(wire))
    }
}

/// Fixed wire prefix ahead of the base64 payload for each inline format.
const fn inline_prefix(format: SyntheticMediaFormat) -> &'static str {
    match format {
        SyntheticMediaFormat::ImagePng => "data:image/png;base64,",
        SyntheticMediaFormat::ImageJpeg => "data:image/jpeg;base64,",
        SyntheticMediaFormat::AudioWav => "wav,",
        SyntheticMediaFormat::AudioMp3 => "mp3,",
        SyntheticMediaFormat::VideoMp4 => "data:video/mp4;base64,",
        SyntheticMediaFormat::VideoWebM => "data:video/webm;base64,",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent reference construction for byte-for-byte publisher checks.
    fn reference_wire(format: SyntheticMediaFormat, encoded: &[u8]) -> String {
        let base64 = STANDARD.encode(encoded);
        match format.kind() {
            MediaKind::Audio => format!("{},{base64}", format.extension()),
            MediaKind::Image | MediaKind::Video => {
                format!("data:{};base64,{base64}", format.mime_type())
            }
            MediaKind::Text => panic!("synthetic media formats never represent text"),
        }
    }

    #[test]
    fn inline_publish_is_byte_identical_to_legacy_format_construction() {
        let publisher = InlineSyntheticMediaPublisher;
        let formats = [
            SyntheticMediaFormat::ImagePng,
            SyntheticMediaFormat::ImageJpeg,
            SyntheticMediaFormat::AudioWav,
            SyntheticMediaFormat::AudioMp3,
            SyntheticMediaFormat::VideoMp4,
            SyntheticMediaFormat::VideoWebM,
        ];
        // Empty, every base64 remainder boundary, and a payload large enough
        // to cross the base64 crate's internal 1024-byte chunked-encoder
        // buffer many times.
        let sizes = [
            0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 100, 765, 766, 767, 100_000,
        ];
        for format in formats {
            for size in sizes {
                let payload: Vec<u8> = (0..size).map(|i| (i * 31 + size) as u8).collect();
                let wire = publisher
                    .publish(format, Bytes::from(payload.clone()))
                    .unwrap();
                assert_eq!(
                    wire.as_ref(),
                    reference_wire(format, &payload).as_bytes(),
                    "{format:?} size {size}"
                );
            }
        }
    }
}
