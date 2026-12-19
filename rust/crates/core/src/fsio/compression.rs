// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compression-frame identification for stored artifacts.
//!
//! One owner for the frame magic table. A consumer that has to decide whether
//! bytes are compressed, and which codec opens them, asks here rather than
//! comparing magic prefixes itself: duplicated tables drift, and a consumer
//! holding its own copy silently treats a newly supported codec's bytes as
//! plain input.

/// gzip member magic (RFC 1952).
pub const GZIP_MAGIC: &[u8] = &[0x1f, 0x8b];
/// zstd frame magic (RFC 8878).
pub const ZSTD_MAGIC: &[u8] = &[0x28, 0xb5, 0x2f, 0xfd];

/// Compression frame a byte prefix opens, if any.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameEncoding {
    Gzip,
    Zstd,
    None,
}

impl FrameEncoding {
    /// Encoding the leading bytes of `bytes` indicate.
    ///
    /// Sniffing the frame rather than trusting a filename keeps a mislabelled
    /// artifact from reaching the wrong decoder.
    pub fn sniff(bytes: &[u8]) -> Self {
        if bytes.starts_with(GZIP_MAGIC) {
            Self::Gzip
        } else if bytes.starts_with(ZSTD_MAGIC) {
            Self::Zstd
        } else {
            Self::None
        }
    }

    /// Whether this encoding denotes compression.
    pub fn is_compressed(self) -> bool {
        self != Self::None
    }

    /// Whether `bytes` open a gzip member.
    pub fn is_gzip(bytes: &[u8]) -> bool {
        Self::sniff(bytes) == Self::Gzip
    }

    /// Whether `bytes` open a zstd frame.
    pub fn is_zstd(bytes: &[u8]) -> bool {
        Self::sniff(bytes) == Self::Zstd
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sniff_identifies_each_frame_and_defaults_to_none() {
        assert_eq!(
            FrameEncoding::sniff(&[0x1f, 0x8b, 0x08]),
            FrameEncoding::Gzip
        );
        assert_eq!(
            FrameEncoding::sniff(&[0x28, 0xb5, 0x2f, 0xfd, 0x00]),
            FrameEncoding::Zstd
        );
        assert_eq!(FrameEncoding::sniff(b"{\"a\": 1}"), FrameEncoding::None);
        assert_eq!(FrameEncoding::sniff(&[]), FrameEncoding::None);
    }

    #[test]
    fn a_partial_magic_is_not_a_frame() {
        // A truncated prefix must not be mistaken for the codec it resembles.
        assert_eq!(FrameEncoding::sniff(&[0x1f]), FrameEncoding::None);
        assert_eq!(
            FrameEncoding::sniff(&[0x28, 0xb5, 0x2f]),
            FrameEncoding::None
        );
    }

    #[test]
    fn only_none_is_uncompressed() {
        assert!(FrameEncoding::Gzip.is_compressed());
        assert!(FrameEncoding::Zstd.is_compressed());
        assert!(!FrameEncoding::None.is_compressed());
    }
}
