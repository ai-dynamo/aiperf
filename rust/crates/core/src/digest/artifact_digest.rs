// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The validated `blake3:` artifact digest identity and its error.
//!
//! The digest is a pure value — `parse` validates a
//! prefixed lowercase-hex BLAKE3 digest and performs no I/O — while the rest of
//! `artifact` is a capability-limited I/O surface, so the two are separate
//! crates. The digest is used by more than one consumer (including
//! `aiperf-graph` and the eval crates), so it lives in a crate with no
//! dependencies on other workspace crates rather than inside a single consumer.

use serde::{Deserialize, Serialize};

/// A validated `blake3:` artifact digest.
///
/// Boundary-owned because both the graph and eval crates name it: `graph`
/// records it on dynamic-control receipts and agent leases, while `eval` uses
/// it as the identity of every imported package artifact. Owning it here keeps
/// the dependency one-directional (eval drives graph, never the reverse).
#[derive(Clone, Debug, Serialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArtifactDigest(String);

impl ArtifactDigest {
    /// Parses a lowercase hexadecimal BLAKE3 digest with its algorithm prefix.
    pub fn parse(value: impl Into<String>) -> Result<Self, EvalIdentityError> {
        let value = value.into();
        let Some(hex) = value.strip_prefix("blake3:") else {
            return Err(EvalIdentityError::InvalidDigest(value));
        };
        if hex.len() != 64
            || !hex
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
        {
            return Err(EvalIdentityError::InvalidDigest(value));
        }
        Ok(Self(value))
    }

    /// Constructs a canonical digest from arbitrary immutable bytes.
    pub fn from_bytes(bytes: &[u8]) -> Self {
        Self(format!("blake3:{}", blake3::hash(bytes).to_hex()))
    }

    /// Constructs the same canonical digest with bounded working memory.
    /// Reader custody, path admission and any input-size policy remain with the caller.
    pub fn from_reader(mut reader: impl std::io::Read) -> std::io::Result<Self> {
        let mut hasher = blake3::Hasher::new();
        let mut buffer = [0u8; 8192];
        loop {
            let count = match reader.read(&mut buffer) {
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                result => result?,
            };
            if count == 0 {
                break;
            }
            hasher.update(&buffer[..count]);
        }
        Ok(Self(format!("blake3:{}", hasher.finalize().to_hex())))
    }

    /// Borrows the canonical digest representation.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Borrows the 64 lowercase hexadecimal characters without the algorithm prefix.
    ///
    /// Construction and deserialization validate the fixed ASCII `blake3:` prefix.
    /// Records and serialization use the qualified representation.
    pub fn bare_hex(&self) -> &str {
        &self.0["blake3:".len()..]
    }
}

impl<'de> Deserialize<'de> for ArtifactDigest {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Self::parse(String::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

/// Invalid immutable evaluation identity.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum EvalIdentityError {
    /// A required identifier was empty.
    #[error("{0} must not be empty")]
    Empty(&'static str),
    /// A digest was not canonical BLAKE3 text.
    #[error("invalid BLAKE3 digest {0:?}")]
    InvalidDigest(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn artifact_digest_bare_hex_preserves_qualified_identity_and_wire() {
        let hex = "0123456789abcdef".repeat(4);
        let qualified = format!("blake3:{hex}");
        let digest = ArtifactDigest::parse(&qualified).unwrap();
        assert_eq!(digest.bare_hex(), hex);
        assert_eq!(digest.as_str(), qualified);
        assert_eq!(
            serde_json::to_string(&digest).unwrap(),
            format!("\"{qualified}\"")
        );
        let from_bytes = ArtifactDigest::from_bytes(b"snapshot bytes");
        assert_eq!(from_bytes.bare_hex().len(), 64);
        assert_eq!(
            from_bytes.as_str(),
            format!("blake3:{}", from_bytes.bare_hex())
        );
    }

    #[test]
    fn artifact_digest_reader_preserves_exact_wire_and_propagates_io_failures() {
        use std::io::{self, Read};
        struct InterruptedThenShort<'a> {
            bytes: &'a [u8],
            interrupted: bool,
        }
        impl Read for InterruptedThenShort<'_> {
            fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
                if !self.interrupted {
                    self.interrupted = true;
                    return Err(io::ErrorKind::Interrupted.into());
                }
                let count = output.len().min(3).min(self.bytes.len());
                output[..count].copy_from_slice(&self.bytes[..count]);
                self.bytes = &self.bytes[count..];
                Ok(count)
            }
        }
        for bytes in [
            b"".as_slice(),
            b"snapshot bytes".as_slice(),
            &vec![0xa5; 1024 * 1024],
        ] {
            let digest = ArtifactDigest::from_reader(InterruptedThenShort {
                bytes,
                interrupted: false,
            })
            .unwrap();
            assert_eq!(digest, ArtifactDigest::from_bytes(bytes));
            assert_eq!(
                serde_json::to_vec(&digest).unwrap(),
                serde_json::to_vec(&ArtifactDigest::from_bytes(bytes)).unwrap()
            );
        }
        struct Refused;
        impl Read for Refused {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                Err(io::ErrorKind::PermissionDenied.into())
            }
        }
        assert_eq!(
            ArtifactDigest::from_reader(Refused).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(
            ArtifactDigest::from_reader(std::io::Cursor::new(b"partial").chain(Refused))
                .unwrap_err()
                .kind(),
            io::ErrorKind::PermissionDenied
        );
        let mut large = std::io::repeat(0xa5).take(16 * 1024 * 1024);
        let streamed = ArtifactDigest::from_reader(&mut large).unwrap();
        assert_eq!(
            streamed,
            ArtifactDigest::from_bytes(&vec![0xa5; 16 * 1024 * 1024])
        );
    }
}
