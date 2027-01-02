// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stable whole-corpus identity of a request-only recorded corpus.
//!
//! A distributed controller plans against the recorded corpus it acquired; a
//! worker group acquires the corpus again before it executes. The
//! [`RecordedCorpusDigest`] binds the two acquisitions: the controller carries
//! the digest it planned against, and the worker refuses to replay a corpus
//! whose recomputed digest differs.
//!
//! The digest is derived only from facts the bounded, no-follow acquisition
//! boundary already produced: the selected strict source format, the EXO
//! manifest digest when present, and every acquired source object's name and
//! BLAKE3 digest of its raw acquired bytes, in the acquisition's canonical
//! (sorted) order. It contains no timestamp, host, path prefix, process salt or
//! iteration-order dependence, so two acquisitions of the same bytes agree in
//! any process on any host. It never carries corpus content.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use super::hermes::ValidatedHermesReplayCorpus;

/// BLAKE3 key-derivation context; changing the encoding requires a new version.
const CORPUS_DIGEST_CONTEXT: &str = "aiperf recorded-agent request-only corpus digest v1";

/// Stable 32-byte identity of one acquired request-only recorded corpus.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct RecordedCorpusDigest([u8; 32]);

impl RecordedCorpusDigest {
    /// Compute the digest of one validated Hermès/EXO request-only corpus.
    ///
    /// Every variable-length field is length-prefixed, so no two distinct
    /// field sequences share an encoding.
    #[must_use]
    pub fn of_hermes_corpus(corpus: &ValidatedHermesReplayCorpus) -> Self {
        let mut hasher = blake3::Hasher::new_derive_key(CORPUS_DIGEST_CONTEXT);
        let mut field = |bytes: &[u8]| {
            hasher.update(&(bytes.len() as u64).to_le_bytes());
            hasher.update(bytes);
        };
        field(corpus.source_format.as_bytes());
        match corpus.exo_manifest_digest.as_deref() {
            Some(digest) => {
                field(b"exo_manifest");
                field(digest.as_bytes());
            }
            None => field(b"no_exo_manifest"),
        }
        field(&(corpus.source_digests.len() as u64).to_le_bytes());
        for source in &corpus.source_digests {
            field(source.source_name.as_bytes());
            field(source.blake3.as_bytes());
        }
        Self(*hasher.finalize().as_bytes())
    }

    /// Construct a digest from its raw bytes.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// The raw digest bytes.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Refuse when the `actual` worker acquisition differs from this
    /// controller-planned digest.
    ///
    /// `corpus` is a stable, content-free corpus identity (source format and
    /// authored source location); it is the only corpus fact in the error.
    pub fn verify(&self, actual: Self, corpus: &str) -> Result<(), RecordedCorpusDigestMismatch> {
        if *self == actual {
            return Ok(());
        }
        Err(RecordedCorpusDigestMismatch {
            corpus: corpus.to_owned(),
            planned: *self,
            actual,
        })
    }
}

impl fmt::Display for RecordedCorpusDigest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.0 {
            write!(formatter, "{byte:02x}")?;
        }
        Ok(())
    }
}

impl fmt::Debug for RecordedCorpusDigest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "RecordedCorpusDigest({self})")
    }
}

/// A recorded-corpus digest string that is not 64 lowercase hex digits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvalidRecordedCorpusDigest;

impl fmt::Display for InvalidRecordedCorpusDigest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("recorded corpus digest must be 64 lowercase hexadecimal digits")
    }
}

impl std::error::Error for InvalidRecordedCorpusDigest {}

impl FromStr for RecordedCorpusDigest {
    type Err = InvalidRecordedCorpusDigest;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let bytes = text.as_bytes();
        if bytes.len() != 64 {
            return Err(InvalidRecordedCorpusDigest);
        }
        let nibble = |digit: u8| match digit {
            b'0'..=b'9' => Ok(digit - b'0'),
            b'a'..=b'f' => Ok(digit - b'a' + 10),
            _ => Err(InvalidRecordedCorpusDigest),
        };
        let mut digest = [0u8; 32];
        for (index, byte) in digest.iter_mut().enumerate() {
            *byte = (nibble(bytes[2 * index])? << 4) | nibble(bytes[2 * index + 1])?;
        }
        Ok(Self(digest))
    }
}

impl TryFrom<String> for RecordedCorpusDigest {
    type Error = InvalidRecordedCorpusDigest;

    fn try_from(text: String) -> Result<Self, Self::Error> {
        text.parse()
    }
}

impl From<RecordedCorpusDigest> for String {
    fn from(digest: RecordedCorpusDigest) -> Self {
        digest.to_string()
    }
}

/// A worker acquired a different recorded corpus than the controller planned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedCorpusDigestMismatch {
    /// Stable, content-free corpus identity.
    pub corpus: String,
    /// Digest the controller planned against.
    pub planned: RecordedCorpusDigest,
    /// Digest of this worker's acquisition.
    pub actual: RecordedCorpusDigest,
}

impl fmt::Display for RecordedCorpusDigestMismatch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "recorded corpus {} changed after controller planning: controller planned corpus \
             digest {} but this worker acquired corpus digest {}; refusing to replay a \
             different corpus",
            self.corpus, self.planned, self.actual
        )
    }
}

impl std::error::Error for RecordedCorpusDigestMismatch {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::recorded_agent::agent_recording::hermes::HermesSourceDigest;

    fn corpus(sources: &[(&str, &str)], exo: Option<&str>) -> ValidatedHermesReplayCorpus {
        ValidatedHermesReplayCorpus {
            calls: Vec::new(),
            source_format: "hermes-v2026.5.16-trace".into(),
            exo_manifest_digest: exo.map(str::to_owned),
            source_digests: sources
                .iter()
                .map(|(name, digest)| HermesSourceDigest {
                    source_name: (*name).to_owned(),
                    blake3: (*digest).to_owned(),
                })
                .collect(),
        }
    }

    #[test]
    fn digest_is_a_pure_function_of_the_acquired_source_facts() {
        let first = RecordedCorpusDigest::of_hermes_corpus(&corpus(&[("a.json", "11")], None));
        let second = RecordedCorpusDigest::of_hermes_corpus(&corpus(&[("a.json", "11")], None));
        assert_eq!(first, second);
        assert_eq!(first.to_string(), second.to_string());
    }

    #[test]
    fn every_source_fact_moves_the_digest() {
        let base = RecordedCorpusDigest::of_hermes_corpus(&corpus(&[("a.json", "11")], None));
        for changed in [
            corpus(&[("a.json", "12")], None),
            corpus(&[("b.json", "11")], None),
            corpus(&[("a.json", "11")], Some("11")),
            corpus(&[("a.json", "11"), ("b.json", "22")], None),
            // Length prefixes keep a name/digest boundary shift distinct.
            corpus(&[("a.json1", "1")], None),
        ] {
            assert_ne!(RecordedCorpusDigest::of_hermes_corpus(&changed), base);
        }
        let mut format = corpus(&[("a.json", "11")], None);
        format.source_format = "EXO-hermes-sanity-checks-conversion-1.0".into();
        assert_ne!(RecordedCorpusDigest::of_hermes_corpus(&format), base);
    }

    #[test]
    fn hex_round_trips_and_rejects_malformed_text() {
        let digest = RecordedCorpusDigest::of_hermes_corpus(&corpus(&[("a.json", "11")], None));
        let text = digest.to_string();
        assert_eq!(text.len(), 64);
        assert_eq!(text.parse::<RecordedCorpusDigest>(), Ok(digest));
        let encoded = serde_json::to_string(&digest).unwrap();
        assert_eq!(encoded, format!("\"{text}\""));
        assert_eq!(
            serde_json::from_str::<RecordedCorpusDigest>(&encoded).unwrap(),
            digest
        );
        for bad in ["", "00", &text.to_uppercase(), &format!("{}g", &text[..63])] {
            assert!(bad.parse::<RecordedCorpusDigest>().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn mismatch_names_the_corpus_and_both_digests_only() {
        let planned = RecordedCorpusDigest::from_bytes([1; 32]);
        let actual = RecordedCorpusDigest::from_bytes([2; 32]);
        assert!(planned.verify(planned, "hermes:/corpus").is_ok());
        let error = planned
            .verify(actual, "hermes:/corpus")
            .expect_err("a different acquisition refuses")
            .to_string();
        assert!(error.contains("hermes:/corpus"), "{error}");
        assert!(error.contains(&planned.to_string()), "{error}");
        assert!(error.contains(&actual.to_string()), "{error}");
        assert!(error.contains("refusing"), "{error}");
    }
}
