// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The run-identity options a `generated_agent` run may author: the salt
//! policy for block labels past the shared prefix, and the execution nonce.
//!
//! This module is their one grammar. The CLI flags (`--agent-salt`,
//! `--agent-execution-nonce`) validate with it before a run starts, and the
//! graph-source adapter parses with it when it loads, so a value the CLI
//! accepts is never refused later by the adapter, or the reverse.

use uuid::Uuid;

use crate::graph::generated_agent::error::{Error, Result};

/// The salt policy for block labels past the shared prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaltMode {
    /// Derive the salt from the execution nonce, as the oracle does from its run ID.
    Run,
    /// Send unsalted labels.
    None,
    /// Replay a recorded salt.
    Fixed(u64),
}

impl SaltMode {
    /// Parses the `salt` option; absent means [`SaltMode::Run`].
    ///
    /// The grammar is `run`, `none`, or `fixed:` followed by ASCII decimal
    /// digits that fit a `u64`. `u64::from_str` alone would accept a leading
    /// `+`; a recorded salt is plain digits, so the digits are checked first.
    pub fn parse(value: Option<&str>) -> Result<Self> {
        let field = |message: String| Error::Field {
            field: "salt".to_owned(),
            message,
        };
        match value.unwrap_or("run") {
            "run" => Ok(Self::Run),
            "none" => Ok(Self::None),
            other => {
                let digits = other.strip_prefix("fixed:").ok_or_else(|| {
                    field(format!(
                        "must be `run`, `none` or `fixed:<u64>`, got {other:?}"
                    ))
                })?;
                if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
                    return Err(field(format!(
                        "{other:?} must be fixed:<u64> with ASCII decimal digits"
                    )));
                }
                digits
                    .parse()
                    .map(Self::Fixed)
                    .map_err(|_| field(format!("{other:?} does not fit in a u64")))
            }
        }
    }

    /// The salt this policy XORs into block labels for a run with `nonce`.
    ///
    /// `run` takes the nonce's high 64 bits (big-endian), as the oracle does
    /// from its run UUID.
    #[must_use]
    pub fn salt(self, nonce: Uuid) -> u64 {
        match self {
            Self::Run => nonce.as_u64_pair().0,
            Self::None => 0,
            Self::Fixed(value) => value,
        }
    }
}

/// Parses an `execution_nonce`: any spelling [`Uuid::parse_str`] accepts.
///
/// The returned UUID is the run identity; every value derived from it — the
/// `run` salt, the harness headers' run identity and session ids, and the
/// nonce the plan context records — uses [`canonical_execution_nonce`], never
/// the authored text. An uppercase, braced, `urn:uuid:` or unhyphenated copy
/// of a minted nonce therefore replays the same identity as the original.
pub fn parse_execution_nonce(value: &str) -> Result<Uuid> {
    Uuid::parse_str(value).map_err(|error| Error::Field {
        field: "execution_nonce".to_owned(),
        message: format!("{value:?} is not a UUID: {error}"),
    })
}

/// The one spelling identity is derived from: lowercase hyphenated, the form
/// the native parent mints.
#[must_use]
pub fn canonical_execution_nonce(nonce: Uuid) -> String {
    nonce.hyphenated().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn salt_modes_parse_including_a_fixed_salt() {
        assert_eq!(SaltMode::parse(None).unwrap(), SaltMode::Run);
        assert_eq!(SaltMode::parse(Some("run")).unwrap(), SaltMode::Run);
        assert_eq!(SaltMode::parse(Some("none")).unwrap(), SaltMode::None);
        assert_eq!(
            SaltMode::parse(Some("fixed:7")).unwrap(),
            SaltMode::Fixed(7)
        );
        assert_eq!(
            SaltMode::parse(Some("fixed:18446744073709551615")).unwrap(),
            SaltMode::Fixed(u64::MAX)
        );
        for (bad, needle) in [
            ("other", "must be `run`, `none` or `fixed:<u64>`"),
            ("fixed:", "with ASCII decimal digits"),
            ("fixed:+7", "with ASCII decimal digits"),
            ("fixed:-1", "with ASCII decimal digits"),
            ("fixed: 1", "with ASCII decimal digits"),
            ("fixed:0x7", "with ASCII decimal digits"),
            ("fixed:18446744073709551616", "does not fit in a u64"),
        ] {
            let error = SaltMode::parse(Some(bad)).unwrap_err().to_string();
            assert!(error.contains(needle), "{bad}: {error}");
            assert!(error.contains("`salt`"), "{bad}: {error}");
        }
    }

    #[test]
    fn run_salt_is_the_high_64_bits_of_the_execution_nonce() {
        let nonce = Uuid::parse_str("01234567-89ab-cdef-fedc-ba9876543210").unwrap();
        assert_eq!(SaltMode::Run.salt(nonce), 0x0123_4567_89ab_cdef);
        assert_eq!(SaltMode::Run.salt(Uuid::nil()), 0);
        assert_eq!(SaltMode::None.salt(nonce), 0);
        assert_eq!(SaltMode::Fixed(7).salt(nonce), 7);
    }

    #[test]
    fn an_execution_nonce_must_be_a_uuid() {
        let nonce = "01234567-89ab-cdef-fedc-ba9876543210";
        assert_eq!(
            parse_execution_nonce(nonce).unwrap(),
            Uuid::parse_str(nonce).unwrap()
        );
        for bad in [
            "",
            "not-a-uuid",
            "01234567-89ab-cdef-fedc-ba987654321",
            " 01234567-89ab-cdef-fedc-ba9876543210",
        ] {
            let error = parse_execution_nonce(bad).unwrap_err().to_string();
            assert!(error.contains("is not a UUID"), "{bad}: {error}");
            assert!(error.contains("`execution_nonce`"), "{bad}: {error}");
        }
    }

    #[test]
    fn every_spelling_of_a_nonce_canonicalizes_to_the_minted_form() {
        let minted = "01234567-89ab-cdef-fedc-ba9876543210";
        for spelling in [
            minted,
            "01234567-89AB-CDEF-FEDC-BA9876543210",
            "{01234567-89ab-cdef-fedc-ba9876543210}",
            "urn:uuid:01234567-89ab-cdef-fedc-ba9876543210",
            "0123456789abcdeffedcba9876543210",
            "0123456789ABCDEFFEDCBA9876543210",
        ] {
            let parsed = parse_execution_nonce(spelling).unwrap();
            assert_eq!(canonical_execution_nonce(parsed), minted, "{spelling}");
            assert_eq!(
                SaltMode::Run.salt(parsed),
                0x0123_4567_89ab_cdef,
                "{spelling}"
            );
        }
        assert_eq!(
            canonical_execution_nonce(Uuid::nil()),
            "00000000-0000-0000-0000-000000000000"
        );
    }
}
