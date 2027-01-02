// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Operating-system CSPRNG bytes for fresh incarnations, secrets,
//! capabilities and ownership labels.
//!
//! Every other generator in this crate is a PRNG stream, seeded from a root
//! or, without one, from entropy. This module has no seed and is not an
//! [`RngRoot`](crate::rng::RngRoot) derivation: [`bytes`] and [`hex`] read the OS
//! CSPRNG directly through [`OsEntropy`], never a seeded, derived or
//! thread-local generator, so every returned bit is unpredictable. A failed
//! read is an [`OsEntropyError`] and returns no bytes: there is no weaker
//! fallback and no partially filled output.
//!
//! [`EntropySource`] is the seam for a caller that must prove its failure
//! handling or its mint-before-effect ordering: it mints through
//! [`bytes_from`] or [`hex_from`] and takes the source as a parameter, which
//! production fills with [`OsEntropy`]. The trait is deliberately not
//! `rand::TryRngCore`: that trait is implemented for every infallible
//! `RngCore`, so a seeded or derived generator would type-check wherever OS
//! entropy is required. Only explicit [`EntropySource`] implementations
//! qualify.
//!
//! Reproducible emitted identities stay derived from seeded coordinates;
//! fresh incarnations, secrets, capabilities and ownership labels use OS
//! entropy.

use std::fmt::Display;

use rand::TryRngCore as _;

/// The OS CSPRNG, or another [`EntropySource`], could not supply bytes.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("the OS CSPRNG could not supply entropy: {0}")]
pub struct OsEntropyError(String);

/// A source of unpredictable bytes for fresh incarnations, secrets,
/// capabilities and ownership labels.
///
/// [`OsEntropy`] is the production source. Another implementation exists only
/// to test a caller, for example a source that fails or that records when it
/// was asked.
pub trait EntropySource {
    /// Why the source could not fill a buffer.
    type Error: Display;

    /// Fill all of `dest`, or fail. A failed fill may already have written
    /// part of `dest`; [`bytes_from`] and [`hex_from`] discard it.
    fn fill(&mut self, dest: &mut [u8]) -> Result<(), Self::Error>;
}

/// The operating system's CSPRNG, read through [`rand::rngs::OsRng`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OsEntropy;

impl EntropySource for OsEntropy {
    type Error = rand::rand_core::OsError;

    fn fill(&mut self, dest: &mut [u8]) -> Result<(), Self::Error> {
        rand::rngs::OsRng.try_fill_bytes(dest)
    }
}

/// `N` bytes from the OS CSPRNG, such as a 32-byte key.
pub fn bytes<const N: usize>() -> Result<[u8; N], OsEntropyError> {
    bytes_from::<N>(&mut OsEntropy)
}

/// `N` bytes from `source`.
///
/// A failed fill is an [`OsEntropyError`] and returns no bytes, so a
/// partially written buffer never escapes and nothing is consulted in its
/// place.
pub fn bytes_from<const N: usize>(
    source: &mut impl EntropySource,
) -> Result<[u8; N], OsEntropyError> {
    let mut bytes = [0; N];
    source
        .fill(&mut bytes)
        .map_err(|error| OsEntropyError(error.to_string()))?;
    Ok(bytes)
}

/// `N` OS CSPRNG bytes as `2 * N` lowercase hexadecimal characters.
///
/// The alphabet is inert inside shell single quotes and `printf` formats,
/// contains no `:` or NUL delimiter, and is valid in Docker names and labels.
pub fn hex<const N: usize>() -> Result<String, OsEntropyError> {
    hex_from::<N>(&mut OsEntropy)
}

/// [`hex`] over `source`, failing exactly like [`bytes_from`]: an error and
/// no partial token.
pub fn hex_from<const N: usize>(source: &mut impl EntropySource) -> Result<String, OsEntropyError> {
    Ok(crate::digest::lower_hex(&bytes_from::<N>(source)?))
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    /// Each bit must take both values across the samples. A fixed,
    /// structured or unfilled bit (a version nibble, a zero tail) fails;
    /// uniform samples miss one with probability `bits * 2^(1 - samples)`.
    fn assert_every_bit_varies(samples: &[Vec<u8>]) {
        let bits = samples[0].len() * 8;
        for bit in 0..bits {
            let ones = samples
                .iter()
                .filter(|sample| (sample[bit / 8] >> (bit % 8)) & 1 == 1)
                .count();
            assert!(
                0 < ones && ones < samples.len(),
                "bit {bit} is constant across {} samples",
                samples.len()
            );
        }
    }

    #[test]
    fn bytes_fill_every_bit_of_a_32_byte_key_and_never_repeat() {
        // 48 keys of 256 bits: a uniform source fails with probability 2^-39.
        let keys = (0..48)
            .map(|_| bytes::<32>().expect("the OS CSPRNG supplies a key"))
            .collect::<Vec<_>>();
        assert_eq!(
            keys.iter().collect::<HashSet<_>>().len(),
            keys.len(),
            "a key repeated"
        );
        assert_every_bit_varies(&keys.iter().map(|key| key.to_vec()).collect::<Vec<_>>());
    }

    #[test]
    fn hex_tokens_are_lowercase_two_digits_per_byte_and_carry_every_bit() {
        // 48 tokens of 128 bits: a uniform source fails with probability 2^-40.
        let tokens = (0..48)
            .map(|_| hex::<16>().expect("the OS CSPRNG supplies a token"))
            .collect::<Vec<_>>();
        assert_eq!(
            tokens.iter().collect::<HashSet<_>>().len(),
            tokens.len(),
            "a token repeated"
        );
        let decoded = tokens
            .iter()
            .map(|token| {
                assert!(
                    token.len() == 32
                        && token
                            .bytes()
                            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')),
                    "not 32 lowercase hex digits: {token:?}"
                );
                u128::from_str_radix(token, 16)
                    .expect("hex digits decode")
                    .to_be_bytes()
                    .to_vec()
            })
            .collect::<Vec<_>>();
        assert_every_bit_varies(&decoded);
    }

    #[test]
    fn lower_hex_spells_each_byte_as_two_digits_most_significant_first() {
        assert_eq!(crate::digest::lower_hex(&[]), "");
        assert_eq!(
            crate::digest::lower_hex(&[0x00, 0x0f, 0xa5, 0xf0, 0xff]),
            "000fa5f0ff"
        );
    }

    /// Writes half of every buffer it is asked to fill, then fails.
    #[derive(Default)]
    struct PartialThenFail {
        fills: usize,
    }

    impl EntropySource for PartialThenFail {
        type Error = &'static str;

        fn fill(&mut self, dest: &mut [u8]) -> Result<(), Self::Error> {
            self.fills += 1;
            let half = dest.len() / 2;
            dest[..half].fill(0xa5);
            Err("injected entropy failure")
        }
    }

    /// Fills byte `i` with `0xf0 | i`.
    struct Indexed;

    impl EntropySource for Indexed {
        type Error = std::convert::Infallible;

        fn fill(&mut self, dest: &mut [u8]) -> Result<(), Self::Error> {
            for (index, byte) in dest.iter_mut().enumerate() {
                *byte = 0xf0 | index as u8;
            }
            Ok(())
        }
    }

    #[test]
    fn a_failed_fill_is_an_error_with_no_partial_output_or_fallback() {
        // The source writes half its buffer and then fails. The caller must get
        // the error: never the half-written buffer, its hex spelling, or bytes
        // from a second source consulted in its place.
        let mut source = PartialThenFail::default();
        let expected = OsEntropyError("injected entropy failure".to_owned());
        assert_eq!(bytes_from::<32>(&mut source), Err(expected.clone()));
        assert_eq!(hex_from::<16>(&mut source), Err(expected));
        assert_eq!(source.fills, 2, "each mint asks its source exactly once");
        assert_eq!(
            OsEntropyError("injected entropy failure".to_owned()).to_string(),
            "the OS CSPRNG could not supply entropy: injected entropy failure"
        );
    }

    #[test]
    fn a_successful_fill_is_returned_whole_and_spelled_as_lowercase_hex() {
        assert_eq!(bytes_from::<4>(&mut Indexed), Ok([0xf0, 0xf1, 0xf2, 0xf3]));
        assert_eq!(hex_from::<4>(&mut Indexed).as_deref(), Ok("f0f1f2f3"));
    }

    #[test]
    fn the_os_source_mints_whole_unpredictable_values() {
        // The production source through the generic mints: full-width values,
        // never repeated across draws.
        let mut source = OsEntropy;
        let first = bytes_from::<32>(&mut source).expect("the OS CSPRNG supplies a key");
        let second = bytes_from::<32>(&mut source).expect("the OS CSPRNG supplies a key");
        assert_ne!(first, second);
        let token = hex_from::<16>(&mut source).expect("the OS CSPRNG supplies a token");
        assert_eq!(token.len(), 32, "{token}");
    }
}
