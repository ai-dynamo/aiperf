// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compact token-only prompt preparation and deterministic trace expansion.

use std::{collections::BTreeMap, num::NonZeroU32, sync::Arc};

use crate::hosted::{EmbedError, PromptIdentity, PromptProgram, PromptProvenance, PromptSource};

#[derive(Clone)]
pub enum PreparedPrompt {
    Tokens {
        ids: Arc<[u32]>,
        provenance: PromptProvenance,
    },
    Trace {
        namespace: Arc<str>,
        hashes: Arc<[i64]>,
        block_tokens: NonZeroU32,
        input_tokens: u32,
        format: String,
    },
}

impl PreparedPrompt {
    pub fn expand(&self) -> PromptProgram {
        match self {
            Self::Tokens { ids, provenance } => PromptProgram {
                ids: ids.clone(),
                provenance: provenance.clone(),
            },
            Self::Trace {
                namespace,
                hashes,
                block_tokens,
                input_tokens,
                format,
            } => {
                let mut ids = Vec::with_capacity(*input_tokens as usize);
                for hash in hashes.iter() {
                    let remaining = *input_tokens as usize - ids.len();
                    ids.extend(block(
                        namespace,
                        *hash,
                        remaining.min(block_tokens.get() as usize),
                    ));
                }
                // Every expanded block is authored trace identity, so the
                // authored prefix is the whole prompt. `ids` never exceeds the
                // `u32` input length it was budgeted against.
                let authored_prefix_tokens = ids.len() as u32;
                PromptProgram {
                    ids: ids.into(),
                    provenance: PromptProvenance {
                        identity: PromptIdentity::Authored,
                        authored_prefix_tokens,
                        source: PromptSource::TraceHashIds {
                            format: format.clone(),
                            block_tokens: *block_tokens,
                        },
                    },
                }
            }
        }
    }
}

pub fn block(namespace: &str, hash: i64, count: usize) -> Vec<u32> {
    let mut reader = block_reader(namespace, hash);
    (0..count)
        .map(|_| {
            let mut bytes = [0; 4];
            reader.fill(&mut bytes);
            u32::from_le_bytes(bytes)
        })
        .collect()
}

pub fn block_reader(namespace: &str, hash: i64) -> blake3::OutputReader {
    let mut hasher = blake3::Hasher::new_derive_key("aiperf.embed.trace-token-ids.v1");
    hasher.update(&(namespace.len() as u64).to_le_bytes());
    hasher.update(namespace.as_bytes());
    hasher.update(&hash.to_le_bytes());
    hasher.finalize_xof()
}

// Lengths are ascending. Read each token once rather than expanding the whole
// block separately for every observed truncation length.
pub fn visit_prefixes(
    namespace: &str,
    hash: i64,
    lengths: impl IntoIterator<Item = usize>,
    mut visit: impl FnMut(usize, [u8; 32]) -> Result<(), EmbedError>,
) -> Result<(), EmbedError> {
    let mut reader = block_reader(namespace, hash);
    let mut digest = blake3::Hasher::new();
    let mut consumed = 0;
    for length in lengths {
        for _ in consumed..length {
            let mut bytes = [0; 4];
            reader.fill(&mut bytes);
            digest.update(&bytes);
        }
        consumed = length;
        visit(length, *digest.finalize().as_bytes())?;
    }
    Ok(())
}

#[derive(Default)]
pub struct TraceIdentities {
    pub namespaces: BTreeMap<Arc<str>, BTreeMap<i64, usize>>,
}

impl TraceIdentities {
    pub fn register(&mut self, prompt: &PreparedPrompt) -> Result<(), EmbedError> {
        if let PreparedPrompt::Trace {
            namespace,
            hashes,
            block_tokens,
            input_tokens,
            ..
        } = prompt
        {
            let width = block_tokens.get() as usize;
            if hashes.len() != (*input_tokens as usize).div_ceil(width) {
                return Err(invalid(
                    "trace hash count does not cover the authored input length",
                ));
            }
            let ids = self.namespaces.entry(namespace.clone()).or_default();
            for (index, hash) in hashes.iter().enumerate() {
                let used = width.min(*input_tokens as usize - index * width);
                ids.entry(*hash)
                    .and_modify(|length| *length = (*length).min(used))
                    .or_insert(used);
            }
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<(), EmbedError> {
        for (namespace, hashes) in &self.namespaces {
            let collision = |a, b, length| {
                invalid(&format!(
                    "distinct trace hash identities {a} and {b} in namespace {namespace:?} collide after {length}-token projection or last-block truncation"
                ))
            };
            let mut seen = BTreeMap::<usize, BTreeMap<[u8; 32], i64>>::new();
            // Each bucket contains only identities actually observed at its
            // length. This detects equal-length collisions without shortening
            // unrelated full-width identities to a third identity's tail.
            for (&hash, &length) in hashes {
                visit_prefixes(namespace, hash, [length], |length, digest| {
                    if let Some(previous) = seen.entry(length).or_default().insert(digest, hash) {
                        return Err(collision(previous, hash, length));
                    }
                    Ok(())
                })?;
            }
            // A longer identity is compared only to identities whose observed
            // length is shorter: every pair is checked at min(L_x, L_y).
            for (&hash, &length) in hashes {
                visit_prefixes(
                    namespace,
                    hash,
                    seen.range(..length).map(|(&length, _)| length),
                    |length, digest| {
                        if let Some(previous) = seen[&length].get(&digest) {
                            return Err(collision(*previous, hash, length));
                        }
                        Ok(())
                    },
                )?;
            }
        }
        Ok(())
    }
}

pub fn invalid(message: &str) -> EmbedError {
    EmbedError::Lowering(Box::new(std::io::Error::other(message.to_owned())))
}

#[cfg(test)]
#[path = "prompt_tests.rs"]
mod tests;
