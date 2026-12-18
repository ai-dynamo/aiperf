// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `agent-loadgen` external-compatibility RNG derivation.
//!
//! The `agent-loadgen` oracle derives every deterministic stream as
//! `StdRng::from_seed(SHA-256("agent-loadgen/rng/v1" ‖ seed_le ‖ stream))` and
//! samples through `rand` / `rand_distr`. AIPerf reproduces that derivation
//! verbatim so a generated agent workload plans the same trees, arrivals and
//! content as the oracle for the same profile seed.
//!
//! This is a second external-compatibility backend beside the
//! Python-compatible one in [`crate::rng::compat`], and it is deliberately not an
//! [`crate::rng::RngRoot`] derivation: the oracle's root is the profile `seed`
//! itself, not a run-root seed hashed together with a namespace constant. See
//! [`agent_loadgen_v1`] for the stream-name contract and the drift guard.

use rand::SeedableRng;
use rand::rngs::StdRng;
use sha2::{Digest, Sha256};

use crate::rng::namespace::AGENT_LOADGEN_V1;

/// Derive one `agent-loadgen` oracle random stream.
///
/// Returns `StdRng::from_seed(SHA-256("agent-loadgen/rng/v1" ‖ seed_le ‖
/// stream))`, byte-for-byte the oracle's `stream_rng`. `seed` is the profile's
/// `seed` and is the root of this derivation. It is NOT a run-root derivation:
/// no [`crate::rng::RngRoot`] and no per-stream namespace constant is mixed in
/// beyond the family tag [`AGENT_LOADGEN_V1`].
///
/// # Stream names are an external contract
///
/// `stream` is built at run time by the caller. That is an explicit, recorded
/// exemption from this crate's one-constant-per-stream rule documented in
/// [`crate::rng::namespace`]: the oracle fixes the names, so they cannot be renamed
/// or routed through a namespace constant without breaking parity. The names
/// are `"shared"`, `"tree:{index}"`, `"arrivals"`, and `"content"`.
///
pub fn agent_loadgen_v1(seed: u64, stream: &str) -> StdRng {
    let mut digest = Sha256::new();
    digest.update(AGENT_LOADGEN_V1.as_bytes());
    digest.update(seed.to_le_bytes());
    digest.update(stream.as_bytes());
    StdRng::from_seed(digest.finalize().into())
}

#[cfg(test)]
mod tests {
    use rand::RngCore;

    use super::*;

    fn draws(seed: u64, stream: &str, count: usize) -> Vec<String> {
        let mut rng = agent_loadgen_v1(seed, stream);
        (0..count).map(|_| rng.next_u64().to_string()).collect()
    }

    #[test]
    fn derivation_matches_the_oracle_tag_and_little_endian_seed() {
        // The derivation is the family tag, then the seed's little-endian
        // bytes, then the stream name — no separator, no namespace constant.
        assert_eq!(AGENT_LOADGEN_V1, "agent-loadgen/rng/v1");
        let expected: [u8; 32] = {
            let mut digest = Sha256::new();
            digest.update(b"agent-loadgen/rng/v1");
            digest.update(42_u64.to_le_bytes());
            digest.update(b"shared");
            digest.finalize().into()
        };
        let mut expected_rng = StdRng::from_seed(expected);
        let mut actual = agent_loadgen_v1(42, "shared");
        for _ in 0..16 {
            assert_eq!(actual.next_u64(), expected_rng.next_u64());
        }
    }

    #[test]
    fn streams_and_seeds_are_isolated() {
        let seed = 42;
        let shared = draws(seed, "shared", 8);
        assert_eq!(shared, draws(seed, "shared", 8));
        assert_ne!(shared, draws(seed, "tree:0", 8));
        assert_ne!(shared, draws(seed, "arrivals", 8));
        assert_ne!(shared, draws(seed, "content", 8));
        assert_ne!(shared, draws(seed + 1, "shared", 8));
        assert_ne!(draws(seed, "tree:0", 8), draws(seed, "tree:1", 8));
        assert_ne!(draws(seed, "", 8), draws(seed, "shared", 8));
    }
}
