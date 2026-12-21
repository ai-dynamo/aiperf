// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hash-ID-scoped RNG for order-independent parallel trace synthesis.
//!
//! Semantics: a
//! base seed is preserved without consuming state when present, seed `0` is legal,
//! and each `(trace_id, hash_id)` pair deterministically reseeds the inner
//! generator so worker scheduling cannot perturb generated content.

use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use crate::rng::compat::python_mt::PythonMt19937;
use crate::rng::compat::python_random::{PythonRandomGenerator, derive_child_seed_parts};
use crate::rng::derive::derive_seed_parts;
use crate::rng::error::{Result, RngError};
use crate::rng::generator::RustRandomGenerator;
use crate::rng::random_generator::RuntimeRandomGenerator;

/// Random generator that reseeds per `(trace_id, hash_id)` scope.
#[derive(Clone, Debug)]
pub struct HashIdRandomGenerator {
    base_seed: u64,
    trace_id: String,
    generator: RustRandomGenerator,
}

impl HashIdRandomGenerator {
    /// Build a hash-id generator from a base generator.
    ///
    /// If `base` has a deterministic seed, that seed is read without consuming RNG
    /// state, including `Some(0)`. If `base` is seedless, this consumes one `u64`
    /// fallback seed and makes the hash-id generator deterministic from there.
    pub fn from_base(base: &mut RustRandomGenerator) -> Self {
        let base_seed = base.seed().unwrap_or_else(|| base.random_u64());
        Self {
            base_seed,
            trace_id: String::new(),
            generator: RustRandomGenerator::from_seed(Some(base_seed)),
        }
    }

    /// Return the base seed used in hash-id derivation.
    pub const fn base_seed(&self) -> u64 {
        self.base_seed
    }

    /// Set the instance trace scope used when `reseed_for_hash_id` gets no override.
    pub fn set_trace_id(&mut self, trace_id: impl Into<String>) {
        self.trace_id = trace_id.into();
    }

    /// Return the current instance trace scope.
    pub fn trace_id(&self) -> &str {
        &self.trace_id
    }

    /// Reseed the inner generator for `hash_id` in the selected trace scope.
    ///
    /// `trace_id_override` applies only to this call and does not mutate the
    /// instance scope. `None` uses the scope set by [`Self::set_trace_id`]; the
    /// default empty string is the global namespace used by content-global paths.
    pub fn reseed_for_hash_id(&mut self, hash_id: i64, trace_id_override: Option<&str>) {
        let scope = trace_id_override.unwrap_or(&self.trace_id);
        let seed = rust_hash_id_seed(self.base_seed, scope, hash_id);
        self.generator.reseed(seed);
    }

    /// Borrow the inner generator.
    pub const fn generator(&self) -> &RustRandomGenerator {
        &self.generator
    }

    /// Mutably borrow the inner generator.
    #[cfg(any(test, feature = "test-util"))]
    pub fn generator_mut(&mut self) -> &mut RustRandomGenerator {
        &mut self.generator
    }
}

impl Deref for HashIdRandomGenerator {
    type Target = RustRandomGenerator;

    fn deref(&self) -> &Self::Target {
        &self.generator
    }
}

impl DerefMut for HashIdRandomGenerator {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.generator
    }
}

/// A composable per-`(trace scope, hash id)` reseeding RNG source.
///
/// Every draw after [`Self::reseed_for_hash_id`] depends only on the base seed,
/// the trace scope and the hash id, so hash-addressed content is independent of
/// the order in which hash ids are visited. Each RNG backend supplies its own
/// source through [`crate::rng::ConfiguredRandomGenerator::hash_id_source`].
pub trait HashIdSource: Send {
    /// Scope subsequent reseeds to one trace source.
    fn set_trace_id(&mut self, trace_id: &str);

    /// Reseed the stream for `hash_id` in the current trace scope.
    fn reseed_for_hash_id(&mut self, hash_id: i64);

    /// Uniform integer in `[0, stop)` from the reseeded stream.
    fn randrange(&mut self, stop: u64) -> Result<u64>;

    /// Snapshot the base seed, current trace scope and backend as an immutable
    /// plan. Performs no draws and no seed derivation; the plan never touches
    /// this source's stream.
    fn seed_plan(&self) -> HashIdSeedPlan;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HashIdBackend {
    Rust,
    Python,
}

/// Immutable, thread-shareable snapshot of a [`HashIdSource`]'s seed identity.
///
/// [`Self::randrange_for_hash_id`] equals `reseed_for_hash_id(hash_id)` followed
/// by `randrange(stop)` on the source the plan came from. Seed derivation and
/// generator initialization run in the caller, purely, so many threads can use
/// one plan concurrently without mutating the original stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HashIdSeedPlan {
    backend: HashIdBackend,
    base_seed: u64,
    trace_id: Arc<str>,
}

impl HashIdSeedPlan {
    /// Base seed used in hash-id derivation.
    pub const fn base_seed(&self) -> u64 {
        self.base_seed
    }

    /// Trace scope captured when the plan was taken.
    pub fn trace_id(&self) -> &str {
        &self.trace_id
    }

    /// First `randrange(stop)` draw of the stream reseeded for `hash_id`.
    pub fn randrange_for_hash_id(&self, hash_id: i64, stop: u64) -> Result<u64> {
        match self.backend {
            HashIdBackend::Rust => {
                let seed = rust_hash_id_seed(self.base_seed, &self.trace_id, hash_id);
                RustRandomGenerator::from_seed(Some(seed)).randrange_u64(0, stop)
            }
            HashIdBackend::Python => {
                if stop == 0 {
                    return Err(RngError::EmptyRange { what: "randrange" });
                }
                let seed = python_hash_id_seed(self.base_seed, &self.trace_id, i128::from(hash_id));
                Ok(PythonMt19937::from_u64_seed(seed).randbelow(stop))
            }
        }
    }

    /// Wide-hash sibling of [`Self::randrange_for_hash_id`] for AgentX's `i128`
    /// hash identities: the same pure derivation and first draw, with the full
    /// hash id rendered into the key (the narrow method's `i64` widens
    /// identically for in-range values).
    pub fn randrange_for_hash_id_wide(&self, hash_id: i128, stop: u64) -> Result<u64> {
        match self.backend {
            HashIdBackend::Rust => {
                let seed = rust_hash_id_seed_wide(self.base_seed, &self.trace_id, hash_id);
                RustRandomGenerator::from_seed(Some(seed)).randrange_u64(0, stop)
            }
            HashIdBackend::Python => {
                if stop == 0 {
                    return Err(RngError::EmptyRange { what: "randrange" });
                }
                let seed = python_hash_id_seed(self.base_seed, &self.trace_id, hash_id);
                Ok(PythonMt19937::from_u64_seed(seed).randbelow(stop))
            }
        }
    }
}

/// Seed for the Rust backend's `(base_seed, scope, hash_id)` stream.
fn rust_hash_id_seed(base_seed: u64, scope: &str, hash_id: i64) -> u64 {
    let mut seed_buf = itoa::Buffer::new();
    let mut hash_buf = itoa::Buffer::new();
    derive_seed_parts(&[
        seed_buf.format(base_seed).as_bytes(),
        b":",
        scope.as_bytes(),
        b":",
        hash_buf.format(hash_id).as_bytes(),
    ])
}

/// Wide-hash sibling of [`rust_hash_id_seed`]: the same colon-joined decimal
/// key, with the hash rendered by `itoa` (identical decimal text to `Display`,
/// `-` included, including for full-width `i128` values).
fn rust_hash_id_seed_wide(base_seed: u64, scope: &str, hash_id: i128) -> u64 {
    let mut seed_buf = itoa::Buffer::new();
    let mut hash_buf = itoa::Buffer::new();
    derive_seed_parts(&[
        seed_buf.format(base_seed).as_bytes(),
        b":",
        scope.as_bytes(),
        b":",
        hash_buf.format(hash_id).as_bytes(),
    ])
}

/// Seed for the Python backend's `(base_seed, scope, hash_id)` stream.
///
/// The same SHA-256 input as
/// `PythonRandomGenerator::derive_child_seed(base_seed,
/// &format!("{scope}:{hash_id}"))`, streamed straight into the hasher so the
/// per-`(trace, hash id)` reseed path allocates no key string at all.
fn python_hash_id_seed(base_seed: u64, scope: &str, hash_id: i128) -> u64 {
    let mut seed_buf = itoa::Buffer::new();
    let mut hash_buf = itoa::Buffer::new();
    derive_child_seed_parts(&[
        seed_buf.format(base_seed).as_bytes(),
        b":",
        scope.as_bytes(),
        b":",
        hash_buf.format(hash_id).as_bytes(),
    ])
}

impl HashIdSource for HashIdRandomGenerator {
    fn set_trace_id(&mut self, trace_id: &str) {
        Self::set_trace_id(self, trace_id);
    }

    fn reseed_for_hash_id(&mut self, hash_id: i64) {
        Self::reseed_for_hash_id(self, hash_id, None);
    }

    fn randrange(&mut self, stop: u64) -> Result<u64> {
        self.generator.randrange_u64(0, stop)
    }

    fn seed_plan(&self) -> HashIdSeedPlan {
        HashIdSeedPlan {
            backend: HashIdBackend::Rust,
            base_seed: self.base_seed,
            trace_id: Arc::from(self.trace_id.as_str()),
        }
    }
}

/// Python-compatible per-`(trace_id, hash_id)` reseeding generator.
///
/// Mirrors the oracle's `HashIdRandomGenerator` (pinned ai-dynamo/aiperf @ 62510dc2b): the base seed
/// is the derived corpus stream's seed, and each reseed replaces the CPython
/// Mersenne Twister with `random.seed(int.from_bytes(sha256(
/// f"{base_seed}:{trace_id}:{hash_id}").digest()[:8], "big"))`. Only the
/// CPython-routed scalar draws are reachable; the oracle disables numpy here.
pub struct PythonHashIdRandomGenerator {
    base_seed: u64,
    trace_id: String,
    mt: PythonMt19937,
}

impl PythonHashIdRandomGenerator {
    /// Build from an explicit base seed.
    pub fn from_base_seed(base_seed: u64) -> Self {
        Self {
            base_seed,
            trace_id: String::new(),
            mt: PythonMt19937::from_u64_seed(base_seed),
        }
    }

    /// Build from a base stream the oracle way (`HashIdRandomGenerator.
    /// from_base_rng`: `base_rng.seed or base_rng.randrange(0, 2**64)`): a
    /// nonzero seed is read without consuming state; a zero seed draws
    /// CPython's `randrange(0, 2**64)` from the base.
    pub fn from_base(base: &mut PythonRandomGenerator) -> Self {
        let seed = RuntimeRandomGenerator::seed(base)
            .filter(|seed| *seed != 0)
            .unwrap_or_else(|| base.randrange_full_u64());
        Self::from_base_seed(seed)
    }

    /// Return the base seed used in hash-id derivation.
    pub const fn base_seed(&self) -> u64 {
        self.base_seed
    }
}

impl PythonHashIdRandomGenerator {
    /// Scope subsequent hash reseeds to one trace source.
    pub fn set_trace_id(&mut self, trace_id: &str) {
        self.trace_id = trace_id.to_owned();
    }

    /// Reseed from the full signed hash identity. AgentX accepts i128 hash ids;
    /// dataset sources use the same algorithm with their narrower i64 ids.
    pub fn reseed_for_hash_id(&mut self, hash_id: i128) {
        let seed = python_hash_id_seed(self.base_seed, &self.trace_id, hash_id);
        self.mt = PythonMt19937::from_u64_seed(seed);
    }

    /// CPython `randrange(stop)` (`_randbelow`) on the reseeded stream.
    pub fn randrange(&mut self, stop: u64) -> Result<u64> {
        if stop == 0 {
            return Err(RngError::EmptyRange { what: "randrange" });
        }
        Ok(self.mt.randbelow(stop))
    }
}

impl HashIdSource for PythonHashIdRandomGenerator {
    fn set_trace_id(&mut self, trace_id: &str) {
        Self::set_trace_id(self, trace_id);
    }

    fn reseed_for_hash_id(&mut self, hash_id: i64) {
        Self::reseed_for_hash_id(self, i128::from(hash_id));
    }

    fn randrange(&mut self, stop: u64) -> Result<u64> {
        Self::randrange(self, stop)
    }

    fn seed_plan(&self) -> HashIdSeedPlan {
        HashIdSeedPlan {
            backend: HashIdBackend::Python,
            base_seed: self.base_seed,
            trace_id: Arc::from(self.trace_id.as_str()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::derive::derive_seed_u64;

    fn assert_plan_matches_source(mut source: Box<dyn HashIdSource>, scope: &str) {
        source.set_trace_id(scope);
        let plan = source.seed_plan();
        let snapshot = plan.clone();
        assert_eq!(plan.trace_id(), scope);
        for hash_id in [i64::MIN, -1, 0, 1, 7, i64::MAX] {
            for stop in [1, 2, 3, 57, 1_000_000, 1 << 40, u64::MAX] {
                source.reseed_for_hash_id(hash_id);
                let expected = source.randrange(stop).unwrap();
                assert_eq!(
                    plan.randrange_for_hash_id(hash_id, stop).unwrap(),
                    expected,
                    "scope={scope:?} hash_id={hash_id} stop={stop}"
                );
            }
        }
        assert!(plan.randrange_for_hash_id(5, 0).is_err());
        assert_eq!(plan, snapshot);
    }

    #[test]
    fn seed_plan_matches_reseed_and_randrange_for_both_backends() {
        for base_seed in [0, 1, 42, u64::MAX] {
            for scope in ["", "trace", "0123456789abcdef"] {
                assert_plan_matches_source(
                    Box::new(PythonHashIdRandomGenerator::from_base_seed(base_seed)),
                    scope,
                );
                let mut base = RustRandomGenerator::from_seed(Some(base_seed));
                assert_plan_matches_source(
                    Box::new(HashIdRandomGenerator::from_base(&mut base)),
                    scope,
                );
            }
        }
    }

    #[test]
    fn seed_plan_is_immutable_snapshot_and_draws_nothing() {
        let mut base = RustRandomGenerator::from_seed(Some(9));
        let mut fresh = RustRandomGenerator::from_seed(Some(9));
        let mut source = HashIdRandomGenerator::from_base(&mut base);
        source.set_trace_id("a");
        let plan = source.seed_plan();
        source.set_trace_id("b");
        assert_eq!(plan.trace_id(), "a");
        assert_eq!(source.seed_plan().trace_id(), "b");
        assert_ne!(plan, source.seed_plan());
        assert_eq!(base.random_u64(), fresh.random_u64());

        let mut seedless = RustRandomGenerator::from_seed(None);
        let mut expected = seedless.clone();
        let source = HashIdRandomGenerator::from_base(&mut seedless);
        let _ = source.seed_plan();
        assert_eq!(source.base_seed(), expected.random_u64());
        assert_eq!(seedless.random_u64(), expected.random_u64());

        let mut a = PythonHashIdRandomGenerator::from_base_seed(1);
        let b = PythonHashIdRandomGenerator::from_base_seed(1);
        a.set_trace_id("x");
        assert_ne!(a.seed_plan(), b.seed_plan());
        assert_ne!(
            b.seed_plan(),
            HashIdRandomGenerator::from_base(&mut RustRandomGenerator::from_seed(Some(1)))
                .seed_plan()
        );
    }

    #[test]
    fn from_base_preserves_seed_zero() {
        let mut base = RustRandomGenerator::from_seed(Some(0));
        let derived = HashIdRandomGenerator::from_base(&mut base);
        assert_eq!(derived.base_seed(), 0);
        assert_eq!(derived.generator().seed(), Some(0));
    }

    #[test]
    fn from_base_seeded_does_not_consume_base_state() {
        for seed in [0, 1, u64::MAX] {
            let mut base = RustRandomGenerator::from_seed(Some(seed));
            let mut fresh = RustRandomGenerator::from_seed(Some(seed));
            let derived = HashIdRandomGenerator::from_base(&mut base);
            assert_eq!(derived.base_seed(), seed);
            assert_eq!(base.random_u64(), fresh.random_u64());
        }
    }

    #[test]
    fn same_trace_and_hash_id_reproduce_sequences() {
        let mut base_a = RustRandomGenerator::from_seed(Some(42));
        let mut base_b = RustRandomGenerator::from_seed(Some(42));
        let mut a = HashIdRandomGenerator::from_base(&mut base_a);
        let mut b = HashIdRandomGenerator::from_base(&mut base_b);

        a.reseed_for_hash_id(7, Some("trace"));
        b.reseed_for_hash_id(7, Some("trace"));

        let seq_a: Vec<_> = (0..20)
            .map(|_| a.generator_mut().randrange(0, 1_000_000, 1).unwrap())
            .collect();
        let seq_b: Vec<_> = (0..20)
            .map(|_| b.generator_mut().randrange(0, 1_000_000, 1).unwrap())
            .collect();
        assert_eq!(seq_a, seq_b);
    }

    #[test]
    fn trace_scope_changes_hash_id_seed() {
        let mut base = RustRandomGenerator::from_seed(Some(11));
        let mut hash_rng = HashIdRandomGenerator::from_base(&mut base);

        hash_rng.set_trace_id("trace-a");
        hash_rng.reseed_for_hash_id(5, None);
        let a = hash_rng.random_u64();
        hash_rng.reseed_for_hash_id(5, Some("trace-b"));
        let b = hash_rng.random_u64();
        hash_rng.reseed_for_hash_id(5, None);
        let a_again = hash_rng.random_u64();

        assert_ne!(a, b);
        assert_eq!(a, a_again);
        assert_eq!(hash_rng.trace_id(), "trace-a");
    }

    #[test]
    fn seedless_base_draws_fallback_seed() {
        let mut base = RustRandomGenerator::from_seed(None);
        let mut expected = base.clone();
        let derived = HashIdRandomGenerator::from_base(&mut base);
        assert_eq!(derived.generator().seed(), Some(derived.base_seed()));
        assert_eq!(derived.base_seed(), expected.random_u64());
        assert_eq!(base.random_u64(), expected.random_u64());
    }

    #[test]
    fn reseed_uses_same_bytes_as_colon_joined_key() {
        let mut base = RustRandomGenerator::from_seed(Some(123));
        let mut hash_rng = HashIdRandomGenerator::from_base(&mut base);
        hash_rng.reseed_for_hash_id(-9, Some("scope"));
        assert_eq!(
            hash_rng.generator().seed(),
            Some(derive_seed_u64("123:scope:-9"))
        );
    }

    #[test]
    fn default_scope_and_extreme_hash_ids_match_colon_joined_vectors() {
        let mut base = RustRandomGenerator::from_seed(Some(u64::MAX));
        let mut hash_rng = HashIdRandomGenerator::from_base(&mut base);
        assert_eq!(hash_rng.trace_id(), "");

        for hash_id in [i64::MIN, 0, i64::MAX] {
            hash_rng.reseed_for_hash_id(hash_id, None);
            let expected = derive_seed_u64(&format!("{}::{hash_id}", u64::MAX));
            assert_eq!(hash_rng.generator().seed(), Some(expected));
        }
    }

    #[test]
    fn mutable_generator_access_deref_and_clone_preserve_state() {
        let mut base = RustRandomGenerator::from_seed(Some(8));
        let mut hash_rng = HashIdRandomGenerator::from_base(&mut base);
        hash_rng.set_trace_id(String::from("owned-scope"));
        hash_rng.reseed_for_hash_id(1, None);

        let mut cloned = hash_rng.clone();
        let inner_via_deref: &RustRandomGenerator = &hash_rng;
        assert_eq!(inner_via_deref.seed(), hash_rng.generator().seed());
        assert_eq!(hash_rng.random_u64(), cloned.random_u64());
        hash_rng.generator_mut().reseed(55);
        let via_deref = hash_rng.random_u64();
        cloned.reseed(55);
        assert_eq!(via_deref, cloned.random_u64());
        assert_eq!(hash_rng.trace_id(), "owned-scope");
    }

    #[test]
    fn reseeding_is_order_independent_across_interleaved_scopes() {
        let mut base = RustRandomGenerator::from_seed(Some(42));
        let mut rng = HashIdRandomGenerator::from_base(&mut base);
        let scopes = [("trace-a", 7), ("trace-b", -3), ("trace-a", 99)];
        let mut first = Vec::new();
        for (scope, hash_id) in scopes {
            rng.reseed_for_hash_id(hash_id, Some(scope));
            first.push([rng.random_u64(), rng.random_u64()]);
        }
        for (idx, (scope, hash_id)) in scopes.into_iter().enumerate().rev() {
            rng.reseed_for_hash_id(hash_id, Some(scope));
            assert_eq!([rng.random_u64(), rng.random_u64()], first[idx]);
        }
    }

    /// `(base_seed, trace_id, hash_id, stop, randrange(stop))`; the first two
    /// rows use the seed-42 `dataset.prompt.corpus` child seed.
    const PYTHON_HASH_ID_VECTORS: [(u64, &str, i64, u64, u64); 4] = [
        (
            10_558_974_911_300_946_294,
            "0123456789abcdef",
            30,
            1_000_000,
            703_903,
        ),
        (10_558_974_911_300_946_294, "", 0, 57, 41),
        (12_345, "f00dfeedcafe1234", -7, 1 << 40, 1_080_245_498_400),
        (1, "trace", 1001, 3, 2),
    ];

    #[test]
    fn python_reseed_matches_cpython_hash_id_vectors() {
        // Python reference sequence (generated with the pinned oracle venv, ai-dynamo/aiperf @ 62510dc2b):
        //   g = HashIdRandomGenerator(base_seed, _internal=True)
        //   g.set_trace_id(trace); g.reseed_for_hash_id(h); g.randrange(n)
        let cases: [(u64, &str, i64, u64, u64); 4] = PYTHON_HASH_ID_VECTORS;
        for (base_seed, trace, hash_id, stop, expected) in cases {
            let mut generator = PythonHashIdRandomGenerator::from_base_seed(base_seed);
            generator.set_trace_id(trace);
            generator.reseed_for_hash_id(i128::from(hash_id));
            assert_eq!(
                generator.randrange(stop).unwrap(),
                expected,
                "base={base_seed} trace={trace:?} hash_id={hash_id} stop={stop}"
            );
        }
    }

    #[test]
    fn configured_python_source_composes_from_the_corpus_stream() {
        // The configured Python backend reads the derived corpus stream's seed
        // without consuming it, then reseeds per (trace, hash id) exactly as
        // the oracle (first vector row above).
        let mut base = crate::rng::ConfiguredRandomGenerator::Python(
            crate::rng::RngRoot::new(Some(42)).derive_generator::<PythonRandomGenerator>(
                crate::rng::namespace::DATASET_PROMPT_CORPUS,
            ),
        );
        let mut source = base.hash_id_source();
        source.set_trace_id("0123456789abcdef");
        source.reseed_for_hash_id(30);
        assert_eq!(source.randrange(1_000_000).unwrap(), 703_903);
        assert!(source.randrange(0).is_err());
    }

    #[test]
    fn configured_rust_source_is_order_independent() {
        let mut base =
            crate::rng::ConfiguredRandomGenerator::Rust(RustRandomGenerator::from_seed(Some(7)));
        let mut source = base.hash_id_source();
        source.set_trace_id("scope");
        let mut draw = |hash_id| {
            source.reseed_for_hash_id(hash_id);
            source.randrange(1 << 20).unwrap()
        };
        let first = [draw(3), draw(9)];
        assert_eq!([draw(3), draw(9)], first);
        assert_eq!(draw(9), first[1]);
    }

    #[test]
    fn python_hash_id_zero_fallback_and_nonzero_base_state_match_cpython() {
        // CPython stdlib provenance (also verified against the pinned oracle @ 62510dc2b):
        //   base = random.Random(0); seed = base.randrange(2**64)
        //   seed == 7758176404715800194; base.randrange(1000) == 265
        //   child = int.from_bytes(sha256(f"{seed}:zero:7".encode()).digest()[:8], "big")
        //   hash = random.Random(child)
        //   [hash.randrange(1000) for _ in range(5)] == [927,675,659,602,430]
        //   random.Random(42).randrange(1000) == 654
        // Seed 0's first 65-bit draw is rejected; seeds 1 (rejects) and 4
        // (accepts) below pin `randrange(2**64)` itself.
        let mut base = PythonRandomGenerator::from_child_seed(0);
        let mut hash = PythonHashIdRandomGenerator::from_base(&mut base);
        assert_eq!(hash.base_seed(), 7_758_176_404_715_800_194);
        hash.set_trace_id("zero");
        hash.reseed_for_hash_id(7);
        let draws: Vec<_> = (0..5).map(|_| hash.randrange(1000).unwrap()).collect();
        assert_eq!(draws, [927, 675, 659, 602, 430]);
        assert_eq!(base.randrange_u64(0, 1000).unwrap(), 265);

        // Exercise the backend-dispatched entrypoint as well as the concrete
        // fallback above; it must compose the same hash and base stream states.
        let mut configured = crate::rng::ConfiguredRandomGenerator::Python(
            PythonRandomGenerator::from_child_seed(0),
        );
        let mut hash = configured.hash_id_source();
        hash.set_trace_id("zero");
        hash.reseed_for_hash_id(7);
        let configured_draws: Vec<_> = (0..5).map(|_| hash.randrange(1000).unwrap()).collect();
        assert_eq!(configured_draws, draws);
        assert_eq!(configured.randrange_u64(0, 1000).unwrap(), 265);

        // A nonzero seed is read without advancing the ordinary corpus stream.
        let mut nonzero = crate::rng::ConfiguredRandomGenerator::Python(
            PythonRandomGenerator::from_child_seed(42),
        );
        let mut control = PythonRandomGenerator::from_child_seed(42);
        let concrete_hash = PythonHashIdRandomGenerator::from_base(&mut control);
        assert_eq!(concrete_hash.base_seed(), 42);
        let _hash = nonzero.hash_id_source();
        let draw = nonzero.randrange_u64(0, 1000).unwrap();
        assert_eq!(draw, 654);
        assert_eq!(draw, control.randrange_u64(0, 1000).unwrap());
        for (seed, expected) in [
            (1, 14_089_154_938_208_861_744),
            (4, 5_594_871_498_841_892_311),
        ] {
            assert_eq!(
                PythonRandomGenerator::from_child_seed(seed).randrange_full_u64(),
                expected,
                "seed {seed}"
            );
        }
    }

    #[test]
    fn python_corpus_child_seed_matches_cpython_sha256_derivation() {
        // CPython stdlib recipe, also verified at the pinned oracle @ 62510dc2b:
        // int.from_bytes(sha256(b"42:dataset.prompt.corpus").digest()[:8], "big")
        // == 10558974911300946294. Child seeding consumes no random draws.
        assert_eq!(
            PythonRandomGenerator::derive_child_seed(42, "dataset.prompt.corpus"),
            10_558_974_911_300_946_294
        );
    }

    /// Golden values captured from CPython:
    /// `d = int.from_bytes(sha256(f"{seed}:{tid}:{hid}").digest()[:8], "big")`,
    /// `r = random.Random(); r.seed(d); [r.randrange(1000) for _ in range(5)]`.
    #[test]
    fn matches_cpython_hash_id_random_generator() {
        let cases: &[(u64, &str, i128, [u64; 5])] = &[
            (42, "t", 7, [366, 486, 241, 501, 226]),
            (1234567890, "trace_0012", 99999, [303, 268, 444, 404, 995]),
            (0, "", 0, [672, 999, 375, 166, 753]),
        ];
        for &(seed, tid, hid, expected) in cases {
            let mut g = PythonHashIdRandomGenerator::from_base_seed(seed);
            g.set_trace_id(tid);
            g.reseed_for_hash_id(hid);
            let got: [u64; 5] = std::array::from_fn(|_| g.randrange(1000).unwrap());
            assert_eq!(got, expected, "seed={seed} tid={tid:?} hid={hid}");
        }
    }

    /// Re-seeding for the same hash id reproduces the same stream (parallel-safe).
    #[test]
    fn reseed_is_idempotent_per_hash_id() {
        let mut g = PythonHashIdRandomGenerator::from_base_seed(42);
        g.set_trace_id("t");
        g.reseed_for_hash_id(7);
        let first: [u64; 3] = std::array::from_fn(|_| g.randrange(1000).unwrap());
        g.reseed_for_hash_id(7);
        let second: [u64; 3] = std::array::from_fn(|_| g.randrange(1000).unwrap());
        assert_eq!(first, second);
    }

    #[test]
    fn seed_plan_wide_matches_serial_reseed_python_and_rust() {
        // The wide plan method must equal reseed-then-draw on the concrete
        // serial generator, including full-width hash ids the narrow method
        // cannot express.
        for base_seed in [0u64, 1, 42, u64::MAX] {
            for scope in ["", "trace", "0123456789abcdef"] {
                let mut python = PythonHashIdRandomGenerator::from_base_seed(base_seed);
                python.set_trace_id(scope);
                let plan = python.seed_plan();
                for hash_id in [i128::MIN, -1, 0, 7, i64::MAX as i128, i128::MAX] {
                    for stop in [1u64, 2, 57, 1_000_000, 1 << 40] {
                        python.reseed_for_hash_id(hash_id);
                        let expected = python.randrange(stop).unwrap();
                        assert_eq!(
                            plan.randrange_for_hash_id_wide(hash_id, stop).unwrap(),
                            expected,
                            "python base={base_seed} scope={scope:?} hash_id={hash_id} stop={stop}"
                        );
                    }
                }
                // Rust backend: the wide plan agrees with the narrow serial
                // reseed for in-range ids (the only serial Rust spelling).
                let mut rust = HashIdRandomGenerator::from_base(
                    &mut RustRandomGenerator::from_seed(Some(base_seed)),
                );
                rust.set_trace_id(scope);
                let rust_plan = rust.seed_plan();
                for hash_id in [i64::MIN, -1, 0, 7, i64::MAX] {
                    rust.reseed_for_hash_id(hash_id, None);
                    let expected = rust.randrange(1_000_000).unwrap();
                    assert_eq!(
                        rust_plan
                            .randrange_for_hash_id_wide(i128::from(hash_id), 1_000_000)
                            .unwrap(),
                        expected,
                        "rust base={base_seed} scope={scope:?} hash_id={hash_id}"
                    );
                }
            }
        }
    }
}
