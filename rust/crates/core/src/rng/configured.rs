// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime-selected RNG backend wrapper.
//!
//! The native Rust runtime defaults to the `python` backend so seeded runs
//! reproduce the Python oracle's streams byte-for-byte; the native `rust`
//! backend is an explicit `AIPERF_RNG_BACKEND=rust` opt-in. The wrapper delegates every shared RNG trait to
//! either the native Rust stream or the Python-compatible stream, letting
//! higher-level runtime code store one backend-agnostic concrete type.

use std::cell::Cell;
use std::num::NonZeroU32;

use crate::rng::compat::python_random::PythonRandomGenerator;
use crate::rng::derive::{DerivedRandomGenerator, RngRoot};
use crate::rng::error::Result;
use crate::rng::generator::RustRandomGenerator;
use crate::rng::hash_id::{HashIdRandomGenerator, HashIdSource, PythonHashIdRandomGenerator};
use crate::rng::random_generator::{RandomGenerator, RuntimeRandomGenerator};

/// Runtime RNG backend selector.
///
/// Serializes as its canonical [`Self::as_str`] spelling, which is how a
/// replay context ([`crate::replay::RngPolicy`]) records the algorithm a run
/// drew its streams from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeRngBackend {
    /// Native Rust BLAKE3 + PCG64 semantics.
    Rust,
    /// Python-compatible SHA-256 + CPython/NumPy semantics.
    Python,
}

impl RuntimeRngBackend {
    /// Canonical environment spelling for this backend.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::Python => "python",
        }
    }

    /// Version of this backend's stream algorithm recorded in a replay context.
    ///
    /// Increment the selected backend's version whenever a change alters the
    /// stream drawn from the same seed. This is independent of the trace format
    /// version, which versions the replay vocabulary rather than random streams.
    pub const fn algorithm_version(self) -> NonZeroU32 {
        match self {
            Self::Rust | Self::Python => NonZeroU32::MIN,
        }
    }
}

/// Environment variable selecting the runtime RNG backend.
///
/// @env type: \"rust\" | \"python\"
/// @env default: python
/// @env description: Selects the runtime RNG backend of the native Rust process. Exact case-sensitive match with no trimming; an unrecognized value logs a warning and falls back to the default (warn-and-fallback, never an error). Read once per process and cached.
const RNG_BACKEND_ENV: &str = "AIPERF_RNG_BACKEND";

/// Resolves the backend for one raw environment value. The match is exact
/// and case-sensitive; an unrecognized value warns and falls back to the
/// default rather than failing.
fn resolve_runtime_rng_backend(raw: Option<&str>) -> RuntimeRngBackend {
    match raw {
        Some("python") | None => RuntimeRngBackend::Python,
        Some("rust") => RuntimeRngBackend::Rust,
        Some(other) => {
            tracing::warn!(
                value = other,
                fallback = RuntimeRngBackend::Python.as_str(),
                "unknown AIPERF_RNG_BACKEND for native runtime; using python"
            );
            RuntimeRngBackend::Python
        }
    }
}

/// Reads [`RNG_BACKEND_ENV`] fresh and resolves the selected backend. A
/// non-Unicode value is ignored exactly like an unset variable, .
fn runtime_rng_backend_from_environment() -> RuntimeRngBackend {
    let raw = crate::env::read_raw(RNG_BACKEND_ENV).ok().flatten();
    resolve_runtime_rng_backend(raw.as_deref())
}

thread_local! {
    static SCOPED_BACKEND: Cell<Option<RuntimeRngBackend>> = const { Cell::new(None) };
}

/// Construct and poll synchronous work under an explicit RNG backend.
///
/// Overrides the process setting only on this thread and restores the previous
/// selection on return or unwind. Nested scopes restore their enclosing policy.
/// Existing generators retain their streams. This does not read or initialize
/// the process environment cache.
///
/// The scope does not follow returned futures or work spawned on other threads.
/// Async hosts must scope every poll, including child-task scheduler polls, and
/// pass explicit policy to any worker that constructs generators.
pub fn with_runtime_rng_backend<T>(backend: RuntimeRngBackend, work: impl FnOnce() -> T) -> T {
    struct Restore(Option<RuntimeRngBackend>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SCOPED_BACKEND.set(self.0);
        }
    }
    let _restore = Restore(SCOPED_BACKEND.replace(Some(backend)));
    work()
}

/// Return the scoped backend, or the backend selected for this native Rust process.
///
/// Native Rust runs default to `python` (oracle-compatible streams). When
/// the environment contains an unknown value, the runtime logs a warning and
/// falls back to that same default.
///
/// The environment is read and parsed once per process and cached; later
/// calls (e.g. per-generator construction) do not re-read it.
pub fn configured_runtime_rng_backend() -> RuntimeRngBackend {
    static BACKEND: std::sync::OnceLock<RuntimeRngBackend> = std::sync::OnceLock::new();
    SCOPED_BACKEND
        .get()
        .unwrap_or_else(|| *BACKEND.get_or_init(runtime_rng_backend_from_environment))
}

/// Concrete runtime RNG chosen from [`configured_runtime_rng_backend`].
#[allow(clippy::large_enum_variant)]
#[derive(Clone)]
pub enum ConfiguredRandomGenerator {
    /// Native Rust BLAKE3 + PCG64 stream.
    Rust(RustRandomGenerator),
    /// Python-compatible SHA-256 + CPython/NumPy stream.
    Python(PythonRandomGenerator),
}

impl ConfiguredRandomGenerator {
    /// Construct the configured backend from an explicit seed or fresh entropy.
    pub fn from_seed_or_entropy(seed: Option<u64>) -> Self {
        match configured_runtime_rng_backend() {
            RuntimeRngBackend::Rust => Self::Rust(RustRandomGenerator::from_seed(seed)),
            RuntimeRngBackend::Python => {
                Self::Python(PythonRandomGenerator::from_seed_or_entropy(seed))
            }
        }
    }
}

impl ConfiguredRandomGenerator {
    /// Compose this backend's per-`(trace scope, hash id)` reseeding source
    /// from the stream, matching the oracle's `HashIdRandomGenerator.
    /// from_base_rng` for the Python backend.
    pub fn hash_id_source(&mut self) -> Box<dyn HashIdSource> {
        match self {
            Self::Rust(generator) => Box::new(HashIdRandomGenerator::from_base(generator)),
            Self::Python(generator) => Box::new(PythonHashIdRandomGenerator::from_base(generator)),
        }
    }
}

impl DerivedRandomGenerator for ConfiguredRandomGenerator {
    fn from_rng_root(root: RngRoot, identifier: &str) -> Self {
        match configured_runtime_rng_backend() {
            RuntimeRngBackend::Rust => {
                Self::Rust(root.derive_generator::<RustRandomGenerator>(identifier))
            }
            RuntimeRngBackend::Python => {
                Self::Python(root.derive_generator::<PythonRandomGenerator>(identifier))
            }
        }
    }
}

impl RandomGenerator for ConfiguredRandomGenerator {
    fn random(&mut self) -> f64 {
        match self {
            Self::Rust(generator) => RandomGenerator::random(generator),
            Self::Python(generator) => RandomGenerator::random(generator),
        }
    }

    fn choice<'a, T>(&mut self, seq: &'a [T]) -> Result<&'a T> {
        match self {
            Self::Rust(generator) => RandomGenerator::choice(generator, seq),
            Self::Python(generator) => RandomGenerator::choice(generator, seq),
        }
    }

    fn randrange(&mut self, stop: i64) -> Result<i64> {
        match self {
            Self::Rust(generator) => RandomGenerator::randrange(generator, stop),
            Self::Python(generator) => RandomGenerator::randrange(generator, stop),
        }
    }

    fn randrange_step(&mut self, start: i64, stop: i64, step: i64) -> Result<i64> {
        match self {
            Self::Rust(generator) => RandomGenerator::randrange_step(generator, start, stop, step),
            Self::Python(generator) => {
                RandomGenerator::randrange_step(generator, start, stop, step)
            }
        }
    }

    fn randint(&mut self, a: i64, b: i64) -> Result<i64> {
        match self {
            Self::Rust(generator) => RandomGenerator::randint(generator, a, b),
            Self::Python(generator) => RandomGenerator::randint(generator, a, b),
        }
    }

    fn uniform(&mut self, a: f64, b: f64) -> f64 {
        match self {
            Self::Rust(generator) => RandomGenerator::uniform(generator, a, b),
            Self::Python(generator) => RandomGenerator::uniform(generator, a, b),
        }
    }

    fn choices<T: Clone>(&mut self, population: &[T], k: usize) -> Result<Vec<T>> {
        match self {
            Self::Rust(generator) => RandomGenerator::choices(generator, population, k),
            Self::Python(generator) => RandomGenerator::choices(generator, population, k),
        }
    }

    fn sample<T: Clone>(&mut self, population: &[T], k: usize) -> Result<Vec<T>> {
        match self {
            Self::Rust(generator) => RandomGenerator::sample(generator, population, k),
            Self::Python(generator) => RandomGenerator::sample(generator, population, k),
        }
    }

    fn shuffle<T>(&mut self, values: &mut [T]) {
        match self {
            Self::Rust(generator) => RandomGenerator::shuffle(generator, values),
            Self::Python(generator) => RandomGenerator::shuffle(generator, values),
        }
    }

    fn random_batch(&mut self, size: usize) -> Vec<f64> {
        match self {
            Self::Rust(generator) => RandomGenerator::random_batch(generator, size),
            Self::Python(generator) => RandomGenerator::random_batch(generator, size),
        }
    }

    fn integers(&mut self, low: i64, high: i64) -> i64 {
        match self {
            Self::Rust(generator) => RandomGenerator::integers(generator, low, high),
            Self::Python(generator) => RandomGenerator::integers(generator, low, high),
        }
    }

    fn integers_batch(&mut self, low: i64, high: i64, size: usize) -> Vec<i64> {
        match self {
            Self::Rust(generator) => RandomGenerator::integers_batch(generator, low, high, size),
            Self::Python(generator) => RandomGenerator::integers_batch(generator, low, high, size),
        }
    }

    fn normal(&mut self, loc: f64, scale: f64) -> f64 {
        match self {
            Self::Rust(generator) => RandomGenerator::normal(generator, loc, scale),
            Self::Python(generator) => RandomGenerator::normal(generator, loc, scale),
        }
    }

    fn normal_batch(&mut self, loc: f64, scale: f64, size: usize) -> Vec<f64> {
        match self {
            Self::Rust(generator) => RandomGenerator::normal_batch(generator, loc, scale, size),
            Self::Python(generator) => RandomGenerator::normal_batch(generator, loc, scale, size),
        }
    }

    fn numpy_choice_uniform(&mut self, pop_size: i64, size: usize) -> Vec<i64> {
        match self {
            Self::Rust(generator) => {
                RandomGenerator::numpy_choice_uniform(generator, pop_size, size)
            }
            Self::Python(generator) => {
                RandomGenerator::numpy_choice_uniform(generator, pop_size, size)
            }
        }
    }

    fn numpy_choice_weighted(&mut self, weights: &[f64]) -> Result<usize> {
        match self {
            Self::Rust(generator) => RandomGenerator::numpy_choice_weighted(generator, weights),
            Self::Python(generator) => RandomGenerator::numpy_choice_weighted(generator, weights),
        }
    }

    fn numpy_choice_weighted_batch(&mut self, weights: &[f64], size: usize) -> Result<Vec<usize>> {
        match self {
            Self::Rust(generator) => {
                RandomGenerator::numpy_choice_weighted_batch(generator, weights, size)
            }
            Self::Python(generator) => {
                RandomGenerator::numpy_choice_weighted_batch(generator, weights, size)
            }
        }
    }

    fn numpy_choice_weighted_without_replacement(
        &mut self,
        weights: &[f64],
        size: usize,
    ) -> Result<Vec<usize>> {
        match self {
            Self::Rust(generator) => {
                RandomGenerator::numpy_choice_weighted_without_replacement(generator, weights, size)
            }
            Self::Python(generator) => {
                RandomGenerator::numpy_choice_weighted_without_replacement(generator, weights, size)
            }
        }
    }

    fn sample_normal(&mut self, mean: f64, stddev: f64, lower: f64, upper: f64) -> Result<f64> {
        match self {
            Self::Rust(generator) => {
                RandomGenerator::sample_normal(generator, mean, stddev, lower, upper)
            }
            Self::Python(generator) => {
                RandomGenerator::sample_normal(generator, mean, stddev, lower, upper)
            }
        }
    }

    fn sample_positive_normal(&mut self, mean: f64, stddev: f64) -> Result<f64> {
        match self {
            Self::Rust(generator) => {
                RandomGenerator::sample_positive_normal(generator, mean, stddev)
            }
            Self::Python(generator) => {
                RandomGenerator::sample_positive_normal(generator, mean, stddev)
            }
        }
    }

    fn sample_positive_normal_integer(&mut self, mean: f64, stddev: f64) -> Result<i64> {
        match self {
            Self::Rust(generator) => {
                RandomGenerator::sample_positive_normal_integer(generator, mean, stddev)
            }
            Self::Python(generator) => {
                RandomGenerator::sample_positive_normal_integer(generator, mean, stddev)
            }
        }
    }

    fn expovariate(&mut self, lambd: f64) -> f64 {
        match self {
            Self::Rust(generator) => RandomGenerator::expovariate(generator, lambd),
            Self::Python(generator) => RandomGenerator::expovariate(generator, lambd),
        }
    }

    fn gammavariate(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        match self {
            Self::Rust(generator) => RandomGenerator::gammavariate(generator, alpha, beta),
            Self::Python(generator) => RandomGenerator::gammavariate(generator, alpha, beta),
        }
    }
}

impl RuntimeRandomGenerator for ConfiguredRandomGenerator {
    fn seed(&self) -> Option<u64> {
        match self {
            Self::Rust(generator) => RuntimeRandomGenerator::seed(generator),
            Self::Python(generator) => RuntimeRandomGenerator::seed(generator),
        }
    }

    fn reseed(&mut self, seed: u64) {
        match self {
            Self::Rust(generator) => RuntimeRandomGenerator::reseed(generator, seed),
            Self::Python(generator) => RuntimeRandomGenerator::reseed(generator, seed),
        }
    }

    fn random_u64(&mut self) -> u64 {
        match self {
            Self::Rust(generator) => RuntimeRandomGenerator::random_u64(generator),
            Self::Python(generator) => RuntimeRandomGenerator::random_u64(generator),
        }
    }

    fn fill_bytes(&mut self, dest: &mut [u8]) {
        match self {
            Self::Rust(generator) => RuntimeRandomGenerator::fill_bytes(generator, dest),
            Self::Python(generator) => RuntimeRandomGenerator::fill_bytes(generator, dest),
        }
    }

    fn randrange_u64(&mut self, lo: u64, hi: u64) -> Result<u64> {
        match self {
            Self::Rust(generator) => RuntimeRandomGenerator::randrange_u64(generator, lo, hi),
            Self::Python(generator) => RuntimeRandomGenerator::randrange_u64(generator, lo, hi),
        }
    }

    fn weighted_choice<T: Clone>(&mut self, values: &[T], weights: Option<&[f64]>) -> Result<T> {
        match self {
            Self::Rust(generator) => {
                RuntimeRandomGenerator::weighted_choice(generator, values, weights)
            }
            Self::Python(generator) => {
                RuntimeRandomGenerator::weighted_choice(generator, values, weights)
            }
        }
    }

    fn normal_checked(&mut self, loc: f64, scale: f64) -> Result<f64> {
        match self {
            Self::Rust(generator) => RuntimeRandomGenerator::normal_checked(generator, loc, scale),
            Self::Python(generator) => {
                RuntimeRandomGenerator::normal_checked(generator, loc, scale)
            }
        }
    }

    fn normal_batch_checked(&mut self, loc: f64, scale: f64, size: usize) -> Result<Vec<f64>> {
        match self {
            Self::Rust(generator) => {
                RuntimeRandomGenerator::normal_batch_checked(generator, loc, scale, size)
            }
            Self::Python(generator) => {
                RuntimeRandomGenerator::normal_batch_checked(generator, loc, scale, size)
            }
        }
    }

    fn integers_checked(&mut self, low: i64, high: Option<i64>, size: usize) -> Result<Vec<i64>> {
        match self {
            Self::Rust(generator) => {
                RuntimeRandomGenerator::integers_checked(generator, low, high, size)
            }
            Self::Python(generator) => {
                RuntimeRandomGenerator::integers_checked(generator, low, high, size)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scoped_backend_does_not_leak_between_threads_or_after_return() {
        assert_eq!(SCOPED_BACKEND.get(), None);
        with_runtime_rng_backend(RuntimeRngBackend::Python, || {
            std::thread::spawn(|| assert_eq!(SCOPED_BACKEND.get(), None))
                .join()
                .unwrap();
            assert_eq!(SCOPED_BACKEND.get(), Some(RuntimeRngBackend::Python));
        });
        assert_eq!(SCOPED_BACKEND.get(), None);
    }

    /// The public selector initializes the process-wide `BACKEND` cache, so the
    /// body runs in a fresh child whose environment is cleared; the native
    /// default is then known to be Python and the scopes can be compared
    /// against it without touching this process's cache.
    #[test]
    fn public_selector_follows_nested_scopes_and_restores_native_default_after_unwind() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::public_selector_follows_nested_scopes_and_restores_native_default_after_unwind"
            ),
            &[(RNG_BACKEND_ENV, None)],
        ) {
            return;
        }
        let ambient = RuntimeRngBackend::Python;
        let other = RuntimeRngBackend::Rust;
        assert_eq!(configured_runtime_rng_backend(), ambient);
        with_runtime_rng_backend(other, || {
            assert_eq!(configured_runtime_rng_backend(), other);
            let unwound = std::panic::catch_unwind(|| {
                with_runtime_rng_backend(ambient, || {
                    assert_eq!(configured_runtime_rng_backend(), ambient);
                    panic!("scope unwind");
                })
            });
            assert!(unwound.is_err());
            assert_eq!(configured_runtime_rng_backend(), other);
            with_runtime_rng_backend(ambient, || {
                assert_eq!(configured_runtime_rng_backend(), ambient);
            });
            assert_eq!(configured_runtime_rng_backend(), other);
        });
        assert_eq!(configured_runtime_rng_backend(), ambient);
    }

    // Serializes environment mutation across tests in this process. The
    // OnceLock-cached `configured_runtime_rng_backend` observes only one
    // environment per process, so the tests below target the uncached
    // `runtime_rng_backend_from_environment` seam in-process; the cached public
    // selector is exercised only in a fresh child process (see
    // `public_selector_follows_nested_scopes_and_restores_native_default_after_unwind`).
    static ENV_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn clear() {
        unsafe { std::env::remove_var(RNG_BACKEND_ENV) };
    }

    #[test]
    fn missing_value_defaults_to_python() {
        let _guard = ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        clear();
        assert_eq!(
            runtime_rng_backend_from_environment(),
            RuntimeRngBackend::Python
        );
    }

    #[test]
    fn valid_values_select_the_backend() {
        let _guard = ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        clear();
        unsafe { std::env::set_var(RNG_BACKEND_ENV, "python") };
        assert_eq!(
            runtime_rng_backend_from_environment(),
            RuntimeRngBackend::Python
        );
        unsafe { std::env::set_var(RNG_BACKEND_ENV, "rust") };
        assert_eq!(
            runtime_rng_backend_from_environment(),
            RuntimeRngBackend::Rust
        );
        clear();
    }

    #[test]
    fn unrecognized_values_warn_and_fall_back_to_python() {
        let _guard = ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        clear();
        // Warn-and-fallback is the contract: no error surfaces, the default
        // backend is returned, and a warning is logged (behavior asserted
        // here; log capture is not part of the contract). The match is exact
        // and case-sensitive, so a misspelled or differently cased spelling
        // also falls back.
        for value in ["numpy", "Rust", " python "] {
            unsafe { std::env::set_var(RNG_BACKEND_ENV, value) };
            assert_eq!(
                runtime_rng_backend_from_environment(),
                RuntimeRngBackend::Python,
                "unrecognized value {value:?} must fall back to python"
            );
        }
        clear();
    }
}
