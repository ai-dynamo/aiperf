// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Preparation-scoped whole-content count provenance over immutable borrowed atoms.
//!
//! Successful counts survive staging boundaries within one preparation only. Keys
//! retain borrowed strings but hash/compare their live allocation address and byte
//! length, not the potentially large text. Equal text in different allocations is
//! a safe miss. No owned text, token IDs, or errors enter the success table.
//! Metadata grows with distinct successful source allocations, not occurrences.
//! There is no per-input truncation/admission limit: backend allocation limits are
//! unchanged. The default [`PreparedContentCounts::count_batch`] launches at most
//! sixteen indexed Rayon chunks; [`PreparedContentCounts::count_batch_with_parallelism`]
//! raises that cap to the caller's stated width, which can be wider than sixteen.

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

use rayon::prelude::*;

use crate::model::exchange::{TextTokenizer, TokenizerResult};

const MAX_COUNT_TASKS: usize = 16;

/// A count source with explicit tokenizer-owned preparation reuse eligibility.
pub trait PreparationCountSource: Sync {
    /// Count the complete supplied input, preserving the source's error policy.
    fn count(&self, text: &str) -> TokenizerResult<usize>;

    /// Create preparation-owned provenance only when the owner proves immutable counts.
    fn prepare_counts(&self) -> Option<PreparedContentCounts<'_>> {
        None
    }

    /// Publish any one-time count-path preparation this source can amortize
    /// over `total_bytes` of input counted by `parallelism` workers.
    ///
    /// A caller that knows the whole count corpus before it starts states it
    /// here, so a backend with a linear-time count path can pay its one-time
    /// derivation once instead of leaving every count on the pinned path. The
    /// default is a no-op, so a scalar callback and a backend without a
    /// derivation pay nothing.
    fn prepare_count_path(&self, _total_bytes: usize, _parallelism: usize) {}
}

// Scalar callback consumers retain their existing policy and call frequency.
impl<F: Fn(&str) -> usize + Sync> PreparationCountSource for F {
    fn count(&self, text: &str) -> TokenizerResult<usize> {
        Ok(self(text))
    }
}

/// Binds preparation reuse to the tokenizer's explicit concrete-backend opt-in.
pub struct TokenizerCountSource<'a>(&'a dyn TextTokenizer);

impl<'a> TokenizerCountSource<'a> {
    /// Bind counts and any provenance to this exact tokenizer instance.
    pub fn new(tokenizer: &'a dyn TextTokenizer) -> Self {
        Self(tokenizer)
    }
}

impl PreparationCountSource for TokenizerCountSource<'_> {
    fn count(&self, text: &str) -> TokenizerResult<usize> {
        self.0.count(text)
    }

    fn prepare_counts(&self) -> Option<PreparedContentCounts<'_>> {
        self.0.create_preparation_counts()
    }

    fn prepare_count_path(&self, total_bytes: usize, parallelism: usize) {
        // The batch decision is not needed here: this seam only publishes the
        // backend's one-time count-path derivation, under the same width-aware
        // break-even a batch caller uses.
        let _ = self.0.prepare_batch_for(total_bytes, parallelism);
    }
}

#[derive(Clone, Copy)]
struct ContentRef<'a>(&'a str);

impl PartialEq for ContentRef<'_> {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }
}
impl Eq for ContentRef<'_> {}
impl Hash for ContentRef<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.as_ptr().hash(state);
        self.0.len().hash(state);
    }
}

enum StageCount<'a> {
    Ready(TokenizerResult<usize>),
    Retry(&'a str),
}

/// Successful whole-message counts bound to one immutable tokenizer and input lifetime.
///
/// Construct this only for tokenizers that uphold the
/// [`TextTokenizer::create_preparation_counts`] contract (immutable,
/// deterministic `count`). All input owners must stay alive and immutable
/// until it drops, enforced by the borrowed-string lifetime. There is no
/// process-global, thread-local, shared-lock, or cross-run state.
pub struct PreparedContentCounts<'a> {
    tokenizer: &'a dyn TextTokenizer,
    successes: HashMap<ContentRef<'a>, usize>,
}

impl<'a> PreparedContentCounts<'a> {
    /// Start an empty reuse table bound to `tokenizer`.
    ///
    /// The caller must uphold the opt-in contract: `tokenizer.count` must
    /// return identical results for identical inputs for the table's whole
    /// lifetime; a stateful or remote count would yield silently stale reuse
    /// within the preparation.
    pub fn new(tokenizer: &'a dyn TextTokenizer) -> Self {
        Self {
            tokenizer,
            successes: HashMap::new(),
        }
    }

    /// Distinct successful source allocations retained in this preparation.
    pub fn retained_successes(&self) -> usize {
        self.successes.len()
    }

    /// Hash-table entry capacity, excluding allocator/control-byte overhead.
    pub fn success_table_capacity(&self) -> usize {
        self.successes.capacity()
    }

    /// Count one ordered stage, reusing successes across this preparation's stages.
    ///
    /// A first failed count is a one-shot receipt for its first occurrence, not a
    /// cache entry. Every later failed occurrence invokes the whole-input backend
    /// again. Returned errors are neither cloned nor converted to zero here.
    pub fn count_batch(&mut self, texts: &[&'a str]) -> Vec<TokenizerResult<usize>> {
        self.count_batch_with_parallelism(texts, MAX_COUNT_TASKS)
    }

    /// [`Self::count_batch`] with an explicit worker cap.
    ///
    /// A caller that stages a large distinct-text set on a wide host states the
    /// width it can actually use; the default cap is sized for the composers,
    /// whose batches are small. The cap bounds the number of indexed Rayon
    /// chunks, so a caller below the cap behaves exactly as [`Self::count_batch`].
    pub fn count_batch_with_parallelism(
        &mut self,
        texts: &[&'a str],
        max_tasks: usize,
    ) -> Vec<TokenizerResult<usize>> {
        if texts.is_empty() {
            return Vec::new();
        }
        let max_tasks = max_tasks.max(1);
        let tokenizer = self.tokenizer;
        let mut seen = HashSet::new();
        let misses: Vec<_> = texts
            .iter()
            .copied()
            .filter(|&text| {
                let key = ContentRef(text);
                !self.successes.contains_key(&key) && seen.insert(key)
            })
            .collect();
        drop(seen);
        let first_results: Vec<_> = misses
            .par_chunks(misses.len().div_ceil(max_tasks).max(1))
            .map(|chunk| {
                chunk
                    .iter()
                    .map(|text| tokenizer.count(text))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
            .into_iter()
            .flatten()
            .collect();
        // Failed results live only as one-shot stage receipts, consumed below.
        let mut first_failures = HashMap::new();
        for (text, result) in misses.into_iter().zip(first_results) {
            match result {
                Ok(count) => {
                    self.successes.insert(ContentRef(text), count);
                }
                Err(error) => {
                    first_failures.insert(ContentRef(text), error);
                }
            }
        }
        let mut has_retries = false;
        let mut results: Vec<_> = texts
            .iter()
            .map(|&text| {
                let key = ContentRef(text);
                if let Some(&count) = self.successes.get(&key) {
                    StageCount::Ready(Ok(count))
                } else if let Some(error) = first_failures.remove(&key) {
                    StageCount::Ready(Err(error))
                } else {
                    has_retries = true;
                    StageCount::Retry(text)
                }
            })
            .collect();
        // No error receipt or duplicate-detection table survives this stage.
        drop(first_failures);
        if has_retries {
            let chunk_size = results.len().div_ceil(max_tasks).max(1);
            results.par_chunks_mut(chunk_size).for_each(|chunk| {
                for result in chunk {
                    if let StageCount::Retry(text) = result {
                        *result = StageCount::Ready(tokenizer.count(text));
                    }
                }
            });
        }
        results
            .into_iter()
            .map(|result| match result {
                StageCount::Ready(result) => result,
                // Every slot above is visited. A direct fallback also preserves
                // correct behavior if an executor intentionally skips work.
                StageCount::Retry(text) => tokenizer.count(text),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A count-override tokenizer with no preparation opt-in: reuse would be
    /// silently wrong, so `prepare_counts` must stay `None`.
    struct StatefulCount(AtomicUsize);
    impl TextTokenizer for StatefulCount {
        fn encode(&self, _text: &str) -> TokenizerResult<Vec<u32>> {
            Ok(vec![1])
        }
        fn count(&self, _text: &str) -> TokenizerResult<usize> {
            Ok(self.0.fetch_add(1, Ordering::Relaxed) + 1)
        }
        fn decode(&self, _ids: &[u32]) -> TokenizerResult<String> {
            Ok(String::new())
        }
        fn bos_token_id(&self) -> Option<u32> {
            None
        }
        fn eos_token_id(&self) -> Option<u32> {
            None
        }
        fn name(&self) -> &str {
            "stateful-count-override"
        }
        fn corpus_cache_key(&self) -> Option<std::borrow::Cow<'static, str>> {
            Some(std::borrow::Cow::Borrowed(
                "test:constant-encode:stateful-count",
            ))
        }
    }

    /// A counting backend that can fail one text a fixed number of times.
    struct CountingBackend {
        calls: AtomicUsize,
        flaky: &'static str,
        failures_left: AtomicUsize,
    }

    impl CountingBackend {
        fn new(flaky: &'static str, failures: usize) -> Self {
            Self {
                calls: AtomicUsize::new(0),
                flaky,
                failures_left: AtomicUsize::new(failures),
            }
        }
    }

    impl TextTokenizer for CountingBackend {
        fn encode(&self, _text: &str) -> TokenizerResult<Vec<u32>> {
            Ok(Vec::new())
        }
        fn count(&self, text: &str) -> TokenizerResult<usize> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            if text == self.flaky && self.failures_left.load(Ordering::Relaxed) > 0 {
                self.failures_left.fetch_sub(1, Ordering::Relaxed);
                return Err(crate::model::exchange::TokenizerError::Encode(
                    "transient fixture failure".into(),
                ));
            }
            Ok(text.len())
        }
        fn decode(&self, _ids: &[u32]) -> TokenizerResult<String> {
            Ok(String::new())
        }
        fn bos_token_id(&self) -> Option<u32> {
            None
        }
        fn eos_token_id(&self) -> Option<u32> {
            None
        }
        fn name(&self) -> &str {
            "counting-backend"
        }
        fn create_preparation_counts(&self) -> Option<PreparedContentCounts<'_>> {
            Some(PreparedContentCounts::new(self))
        }
    }

    #[test]
    fn count_batch_with_parallelism_chunks_at_the_stated_width_and_retries_failures() {
        let backend = CountingBackend::new("flaky", 1);
        let mut prepared = PreparedContentCounts::new(&backend);
        let owned: Vec<String> = (0..12).map(|index| format!("text-{index}")).collect();
        let texts: Vec<&str> = owned.iter().map(String::as_str).collect();
        // Every width partitions the same ordered batch and returns the same
        // per-text results; the first call is the only one that counts.
        for width in [1, 2, 5, 16] {
            let results = prepared.count_batch_with_parallelism(&texts, width);
            assert_eq!(results.len(), texts.len());
            for (result, text) in results.iter().zip(&texts) {
                assert_eq!(result.as_ref().unwrap(), &text.len());
            }
        }
        assert_eq!(backend.calls.load(Ordering::Relaxed), 12);

        // A failed text is a one-shot receipt, not a cache entry: the next
        // batch invokes the backend again and this time records the success.
        let flaky = ["flaky"];
        let first = prepared.count_batch_with_parallelism(&flaky, 1);
        assert!(first[0].is_err());
        assert_eq!(backend.calls.load(Ordering::Relaxed), 13);
        let second = prepared.count_batch_with_parallelism(&flaky, 1);
        assert_eq!(second[0].as_ref().unwrap(), &"flaky".len());
        assert_eq!(backend.calls.load(Ordering::Relaxed), 14);
    }

    #[test]
    fn count_override_without_explicit_opt_in_and_callbacks_remain_uncached() {
        let backend = StatefulCount(AtomicUsize::new(0));
        let source = TokenizerCountSource::new(&backend);
        assert!(source.prepare_counts().is_none());
        assert_eq!(source.count("same").unwrap(), 1);
        assert_eq!(source.count("same").unwrap(), 2);
        let calls = AtomicUsize::new(0);
        let callback = |_text: &str| calls.fetch_add(1, Ordering::Relaxed);
        assert!(callback.prepare_counts().is_none());
        assert_eq!(PreparationCountSource::count(&callback, "same").unwrap(), 0);
        assert_eq!(PreparationCountSource::count(&callback, "same").unwrap(), 1);
    }
}
