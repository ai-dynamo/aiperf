// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Corpus-backed [`TokenSynth`] implementation: the token-generation bridge
//! between the hash-id RNG ([`aiperf_core::rng::hash_id`]) and the reconstructor
//! ([`super::synth`]).
//!
//! Ports the token-sampling behavior of `WekaTraceLoader._decode_block_tokens`
//! and `HashIdsPromptSynthesisMixin.sample_partial_tail_tokens`:
//!
//! - **block tokens**: for each `hash_id`, reseed the RNG for that id, draw
//!   `randrange(corpus_size)` as a start offset, and take `block_size` tokens
//!   from the tokenized corpus, wrapping at the end. Cached per id within a
//!   trace scope (the `hash_id_scope: "local"` contract). The cache stores the
//!   drawn corpus OFFSET only; block bytes are copied out of the shared corpus
//!   on every call, so neither hits nor misses allocate a per-block `Vec`.
//! - **partial tail**: `sha256(seed)`, first 8 bytes big-endian mod
//!   `max(corpus_size - n, 1)` as an offset, then take exactly `n` tokens,
//!   repeating the corpus when the requested tail is longer than the corpus.
//!
//! `decode_tokens_to_text` delegates to an injected decoder (the Qwen tokenizer
//! in production; a stub in tests), so this module carries no tokenizer itself.

use std::sync::Arc;

use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use sha2::{Digest, Sha256};

use crate::agentx::synth::TokenSynth;
use aiperf_core::rng::hash_id::{HashIdSeedPlan, HashIdSource, PythonHashIdRandomGenerator};

/// A tokenized-corpus-backed token generator matching the Python Weka loader.
pub struct CorpusTokenSynth<F: Fn(&[u32]) -> String> {
    corpus: Arc<[u32]>,
    block_size: i64,
    rng: PythonHashIdRandomGenerator,
    /// Immutable `(backend, base seed, trace scope)` snapshot for computing
    /// uncached block offsets independently; refreshed on every re-scope.
    seed_plan: HashIdSeedPlan,
    /// Per-scope block-cache; `i128` keys are hashed on every block lookup, so
    /// the trace-lifetime map uses the workspace's fast integer hasher.
    cache: FxHashMap<i128, usize>,
    decode: F,
}

impl<F: Fn(&[u32]) -> String> CorpusTokenSynth<F> {
    /// Construct from the tokenized corpus, block size, RNG base seed, trace id
    /// scope, and a token→text decoder. The corpus is shared, so a per-trace
    /// synth never copies the tokenized corpus. The corpus must be nonempty.
    pub fn new(
        corpus: impl Into<Arc<[u32]>>,
        block_size: i64,
        base_seed: u64,
        trace_id: impl Into<String>,
        decode: F,
    ) -> Self {
        let mut rng = PythonHashIdRandomGenerator::from_base_seed(base_seed);
        rng.set_trace_id(&trace_id.into());
        let seed_plan = rng.seed_plan();
        Self {
            corpus: corpus.into(),
            block_size,
            rng,
            seed_plan,
            cache: FxHashMap::default(),
            decode,
        }
    }

    /// Re-scope to a new trace id, clearing the per-scope block cache. The Python
    /// loader clears `pg._cache` and sets the RNG trace id before each
    /// conversation scope; the `local` hash scope means only one scope's cache
    /// need be alive at a time.
    #[cfg(any(test, feature = "test-util"))]
    pub fn set_scope(&mut self, trace_id: impl Into<String>) {
        self.rng.set_trace_id(&trace_id.into());
        self.seed_plan = self.rng.seed_plan();
        self.cache.clear();
    }

    /// Append a block with the oracle's single-wrap Python slice semantics.
    /// Oversized blocks may contain fewer than `block_size` tokens because
    /// the head slice is bounded by one complete corpus, not repeated wraps.
    fn append_block_at(&self, start: usize, out: &mut Vec<u32>) {
        let cs = self.corpus.len();
        let bs = self.block_size.max(0) as usize;
        let first = bs.min(cs - start);
        out.extend_from_slice(&self.corpus[start..start + first]);
        let remaining = (bs - first).min(cs);
        out.extend_from_slice(&self.corpus[..remaining]);
    }

    /// Publish cache offsets for every uncached id in first-occurrence order.
    ///
    /// Each miss is an independent `(scope, hash id)` reseed by design.
    /// Standalone callers may compute the head through the immutable seed plan;
    /// callers already on a Rayon worker retain coarse trace-level parallelism
    /// instead of launching nested per-miss work. The last miss always reseeds
    /// and draws on the real generator, leaving its final state
    /// bit-identical to the fully serial walk (every earlier reseed is
    /// overwritten by the next one; only the last survives).
    #[expect(
        clippy::expect_used,
        reason = "precondition of `new`: the tokenized corpus is nonempty, as token synthesis requires"
    )]
    fn publish_miss_offsets(&mut self, hash_ids: &[i128]) {
        let cs = self.corpus.len();
        let mut seen: FxHashSet<i128> = FxHashSet::default();
        let mut misses: Vec<i128> = Vec::new();
        for &h in hash_ids {
            if self.cache.contains_key(&h) {
                continue;
            }
            if seen.insert(h) {
                misses.push(h);
            }
        }
        let Some((&last, head)) = misses.split_last() else {
            return;
        };
        if head.len() >= 2 && rayon::current_thread_index().is_none() {
            let plan = &self.seed_plan;
            let computed: Vec<u64> = head
                .par_iter()
                .map(|&h| {
                    // The corpus must be nonempty, as required by token synthesis.
                    plan.randrange_for_hash_id_wide(h, cs as u64)
                        .expect("nonempty corpus")
                })
                .collect();
            for (&h, start) in head.iter().zip(computed) {
                self.cache.insert(h, start as usize);
            }
        } else {
            for &h in head {
                self.rng.reseed_for_hash_id(h);
                let start = self.rng.randrange(cs as u64).expect("nonempty corpus") as usize;
                self.cache.insert(h, start);
            }
        }
        self.rng.reseed_for_hash_id(last);
        let start = self.rng.randrange(cs as u64).expect("nonempty corpus") as usize;
        self.cache.insert(last, start);
    }
}

impl<F: Fn(&[u32]) -> String> TokenSynth for CorpusTokenSynth<F> {
    fn decode_block_tokens(&mut self, hash_ids: &[i128]) -> Vec<u32> {
        self.publish_miss_offsets(hash_ids);
        let mut out = Vec::with_capacity(hash_ids.len() * self.block_size.max(0) as usize);
        for &h in hash_ids {
            let start = self.cache[&h];
            self.append_block_at(start, &mut out);
        }
        out
    }

    fn sample_partial_tail_tokens(&mut self, n: usize, seed: &str) -> Vec<u32> {
        if n == 0 {
            return Vec::new();
        }
        let cs = self.corpus.len();
        let digest = Sha256::digest(seed.as_bytes());
        let mut first8 = [0u8; 8];
        first8.copy_from_slice(&digest[..8]);
        let raw = u64::from_be_bytes(first8);
        let modulus = (cs.saturating_sub(n)).max(1) as u64;
        let offset = (raw % modulus) as usize;
        let mut tokens = Vec::with_capacity(n);
        let mut position = offset;
        while tokens.len() < n {
            let take = (cs - position).min(n - tokens.len());
            tokens.extend_from_slice(&self.corpus[position..position + take]);
            position = 0;
        }
        tokens
    }

    fn decode_tokens_to_text(&self, tokens: &[u32]) -> String {
        (self.decode)(tokens)
    }
}

#[cfg(test)]
use aiperf_test_support::isolation as pool_isolation;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agentx::prompt::compose_weka_prompt_tokens;

    fn ids_text(t: &[u32]) -> String {
        t.iter()
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join(" ")
    }

    #[test]
    fn block_wrap_and_cache() {
        // corpus [0..10), bs=4. Force a start near the end to exercise wrap.
        let corpus: Vec<u32> = (0..10).collect();
        let mut s = CorpusTokenSynth::new(corpus, 4, 42, "t", ids_text);
        let a = s.decode_block_tokens(&[7]);
        assert_eq!(a.len(), 4);
        // Cached: second call returns identical block.
        let b = s.decode_block_tokens(&[7]);
        assert_eq!(a, b);
        // Every token is within the corpus range.
        assert!(a.iter().all(|&t| t < 10));
    }

    #[test]
    fn oracle_single_wrap_bounds_oversized_blocks_on_cache_misses_and_hits() {
        let corpus: Arc<[u32]> = (0..10).collect();
        for bs in [1, 4, 10, 14, 27] {
            let mut synth = CorpusTokenSynth::new(corpus.clone(), bs, 42, "t", ids_text);
            assert!(Arc::ptr_eq(&corpus, &synth.corpus));
            let miss = synth.decode_block_tokens(&[7]);
            let sampled_start = synth.cache[&7];
            assert_eq!(
                miss.len(),
                (bs as usize).min(2 * corpus.len() - sampled_start)
            );
            assert_eq!(synth.decode_block_tokens(&[7]), miss);
            for start in 0..corpus.len() {
                // Pin every possible offset, including a block ending exactly
                // on the boundary and wrapping over it (on misses and hits).
                synth.cache.insert(7, start);
                let end = start + bs as usize;
                let mut expected = corpus[start..end.min(corpus.len())].to_vec();
                if end > corpus.len() {
                    expected.extend_from_slice(&corpus[..(end - corpus.len()).min(corpus.len())]);
                }
                assert_eq!(synth.decode_block_tokens(&[7, 7]), expected.repeat(2));
            }
        }
    }

    fn assert_miss_publication_matches_scalar() {
        // The reference resolves one id per call, so it can never enter the
        // parallel arm, regardless of caller context or global pool size.
        let corpus: Arc<[u32]> = (0..8).collect();
        let wide = vec![3, 7, 3, i128::MAX, 0, 7, i128::MIN + 5, 1];
        let calls = [
            wide.clone(),
            wide,
            Vec::new(),
            vec![7, i128::MAX, 17, 17, 18, i128::MIN + 5],
            vec![33, 34, 35],
            vec![3, 33, 36, 37, 38, 36],
        ];
        for base_seed in [0u64, 42] {
            let mut serial =
                CorpusTokenSynth::new(corpus.clone(), 4, base_seed, "initial", ids_text);
            let mut batched =
                CorpusTokenSynth::new(corpus.clone(), 4, base_seed, "initial", ids_text);
            for scope in ["", "trace-x", "trace-y", "trace-x", ""] {
                serial.set_scope(scope);
                batched.set_scope(scope);
                assert!(serial.cache.is_empty() && batched.cache.is_empty());
                assert_eq!(batched.seed_plan.trace_id(), scope);
                for ids in &calls {
                    let mut expected = Vec::new();
                    for &id in ids {
                        expected.extend(serial.decode_block_tokens(&[id]));
                    }
                    assert_eq!(
                        batched.decode_block_tokens(ids),
                        expected,
                        "base={base_seed} scope={scope:?} ids={ids:?}"
                    );
                    assert_eq!(batched.cache, serial.cache);
                    // Observe multiple un-reseeded draws after every mixed,
                    // empty, and all-cache call, not just the first batch.
                    for stop in [1, 7, 1_000_000, u64::MAX] {
                        assert_eq!(
                            batched.rng.randrange(stop).unwrap(),
                            serial.rng.randrange(stop).unwrap(),
                            "final RNG state diverged"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn parallel_miss_publication_matches_serial_offsets_bytes_and_final_state() {
        assert_miss_publication_matches_scalar();
    }

    fn exercise_global_pool_caller_contexts(workers: usize) {
        assert!(rayon::current_thread_index().is_none());
        assert_eq!(rayon::current_num_threads(), workers);
        // This call really starts OUTSIDE the global pool, retaining the
        // standalone parallel arm for calls with at least three new misses.
        assert_miss_publication_matches_scalar();
        rayon::scope(|scope| {
            scope.spawn(|_| {
                assert!(rayon::current_thread_index().is_some());
                assert_eq!(rayon::current_num_threads(), workers);
                // This is an actual worker on the SAME global pool, taking the
                // existing scalar-head arm rather than nesting another join.
                assert_miss_publication_matches_scalar();
            });
        });
    }

    #[test]
    fn miss_publication_inside_and_outside_one_worker_pool_matches_scalar() {
        if super::pool_isolation::ran_in_child(
            concat!(
                module_path!(),
                "::miss_publication_inside_and_outside_one_worker_pool_matches_scalar"
            ),
            &[("RAYON_NUM_THREADS", Some("1"))],
        ) {
            return;
        }
        exercise_global_pool_caller_contexts(1);
    }

    #[test]
    fn miss_publication_inside_and_outside_four_worker_pool_matches_scalar() {
        if super::pool_isolation::ran_in_child(
            concat!(
                module_path!(),
                "::miss_publication_inside_and_outside_four_worker_pool_matches_scalar"
            ),
            &[("RAYON_NUM_THREADS", Some("4"))],
        ) {
            return;
        }
        exercise_global_pool_caller_contexts(4);
    }

    #[test]
    fn preserves_wide_hash_id_identity_in_the_block_cache() {
        let mut synth = CorpusTokenSynth::new((0..32).collect::<Vec<_>>(), 4, 42, "t", ids_text);
        let hash_id = i128::MAX;
        let first = synth.decode_block_tokens(&[hash_id]);
        let second = synth.decode_block_tokens(&[hash_id]);

        assert_eq!(first, second);
        assert_eq!(synth.cache.len(), 1);
        assert!(synth.cache.contains_key(&hash_id));
    }

    /// Golden values captured from the real Python `HashIdRandomGenerator` +
    /// the `_decode_block_tokens` / `sample_partial_tail_tokens` formulas over a
    /// `0..corpus_size` integer corpus.
    #[test]
    fn matches_python_block_and_tail_golden() {
        // block_tokens(base_seed=42, tid="t", corpus_size=50, bs=4, [7,1,7,3])
        let mut s = CorpusTokenSynth::new((0..50).collect::<Vec<_>>(), 4, 42, "t", ids_text);
        assert_eq!(
            s.decode_block_tokens(&[7, 1, 7, 3]),
            vec![
                22, 23, 24, 25, 34, 35, 36, 37, 22, 23, 24, 25, 23, 24, 25, 26
            ]
        );
        // block_tokens(1234567890, "trace_0012", 30, 3, [99999, 0])
        let mut s2 = CorpusTokenSynth::new(
            (0..30).collect::<Vec<_>>(),
            3,
            1234567890,
            "trace_0012",
            ids_text,
        );
        assert_eq!(
            s2.decode_block_tokens(&[99999, 0]),
            vec![9, 10, 11, 9, 10, 11]
        );
        // tail(corpus_size=100, n=5, "seed-x")
        let mut s3 = CorpusTokenSynth::new((0..100).collect::<Vec<_>>(), 4, 0, "t", ids_text);
        assert_eq!(
            s3.sample_partial_tail_tokens(5, "seed-x"),
            vec![84, 85, 86, 87, 88]
        );
        // tail(64, 10, "call_turn_3")
        let mut s4 = CorpusTokenSynth::new((0..64).collect::<Vec<_>>(), 4, 0, "t", ids_text);
        assert_eq!(
            s4.sample_partial_tail_tokens(10, "call_turn_3"),
            vec![35, 36, 37, 38, 39, 40, 41, 42, 43, 44]
        );
    }

    /// Vectors captured from the Python oracle (ai-dynamo/aiperf @ 62510dc2b)
    /// for the whole hash-id prompt-synthesis mixin
    /// surface (`HashIdsPromptSynthesisMixin` inherited by
    /// `WekaTraceLoader`): `sample_partial_tail_tokens` (sha256-keyed tail),
    /// `_decode_block_tokens` (hash-id block windows, including the single
    /// Python-slice wrap and the full-width signed i128 identity), and
    /// `weka_prompt_compose.compose_weka_prompt_tokens` (empty / truncating /
    /// prefix-only layouts). The vectors use the integer corpus
    /// `list(range(corpus_size))`, the same
    /// corpus the other unit fixtures use. The fixture is committed, so a
    /// read failure is a broken path or a moved fixture and must fail the
    /// test rather than skip it: a skip would leave the parity claim
    /// unexercised while the suite still reports green.
    #[test]
    fn matches_oracle_hash_id_synthesis_vectors() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("tests/fixtures/agentx/hash_id_synthesis_oracle_62510dc2b.json");
        let raw = std::fs::read(&path).unwrap_or_else(|error| {
            panic!("read committed oracle fixture {}: {error}", path.display())
        });
        let doc: serde_json::Value = serde_json::from_slice(&raw).expect("fixture json");
        assert_eq!(
            doc["oracle_pin"].as_str(),
            Some("62510dc2b2d86a2d7a07be1a4eacdefb03369f89")
        );

        let corpus = |size: usize| -> Vec<u32> {
            (0..u32::try_from(size).expect("corpus size fits u32")).collect()
        };
        let tokens = |case: &serde_json::Value| -> Vec<u32> {
            case["tokens"]
                .as_array()
                .expect("tokens array")
                .iter()
                .map(|token| {
                    u32::try_from(token.as_u64().expect("token id")).expect("token id fits u32")
                })
                .collect()
        };
        // The oracle uses arbitrary-precision Python ints, so the widest vector
        // exceeds the JSON number range; the fixture carries decimal strings.
        let hash_ids = |case: &serde_json::Value| -> Vec<i128> {
            case["hash_ids"]
                .as_array()
                .expect("hash_ids array")
                .iter()
                .map(|id| id.as_str().expect("decimal string").parse().expect("i128"))
                .collect()
        };
        let usize_of = |case: &serde_json::Value, key: &str| -> usize {
            usize::try_from(
                case[key]
                    .as_u64()
                    .unwrap_or_else(|| panic!("missing {key}")),
            )
            .expect("fixture value fits usize")
        };

        let tails = doc["tails"].as_array().expect("tails");
        assert!(!tails.is_empty());
        for case in tails {
            let size = usize_of(case, "corpus_size");
            let n = usize_of(case, "n");
            let seed = case["seed"].as_str().expect("seed");
            let mut synth = CorpusTokenSynth::new(corpus(size), 1, 0, "", ids_text);
            let actual = synth.sample_partial_tail_tokens(n, seed);
            let oracle = tokens(case);
            assert_eq!(
                &actual[..oracle.len()],
                oracle,
                "oracle prefix corpus_size={size} n={n} seed={seed:?}"
            );
            if n > size {
                // The pinned oracle's non-wrapping slice is shorter here. Native
                // reconstruction requires exact input lengths, so repeat the corpus
                // for only the uncovered suffix while preserving its bytes as a prefix.
                let expected = (0..size as u32).cycle().take(n).collect::<Vec<_>>();
                assert_eq!(actual, expected, "exact native tail n={n} size={size}");
            } else {
                assert_eq!(
                    actual, oracle,
                    "tail corpus_size={size} n={n} seed={seed:?}"
                );
            }
        }

        let blocks = doc["blocks"].as_array().expect("blocks");
        assert!(!blocks.is_empty());
        for case in blocks {
            let size = usize_of(case, "corpus_size");
            let block_size = usize_of(case, "block_size") as i64;
            let base_seed = case["base_seed"].as_u64().expect("base_seed");
            let trace_id = case["trace_id"].as_str().expect("trace_id");
            let ids = hash_ids(case);
            let mut synth =
                CorpusTokenSynth::new(corpus(size), block_size, base_seed, trace_id, ids_text);
            assert_eq!(
                synth.decode_block_tokens(&ids),
                tokens(case),
                "blocks corpus_size={size} block_size={block_size} \
                 base_seed={base_seed} trace_id={trace_id:?} hash_ids={ids:?}"
            );
        }

        let composes = doc["composes"].as_array().expect("composes");
        assert!(!composes.is_empty());
        for case in composes {
            let size = usize_of(case, "corpus_size");
            let block_size = usize_of(case, "block_size") as i64;
            let base_seed = case["base_seed"].as_u64().expect("base_seed");
            let trace_id = case["trace_id"].as_str().expect("trace_id");
            let input_length = case["input_length"].as_i64().expect("input_length");
            let seed = case["seed"].as_str().expect("seed");
            let ids = hash_ids(case);
            // One synth backs both callbacks, as the oracle passes one loader's
            // bound methods; only one callback runs per layout except
            // prefix-only, where the stateless tail never touches the RNG.
            let synth = std::cell::RefCell::new(CorpusTokenSynth::new(
                corpus(size),
                block_size,
                base_seed,
                trace_id,
                ids_text,
            ));
            let got = compose_weka_prompt_tokens(
                &ids,
                input_length,
                |ids| synth.borrow_mut().decode_block_tokens(ids),
                |n, seed| synth.borrow_mut().sample_partial_tail_tokens(n, seed),
                seed,
            );
            assert_eq!(
                got,
                tokens(case),
                "compose corpus_size={size} block_size={block_size} \
                 input_length={input_length} hash_ids={ids:?}"
            );
        }
    }

    /// The AgentX corpus-equivalence gate: `dataset::coding::build_coding_corpus`
    /// must reproduce Python `CodingContentGenerator._tokenized_corpus` (the weka
    /// `coding` corpus) byte-for-byte at seed 42 with Qwen3-0.6B. Golden captured
    /// from the real Python generator. Skips when Qwen is not in the local HF cache.
    #[test]
    fn build_coding_corpus_matches_python_agentx_corpus() {
        let home = match std::env::var("HOME") {
            Ok(h) => h,
            Err(_) => return,
        };
        let base = format!("{home}/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots");
        let snap = match std::fs::read_dir(&base) {
            Ok(d) => d
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .find(|p| p.join("tokenizer.json").exists()),
            Err(_) => {
                eprintln!("skip: Qwen3-0.6B not in local HF cache");
                return;
            }
        };
        let snap = match snap {
            Some(s) => s,
            None => {
                eprintln!("skip: no Qwen snapshot with tokenizer.json");
                return;
            }
        };
        let tok = aiperf_core::tokenizers::HuggingFaceTokenizer::from_directory(&snap)
            .expect("load Qwen tokenizer");
        let corpus = crate::dataset::synthesis::coding::build_coding_corpus(&tok, 42)
            .expect("build coding corpus");
        assert_eq!(corpus.len(), 276439, "corpus length");
        assert_eq!(
            &corpus[..20],
            &[
                90, 515, 220, 330, 2829, 788, 330, 562, 756, 220, 330, 691, 788, 80505, 262, 330,
                17437, 788, 330, 69134
            ],
            "corpus prefix"
        );
        assert_eq!(
            &corpus[100000..100020],
            &[
                741, 262, 220, 20, 19, 1572, 262, 220, 20, 20, 2760, 3312, 707, 49304, 1193, 11,
                897, 25, 1140, 8
            ],
            "corpus mid"
        );
    }

    #[test]
    fn partial_tail_is_deterministic_and_sized() {
        let corpus: Vec<u32> = (0..100).collect();
        let mut s = CorpusTokenSynth::new(corpus, 4, 1, "t", ids_text);
        let a = s.sample_partial_tail_tokens(5, "seed-x");
        let b = s.sample_partial_tail_tokens(5, "seed-x");
        assert_eq!(a, b);
        assert_eq!(a.len(), 5);
        let c = s.sample_partial_tail_tokens(5, "seed-y");
        assert_ne!(a, c); // different seed -> different offset (overwhelmingly)

        let oversized = s.sample_partial_tail_tokens(235, "larger-than-corpus");
        let expected = (0..100).cycle().take(235).collect::<Vec<_>>();
        assert_eq!(oversized, expected);
    }
}
