// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic per-conversation cache-bust marker builder, ported from the
//! Python AIPerf implementation.
//!
//! The same `(benchmark_id, recycle_pass, trajectory_index, trace_id)` always
//! yields the same digest (reproducible across reruns). The marker is a property
//! of a trajectory tree: the first member to resolve mints it, every other member
//! reuses the stored value (idempotent via a ledger). Position controls only
//! whitespace placement, not the digest.

use std::collections::HashMap;

use sha2::{Digest, Sha256};

/// Where the cache-bust marker is placed (Python `CacheBustTarget`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheBustTarget {
    /// No marker.
    None,
    /// Prepended to the system prefix.
    SystemPrefix,
    /// Appended to the system prefix.
    SystemSuffix,
    /// Prepended to the first turn.
    FirstTurnPrefix,
    /// Appended to the first turn.
    FirstTurnSuffix,
    /// Constant marker applied only during warmup at the system message.
    WarmupIsolationSystem,
    /// Constant marker applied only during warmup at the first user turn.
    WarmupIsolationFirstTurn,
}

impl CacheBustTarget {
    /// The oracle's snake_case value (`CacheBustTarget`), used by
    /// the raw-record `cache_bust_target` export field. All seven spellings,
    /// including both warmup-isolation variants, exist at the pinned oracle
    /// (verified by execution) and are stamped on
    /// credits issued under such a target (pinned ai-dynamo/aiperf @ 62510dc2b).
    pub const fn as_snake_str(self) -> &'static str {
        match self {
            CacheBustTarget::None => "none",
            CacheBustTarget::SystemPrefix => "system_prefix",
            CacheBustTarget::SystemSuffix => "system_suffix",
            CacheBustTarget::FirstTurnPrefix => "first_turn_prefix",
            CacheBustTarget::FirstTurnSuffix => "first_turn_suffix",
            CacheBustTarget::WarmupIsolationSystem => "warmup_isolation_system",
            CacheBustTarget::WarmupIsolationFirstTurn => "warmup_isolation_first_turn",
        }
    }

    fn is_prefix(self) -> bool {
        matches!(
            self,
            CacheBustTarget::SystemPrefix | CacheBustTarget::FirstTurnPrefix
        )
    }

    /// Whether the marker lands on the first user-role message (oracle
    /// `_apply_cache_bust`: FIRST_TURN_* and
    /// WARMUP_ISOLATION_FIRST_TURN fall through to
    /// `_inject_marker_at_first_user`) rather than the system prefix (the
    /// SYSTEM_* / WARMUP_ISOLATION_SYSTEM targets).
    pub fn marks_first_user_turn(self) -> bool {
        matches!(
            self,
            CacheBustTarget::FirstTurnPrefix
                | CacheBustTarget::FirstTurnSuffix
                | CacheBustTarget::WarmupIsolationFirstTurn
        )
    }
}

/// A run-source marker carried intact from issuance to request materialization.
///
/// Workers consume the resolved text; they do not derive a new digest from
/// worker-local counters or request arrival order.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CacheBustMarker {
    /// Destination and phase policy selected by the source.
    pub target: CacheBustTarget,
    /// Exact prefix or suffix, including its separator whitespace. Immutable
    /// backing is shared across issuance, lease inventory and executing turns.
    pub text: std::sync::Arc<str>,
}

impl CacheBustMarker {
    /// Return dispatch text only in phases covered by this marker's policy.
    pub fn text_for_phase(
        &self,
        phase: crate::model::exchange::credit::CreditPhase,
    ) -> Option<&str> {
        if self.target == CacheBustTarget::None
            || (matches!(
                self.target,
                CacheBustTarget::WarmupIsolationSystem | CacheBustTarget::WarmupIsolationFirstTurn
            ) && phase != crate::model::exchange::credit::CreditPhase::Warmup)
        {
            None
        } else {
            Some(&self.text)
        }
    }
}

const DIGEST_LEN: usize = 12; // 12 hex chars = 48 bits
const SUFFIX_SEP: &str = "::";

/// Distinct markers the token-cost estimator averages over (Python
/// `_MARKER_TOKEN_SAMPLES`).
pub const MARKER_TOKEN_SAMPLES: usize = 8;

/// Strip any descendant suffix (`::sa:`/`::fa:`/`::aux:`/`::wg:`) to the root
/// trace id by cutting at the first `::`.
/// Every member of a trajectory tree shares one base trace id.
pub fn base_trace_id(conversation_id: &str) -> &str {
    conversation_id
        .split(SUFFIX_SEP)
        .next()
        .unwrap_or(conversation_id)
}

/// Render the marker text for the given inputs and target position (Python
/// `build_cache_bust_marker`). `None` when the target is `None`.
pub fn build_cache_bust_marker(
    benchmark_id: &str,
    recycle_pass: i64,
    trajectory_index: i64,
    trace_id: &str,
    target: CacheBustTarget,
) -> Option<String> {
    if target == CacheBustTarget::None {
        return None;
    }
    if matches!(
        target,
        CacheBustTarget::WarmupIsolationSystem | CacheBustTarget::WarmupIsolationFirstTurn
    ) {
        return Some("[warmup]\n\n".to_string());
    }
    let unique = format!("{benchmark_id}:{recycle_pass}:{trajectory_index}:{trace_id}");
    let digest = Sha256::digest(unique.as_bytes());
    // First DIGEST_LEN hex chars = first DIGEST_LEN/2 digest bytes.
    let hex: String = digest
        .iter()
        .take(DIGEST_LEN / 2)
        .map(|b| format!("{b:02x}"))
        .collect();
    let rid = format!("[rid:{hex}]");
    if target.is_prefix() {
        Some(format!("{rid}\n\n"))
    } else {
        Some(format!("\n\n{rid}"))
    }
}

/// Return the lowercase hexadecimal digest inside a RID marker.
///
/// Constant warmup-isolation markers and other marker text return `None`.
pub fn rid_digest(marker: &str) -> Option<&str> {
    let start = marker.find("[rid:")? + "[rid:".len();
    let tail = marker.get(start..)?;
    let end = tail.find(']')?;
    let digest = tail.get(..end)?;
    (!digest.is_empty()
        && digest
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)))
    .then_some(digest)
}

/// Average token count of the cache-bust marker for `target` (Python
/// `estimate_marker_token_cost`).
///
/// Tokenizes `samples` distinct markers — the same `"estimator"` inputs the
/// oracle uses — and rounds the mean to an integer with Python's ties-to-even
/// `round`. The 12-hex digest dominates the variance for RID targets, so a
/// handful of samples is enough.
///
/// Returns `0` for [`CacheBustTarget::None`] and for the
/// `WARMUP_ISOLATION_*` targets: their marker is injected only during warmup,
/// and profiling credits carry no marker, so there is no profiling-phase token
/// cost to budget. `samples == 0` also yields `0` (no estimate) rather than the
/// oracle's `ZeroDivisionError`; no caller passes it.
pub fn estimate_marker_token_cost(
    target: CacheBustTarget,
    tokenizer: &dyn crate::model::exchange::traits::TextTokenizer,
    samples: usize,
) -> crate::model::exchange::error::TokenizerResult<usize> {
    if target == CacheBustTarget::None
        || matches!(
            target,
            CacheBustTarget::WarmupIsolationSystem | CacheBustTarget::WarmupIsolationFirstTurn
        )
        || samples == 0
    {
        return Ok(0);
    }
    let mut total = 0_usize;
    for index in 0..samples {
        let index = i64::try_from(index).map_err(|_| {
            crate::model::exchange::error::TokenizerError::Encode(
                "cache-bust marker sample index exceeds i64".into(),
            )
        })?;
        let marker = build_cache_bust_marker(
            "estimator",
            index,
            index,
            &format!("estimator-{index}"),
            target,
        )
        .ok_or_else(|| {
            crate::model::exchange::error::TokenizerError::Encode(
                "cache-bust marker estimator produced no marker".into(),
            )
        })?;
        total += tokenizer.encode(&marker)?.len();
    }
    Ok((total as f64 / samples as f64).round_ties_even() as usize)
}

/// The per-run cache-bust ledger (Python duck-typed ledger): the minted marker
/// per tree and the recycle-pass counter per base trace id.
#[derive(Debug, Default)]
pub struct CacheBustLedger {
    /// `root_correlation_id` -> resolved marker (`None` recorded explicitly).
    pub session_marker: HashMap<String, Option<String>>,
    /// base trace id -> recycle pass counter.
    pub recycle_pass: HashMap<String, i64>,
}

/// Resolve the cache-bust marker for a trajectory TREE, idempotently (Python
/// `resolve_tree_marker`). The first member mints it (bumping `recycle_pass`
/// once); every other member reuses the stored value.
pub fn resolve_tree_marker(
    ledger: &mut CacheBustLedger,
    root_correlation_id: &str,
    benchmark_id: &str,
    trajectory_index: i64,
    conversation_id: &str,
    target: CacheBustTarget,
) -> Option<String> {
    if let Some(existing) = ledger.session_marker.get(root_correlation_id) {
        return existing.clone();
    }
    if target == CacheBustTarget::None {
        ledger
            .session_marker
            .insert(root_correlation_id.to_string(), None);
        return None;
    }
    let base = base_trace_id(conversation_id).to_string();
    let new_pass = ledger.recycle_pass.get(&base).copied().unwrap_or(-1) + 1;
    ledger.recycle_pass.insert(base.clone(), new_pass);
    let marker = build_cache_bust_marker(benchmark_id, new_pass, trajectory_index, &base, target);
    ledger
        .session_marker
        .insert(root_correlation_id.to_string(), marker.clone());
    marker
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolved_markers_preserve_bytes_and_gate_warmup_isolation() {
        use crate::model::exchange::credit::CreditPhase;

        for target in [
            CacheBustTarget::SystemPrefix,
            CacheBustTarget::SystemSuffix,
            CacheBustTarget::FirstTurnPrefix,
            CacheBustTarget::FirstTurnSuffix,
            CacheBustTarget::WarmupIsolationSystem,
            CacheBustTarget::WarmupIsolationFirstTurn,
        ] {
            let marker = CacheBustMarker {
                target,
                text: build_cache_bust_marker("cache-probe", 0, 0, "c0", target)
                    .unwrap()
                    .into(),
            };
            assert_eq!(
                marker.text_for_phase(CreditPhase::Warmup),
                Some(marker.text.as_ref())
            );
            let warmup_only = matches!(
                target,
                CacheBustTarget::WarmupIsolationSystem | CacheBustTarget::WarmupIsolationFirstTurn
            );
            assert_eq!(
                marker.text_for_phase(CreditPhase::Profiling),
                (!warmup_only).then_some(marker.text.as_ref())
            );
            let decoded: CacheBustMarker =
                serde_json::from_slice(&serde_json::to_vec(&marker).unwrap()).unwrap();
            assert_eq!(decoded, marker);
            let mut credit = crate::model::exchange::credit::IssuedCredit::from_fields(
                0,
                0,
                uuid::Uuid::nil(),
                "c0".into(),
                "s0".into(),
                "s0".into(),
                0,
                2,
                1,
                Some(1),
                1,
                None,
                None,
                0,
                None,
                None,
                crate::model::exchange::credit::TurnAccounting::Session,
            );
            assert!(credit.to_identity().cache_bust.is_none());
            credit.cache_bust = Some(marker.clone());
            assert_eq!(credit.to_identity().cache_bust, Some(marker));
        }
        let disabled = CacheBustMarker {
            target: CacheBustTarget::None,
            text: String::new().into(),
        };
        assert!(disabled.text_for_phase(CreditPhase::Warmup).is_none());
        assert!(disabled.text_for_phase(CreditPhase::Profiling).is_none());
    }

    #[test]
    fn resolved_marker_clones_share_backing_without_changing_serialized_text() {
        let marker = CacheBustMarker {
            target: CacheBustTarget::SystemPrefix,
            text: "[rid:012345abcdef]\n\n".into(),
        };
        let cloned = marker.clone();
        assert!(std::sync::Arc::ptr_eq(&marker.text, &cloned.text));
        assert_eq!(
            serde_json::to_value(&marker).unwrap(),
            serde_json::json!({
                "target": "system_prefix", "text": "[rid:012345abcdef]\n\n"
            })
        );
    }

    #[test]
    fn snake_str_matches_the_oracle_enum_values() {
        assert_eq!(CacheBustTarget::None.as_snake_str(), "none");
        assert_eq!(
            CacheBustTarget::SystemPrefix.as_snake_str(),
            "system_prefix"
        );
        assert_eq!(
            CacheBustTarget::SystemSuffix.as_snake_str(),
            "system_suffix"
        );
        assert_eq!(
            CacheBustTarget::FirstTurnPrefix.as_snake_str(),
            "first_turn_prefix"
        );
        assert_eq!(
            CacheBustTarget::FirstTurnSuffix.as_snake_str(),
            "first_turn_suffix"
        );
        // Warmup-isolation variants serialize under the pinned oracle's snake
        // spellings (both exist at the pinned oracle @ 62510dc2b, verified by execution).
        assert_eq!(
            CacheBustTarget::WarmupIsolationSystem.as_snake_str(),
            "warmup_isolation_system"
        );
        assert_eq!(
            CacheBustTarget::WarmupIsolationFirstTurn.as_snake_str(),
            "warmup_isolation_first_turn"
        );
    }

    #[test]
    fn matches_python_golden_markers() {
        // build_cache_bust_marker("bench1", 0, 3, "trace_x", <target>).
        assert_eq!(
            build_cache_bust_marker("bench1", 0, 3, "trace_x", CacheBustTarget::FirstTurnPrefix),
            Some("[rid:b7fa20d59cf9]\n\n".to_string())
        );
        assert_eq!(
            build_cache_bust_marker("bench1", 0, 3, "trace_x", CacheBustTarget::SystemSuffix),
            Some("\n\n[rid:b7fa20d59cf9]".to_string())
        );
        assert_eq!(
            build_cache_bust_marker("b", 0, 0, "t", CacheBustTarget::None),
            None
        );
    }

    #[test]
    fn rid_digest_extracts_only_a_lowercase_rid_marker_digest() {
        for target in [
            CacheBustTarget::SystemPrefix,
            CacheBustTarget::SystemSuffix,
            CacheBustTarget::FirstTurnPrefix,
            CacheBustTarget::FirstTurnSuffix,
        ] {
            let marker = build_cache_bust_marker("bench-1", 2, 3, "trace_a", target).unwrap();
            let digest = rid_digest(&marker).unwrap();
            assert_eq!(digest.len(), 12);
            assert!(marker.contains(&format!("[rid:{digest}]")));
        }
        for marker in ["[warmup]\n\n", "no marker", "[rid:ABCDEF]", "[rid:]"] {
            assert_eq!(rid_digest(marker), None, "{marker}");
        }
    }

    #[test]
    fn warmup_isolation_targets_use_constant_marker() {
        assert_eq!(
            build_cache_bust_marker(
                "bench-a",
                7,
                3,
                "trace-a",
                CacheBustTarget::WarmupIsolationSystem,
            ),
            Some("[warmup]\n\n".to_string())
        );
        assert_eq!(
            build_cache_bust_marker(
                "bench-b",
                0,
                99,
                "trace-b",
                CacheBustTarget::WarmupIsolationFirstTurn,
            ),
            Some("[warmup]\n\n".to_string())
        );
    }

    #[test]
    fn base_trace_id_strips_descendant_suffix() {
        assert_eq!(base_trace_id("trace_x::sa:agent_001"), "trace_x");
        assert_eq!(base_trace_id("trace_x::fa:003"), "trace_x");
        assert_eq!(base_trace_id("trace_x"), "trace_x");
    }

    #[test]
    fn ledger_mints_once_per_tree_and_bumps_pass() {
        let mut ledger = CacheBustLedger::default();
        let m1 = resolve_tree_marker(
            &mut ledger,
            "root1",
            "bench",
            0,
            "trace_x::sa:a",
            CacheBustTarget::FirstTurnPrefix,
        );
        // Second member of the same tree reuses the stored marker.
        let m2 = resolve_tree_marker(
            &mut ledger,
            "root1",
            "bench",
            0,
            "trace_x",
            CacheBustTarget::FirstTurnPrefix,
        );
        assert_eq!(m1, m2);
        assert_eq!(ledger.recycle_pass["trace_x"], 0);
        // A new tree on the same base bumps the recycle pass to 1.
        resolve_tree_marker(
            &mut ledger,
            "root2",
            "bench",
            1,
            "trace_x",
            CacheBustTarget::FirstTurnPrefix,
        );
        assert_eq!(ledger.recycle_pass["trace_x"], 1);
    }

    /// One token per four characters, rounded up — the oracle's
    /// `_FakeTokenizer` in `tests/unit/timing/strategies/test_cache_bust.py`.
    struct QuarterTokenizer;

    impl crate::model::exchange::traits::TextTokenizer for QuarterTokenizer {
        fn encode(&self, text: &str) -> crate::model::exchange::error::TokenizerResult<Vec<u32>> {
            Ok(vec![0; text.len().div_ceil(4)])
        }

        fn decode(&self, _ids: &[u32]) -> crate::model::exchange::error::TokenizerResult<String> {
            Ok(String::new())
        }

        fn bos_token_id(&self) -> Option<u32> {
            None
        }

        fn eos_token_id(&self) -> Option<u32> {
            None
        }

        fn name(&self) -> &str {
            "quarter"
        }
    }

    /// Records how many times it was asked to encode.
    struct CountingTokenizer(std::sync::atomic::AtomicUsize);

    impl crate::model::exchange::traits::TextTokenizer for CountingTokenizer {
        fn encode(&self, text: &str) -> crate::model::exchange::error::TokenizerResult<Vec<u32>> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(vec![0; text.len()])
        }

        fn decode(&self, _ids: &[u32]) -> crate::model::exchange::error::TokenizerResult<String> {
            Ok(String::new())
        }

        fn bos_token_id(&self) -> Option<u32> {
            None
        }

        fn eos_token_id(&self) -> Option<u32> {
            None
        }

        fn name(&self) -> &str {
            "counting"
        }
    }

    /// Alternates 5 and 6 tokens so the mean is exactly 5.5.
    struct JitterTokenizer(std::sync::atomic::AtomicUsize);

    impl crate::model::exchange::traits::TextTokenizer for JitterTokenizer {
        fn encode(&self, _text: &str) -> crate::model::exchange::error::TokenizerResult<Vec<u32>> {
            let n = self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(vec![0; if n.is_multiple_of(2) { 5 } else { 6 }])
        }

        fn decode(&self, _ids: &[u32]) -> crate::model::exchange::error::TokenizerResult<String> {
            Ok(String::new())
        }

        fn bos_token_id(&self) -> Option<u32> {
            None
        }

        fn eos_token_id(&self) -> Option<u32> {
            None
        }

        fn name(&self) -> &str {
            "jitter"
        }
    }

    /// Oracle `test_estimate_marker_token_cost_none_returns_zero`.
    #[test]
    fn marker_token_cost_is_zero_for_none() {
        assert_eq!(
            estimate_marker_token_cost(CacheBustTarget::None, &QuarterTokenizer, 8).unwrap(),
            0
        );
    }

    /// Oracle `test_estimate_marker_token_cost_positive_for_active_targets`: a
    /// RID marker is 20 characters (`[rid:` + 12 hex + `]` = 18, plus the two
    /// separator newlines), so the quarter tokenizer charges exactly 5.
    #[test]
    fn marker_token_cost_matches_the_oracle_for_every_rid_target() {
        for target in [
            CacheBustTarget::SystemPrefix,
            CacheBustTarget::SystemSuffix,
            CacheBustTarget::FirstTurnPrefix,
            CacheBustTarget::FirstTurnSuffix,
        ] {
            assert_eq!(
                estimate_marker_token_cost(target, &QuarterTokenizer, MARKER_TOKEN_SAMPLES)
                    .unwrap(),
                5,
                "{target:?}"
            );
        }
    }

    /// Oracle `test_estimate_marker_token_cost_warmup_isolation_returns_zero`:
    /// the warmup marker is never on a profiling request, so it is never
    /// tokenized at all.
    #[test]
    fn marker_token_cost_is_zero_and_untokenized_for_warmup_isolation() {
        for target in [
            CacheBustTarget::WarmupIsolationSystem,
            CacheBustTarget::WarmupIsolationFirstTurn,
        ] {
            let tokenizer = CountingTokenizer(Default::default());
            assert_eq!(
                estimate_marker_token_cost(target, &tokenizer, 8).unwrap(),
                0
            );
            assert_eq!(
                tokenizer.0.load(std::sync::atomic::Ordering::Relaxed),
                0,
                "{target:?} must not be tokenized"
            );
        }
    }

    /// Oracle `test_estimate_marker_token_cost_averages_across_samples`: one
    /// encode per sample, so the result is a real mean.
    #[test]
    fn marker_token_cost_averages_over_the_requested_sample_count() {
        let tokenizer = CountingTokenizer(Default::default());
        estimate_marker_token_cost(CacheBustTarget::SystemPrefix, &tokenizer, 4).unwrap();
        assert_eq!(tokenizer.0.load(std::sync::atomic::Ordering::Relaxed), 4);
    }

    /// Oracle `test_estimate_marker_token_cost_rounds_to_int`: 5,6,5,6,… has
    /// mean 5.5, and Python's `round` ties to even, so the cost is 6.
    #[test]
    fn marker_token_cost_rounds_ties_to_even() {
        let tokenizer = JitterTokenizer(Default::default());
        assert_eq!(
            estimate_marker_token_cost(CacheBustTarget::SystemPrefix, &tokenizer, 8).unwrap(),
            6
        );
    }

    /// The estimator tokenizes exactly the markers the oracle's
    /// `estimate_marker_token_cost` builds: `benchmark_id="estimator"`,
    /// `recycle_pass=i`, `trajectory_index=i`, `trace_id="estimator-{i}"`.
    #[test]
    fn marker_token_cost_samples_the_oracle_estimator_markers() {
        struct Capture(std::sync::Mutex<Vec<String>>);

        impl crate::model::exchange::traits::TextTokenizer for Capture {
            fn encode(
                &self,
                text: &str,
            ) -> crate::model::exchange::error::TokenizerResult<Vec<u32>> {
                self.0.lock().unwrap().push(text.to_owned());
                Ok(vec![0])
            }

            fn decode(
                &self,
                _ids: &[u32],
            ) -> crate::model::exchange::error::TokenizerResult<String> {
                Ok(String::new())
            }

            fn bos_token_id(&self) -> Option<u32> {
                None
            }

            fn eos_token_id(&self) -> Option<u32> {
                None
            }

            fn name(&self) -> &str {
                "capture"
            }
        }

        let tokenizer = Capture(std::sync::Mutex::new(Vec::new()));
        estimate_marker_token_cost(CacheBustTarget::FirstTurnSuffix, &tokenizer, 3).unwrap();
        let captured = tokenizer.0.into_inner().unwrap();
        let expected: Vec<String> = (0..3)
            .map(|index| {
                build_cache_bust_marker(
                    "estimator",
                    index,
                    index,
                    &format!("estimator-{index}"),
                    CacheBustTarget::FirstTurnSuffix,
                )
                .unwrap()
            })
            .collect();
        assert_eq!(captured, expected);
        assert!(
            captured
                .iter()
                .all(|marker| marker.starts_with("\n\n[rid:"))
        );
    }
}
