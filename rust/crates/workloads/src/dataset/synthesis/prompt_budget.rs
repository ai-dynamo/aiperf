// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Composable synthetic prompt-length budget policies.
//!
//! A request wrapper — a chat template, or a cache-bust marker — adds tokens
//! around each synthesized prompt at request time. A [`PromptBudgetPolicy`]
//! reports that overhead per turn so the synthetic composer can shrink the
//! generated body and keep wire ISL equal to the configured length, mirroring
//! the oracle's `first_turn_isl_adjustment` / `subsequent_turn_isl_adjustment`
//! in the oracle composer base. Policies
//! compose additively through [`PromptBudget`]; the default budget deducts
//! nothing (pinned ai-dynamo/aiperf @ ea6756d171).

use std::fmt;
use std::sync::Arc;

use aiperf_core::model::exchange::TextTokenizer;
use serde_json::json;

/// Tokens a request wrapper adds around one synthetic turn's prompt.
pub trait PromptBudgetPolicy: fmt::Debug + Send + Sync {
    /// Overhead tokens charged to the turn at `turn_index` (0 = first turn).
    fn overhead_tokens(&self, turn_index: usize) -> usize;
}

/// Additive composition of [`PromptBudgetPolicy`] values.
#[derive(Debug, Clone, Default)]
pub struct PromptBudget {
    policies: Vec<Arc<dyn PromptBudgetPolicy>>,
}

impl PromptBudget {
    /// Add one more policy to the budget.
    #[must_use]
    pub fn with(mut self, policy: Arc<dyn PromptBudgetPolicy>) -> Self {
        self.policies.push(policy);
        self
    }

    /// Total overhead charged to the turn at `turn_index`.
    pub fn overhead_tokens(&self, turn_index: usize) -> usize {
        self.policies
            .iter()
            .map(|policy| policy.overhead_tokens(turn_index))
            .sum()
    }
}

/// Chat-template wrapping overhead: a per-request fixed cost (generation
/// prompt suffix) charged to the first turn plus a per-message wrap (role
/// header and end-of-turn marker) charged to every turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChatTemplateOverhead {
    /// Per-request fixed tokens, excluding the server's special tokens.
    pub per_request_fixed: usize,
    /// Average per-message wrap tokens.
    pub per_message_wrap: usize,
}

/// The oracle's `_CHAT_TEMPLATE_PROBE_SAMPLES`.
const CHAT_TEMPLATE_PROBE_SAMPLES: [&str; 3] = [
    "Hello, how are you today?",
    "Could you write a Python function to reverse a string?",
    "What's the difference between TCP and UDP in networking?",
];

impl ChatTemplateOverhead {
    /// Estimate the overhead the oracle way (`_estimate_chat_template_overheads`,
    /// the oracle's composer base): render one and three messages per
    /// probe sample, derive `avg_wrap = (triple - single - 2 * bare) / 2` and
    /// `fixed = single - bare - avg_wrap - special_tokens`, and round the means.
    ///
    /// Returns `None` (no compensation) when the tokenizer has no chat
    /// template, a render fails, or any probe yields a negative component.
    pub fn estimate(tokenizer: &dyn TextTokenizer) -> Option<Self> {
        Self::estimate_with(tokenizer, |messages| {
            tokenizer.apply_chat_template(messages, true)
        })
        .ok()
        .flatten()
    }

    /// Estimate wrapping overhead using only the supplied rendering instant.
    ///
    /// Unlike native best-effort accounting, strict hosted preparation preserves
    /// rendering errors and never calls the tokenizer's ambient-time API.
    pub fn estimate_at(
        tokenizer: &dyn TextTokenizer,
        at: std::time::SystemTime,
    ) -> aiperf_core::model::exchange::TokenizerResult<Option<Self>> {
        Self::estimate_with(tokenizer, |messages| {
            tokenizer.encode_prompt_template(messages, true, at)
        })
    }

    fn estimate_with(
        tokenizer: &dyn TextTokenizer,
        render: impl Fn(
            &[serde_json::Value],
        ) -> aiperf_core::model::exchange::TokenizerResult<Option<Vec<u32>>>,
    ) -> aiperf_core::model::exchange::TokenizerResult<Option<Self>> {
        let special = tokenizer.num_special_tokens_to_add() as f64;
        let mut fixed_costs = Vec::with_capacity(CHAT_TEMPLATE_PROBE_SAMPLES.len());
        let mut wrap_costs = Vec::with_capacity(CHAT_TEMPLATE_PROBE_SAMPLES.len());
        for sample in CHAT_TEMPLATE_PROBE_SAMPLES {
            let Some(single) = render(&[json!({"role": "user", "content": sample})])? else {
                return Ok(None);
            };
            let Some(triple) = render(&[
                json!({"role": "user", "content": sample}),
                json!({"role": "assistant", "content": sample}),
                json!({"role": "user", "content": sample}),
            ])?
            else {
                return Ok(None);
            };
            let single = single.len() as f64;
            let triple = triple.len() as f64;
            let bare = tokenizer.encode(sample)?.len() as f64;
            let wrap = (triple - single - 2.0 * bare) / 2.0;
            let fixed = single - bare - wrap - special;
            if wrap < 0.0 || fixed < 0.0 {
                return Ok(None);
            }
            wrap_costs.push(wrap);
            fixed_costs.push(fixed);
        }
        let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
        // Python `round` ties to even.
        Ok(Some(Self {
            per_request_fixed: mean(&fixed_costs).round_ties_even() as usize,
            per_message_wrap: mean(&wrap_costs).round_ties_even() as usize,
        }))
    }
}

impl PromptBudgetPolicy for ChatTemplateOverhead {
    fn overhead_tokens(&self, turn_index: usize) -> usize {
        if turn_index == 0 {
            self.per_request_fixed + self.per_message_wrap
        } else {
            self.per_message_wrap
        }
    }
}

/// Cache-bust marker overhead: the marker text a request carries on top of the
/// synthetic body.
///
/// Only the first user turn can carry a marker (the oracle's
/// `_first_turn_cache_bust_marker_tokens`), so the whole cost is charged to
/// turn 0. A `SYSTEM_*` marker that lands on a system message is not charged
/// here at all — the synthetic shared system prompt is regenerated shorter
/// instead, so the marker replaces body tokens rather than adding to them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheBustMarkerOverhead {
    /// Tokens the marker adds to the first user turn.
    pub first_turn_tokens: usize,
}

impl PromptBudgetPolicy for CacheBustMarkerOverhead {
    fn overhead_tokens(&self, turn_index: usize) -> usize {
        if turn_index == 0 {
            self.first_turn_tokens
        } else {
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_template_overhead_charges_fixed_cost_to_the_first_turn_only() {
        let overhead = ChatTemplateOverhead {
            per_request_fixed: 3,
            per_message_wrap: 5,
        };
        assert_eq!(overhead.overhead_tokens(0), 8);
        assert_eq!(overhead.overhead_tokens(1), 5);
        assert_eq!(overhead.overhead_tokens(7), 5);
    }

    #[test]
    fn budgets_compose_additively_and_default_to_zero() {
        #[derive(Debug)]
        struct Constant(usize);
        impl PromptBudgetPolicy for Constant {
            fn overhead_tokens(&self, _turn_index: usize) -> usize {
                self.0
            }
        }
        assert_eq!(PromptBudget::default().overhead_tokens(0), 0);
        let budget = PromptBudget::default()
            .with(Arc::new(ChatTemplateOverhead {
                per_request_fixed: 3,
                per_message_wrap: 5,
            }))
            .with(Arc::new(Constant(2)));
        assert_eq!(budget.overhead_tokens(0), 10);
        assert_eq!(budget.overhead_tokens(1), 7);
    }

    #[test]
    fn cache_bust_marker_overhead_is_charged_to_the_first_turn_only() {
        let overhead = CacheBustMarkerOverhead {
            first_turn_tokens: 6,
        };
        assert_eq!(overhead.overhead_tokens(0), 6);
        assert_eq!(overhead.overhead_tokens(1), 0);
        assert_eq!(overhead.overhead_tokens(9), 0);
        assert_eq!(PromptBudget::default().overhead_tokens(0), 0);
        let budget = PromptBudget::default().with(Arc::new(overhead));
        assert_eq!(budget.overhead_tokens(0), 6);
        assert_eq!(budget.overhead_tokens(1), 0);
    }

    #[test]
    fn strict_overhead_estimation_never_uses_ambient_template_rendering() {
        struct FixedInstantTokenizer;
        impl TextTokenizer for FixedInstantTokenizer {
            fn encode(
                &self,
                _text: &str,
            ) -> aiperf_core::model::exchange::TokenizerResult<Vec<u32>> {
                Ok(vec![1; 10])
            }
            fn decode(
                &self,
                _ids: &[u32],
            ) -> aiperf_core::model::exchange::TokenizerResult<String> {
                Ok(String::new())
            }
            fn bos_token_id(&self) -> Option<u32> {
                None
            }
            fn eos_token_id(&self) -> Option<u32> {
                None
            }
            fn name(&self) -> &str {
                "fixed-instant"
            }
            fn apply_chat_template(
                &self,
                _messages: &[serde_json::Value],
                _generation: bool,
            ) -> aiperf_core::model::exchange::TokenizerResult<Option<Vec<u32>>> {
                panic!("hosted overhead must not call ambient-time rendering")
            }
            fn encode_prompt_template(
                &self,
                messages: &[serde_json::Value],
                generation: bool,
                at: std::time::SystemTime,
            ) -> aiperf_core::model::exchange::TokenizerResult<Option<Vec<u32>>> {
                assert!(generation);
                assert_eq!(at, std::time::UNIX_EPOCH);
                Ok(Some(vec![1; messages.len() * 12 + 3]))
            }
        }
        assert_eq!(
            ChatTemplateOverhead::estimate_at(&FixedInstantTokenizer, std::time::UNIX_EPOCH)
                .unwrap(),
            Some(ChatTemplateOverhead {
                per_request_fixed: 3,
                per_message_wrap: 2
            })
        );
        println!(
            "hosted template overhead: supplied epoch only; fixed=3 wrap=2; ambient renderer is a panic trap"
        );
    }

    #[test]
    fn templateless_tokenizers_get_no_compensation() {
        let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
        assert_eq!(ChatTemplateOverhead::estimate(&tokenizer), None);
    }
}
