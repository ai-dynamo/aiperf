// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Official-style MMLU-Pro A-J answer grader.
//!
//! MMLU-Pro extraction adapts the official repository's three tiers:
//! `extract_answer`, `extract_again`, and `extract_final`,
//! plus its A-J choice range. Native explicit choices
//! require a word end (allowing underscore emphasis closers), so this is not
//! universally score-comparable to the official or pinned Python extraction.

use regex::Regex;

use crate::accuracy::GraderError;
use aiperf_core::model::metrics::accuracy::GradingResult;
use async_trait::async_trait;

use super::pystr;
use crate::accuracy::Grader;

/// Official-style MMLU-Pro A-J answer grader.
#[derive(Debug)]
pub struct MmluProGrader {
    primary: Regex,
    answer_label: Regex,
}

impl MmluProGrader {
    /// Builds the precompiled grader.
    pub fn new() -> Self {
        Self {
            primary: crate::literal_regex::literal_regex(r"answer is \(?([A-J])\)?"),
            answer_label: crate::literal_regex::literal_regex(r"[aA]nswer:[\s\x1c-\x1f]*([A-J])"),
        }
    }

    /// The oracle's `_extract`: returns `(answer, unparsed)`.
    ///
    /// A bare single A-J letter on the first line is a clean parse; otherwise the
    /// shared whole-text cascade runs (tier 1 `"answer is (X)"` last valid match is
    /// clean; `"Answer: X"` and last-standalone are fallbacks). No `**` stripping
    /// and no ground-truth validation. Explicit tiers select the last valid choice
    /// under the native word-end rule, not every Python prefix match.
    fn extract(&self, response_text: &str) -> (String, bool) {
        let first_line = pystr::strip(
            response_text
                .split_once('\n')
                .map_or(response_text, |(line, _)| line),
        );
        if first_line.chars().count() == 1
            && first_line
                .chars()
                .next()
                .is_some_and(|c| ('A'..='J').contains(&c))
        {
            return (first_line.to_string(), false);
        }
        if let Some(letter) = pystr::last_choice_capture(&self.primary, response_text) {
            return (letter.to_string(), false);
        }
        if let Some(letter) = pystr::last_choice_capture(&self.answer_label, response_text) {
            return (letter.to_string(), true);
        }
        if let Some(letter) = pystr::standalone_letters(response_text, 'J').last() {
            return (letter.to_string(), true);
        }
        (String::new(), true)
    }
}

impl Default for MmluProGrader {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait(?Send)]
impl Grader for MmluProGrader {
    fn name(&self) -> &'static str {
        "mmlu-pro"
    }

    fn export_name(&self) -> &'static str {
        "mmlu_pro"
    }

    async fn grade(
        &self,
        response_text: &str,
        ground_truth: &str,
    ) -> Result<GradingResult, GraderError> {
        // The Python reference performs no ground-truth range validation; it just
        // compares the extracted letter to the stripped gold.
        let (pred, unparsed) = self.extract(response_text);
        let gold = pystr::strip(ground_truth);
        let correct = pred == gold && !pred.is_empty();
        // Reasoning is authored byte-for-byte like the oracle's `grade`, including
        // Python's capitalized `True`/`False` for the trailing match flag.
        let reasoning = format!(
            "extracted '{pred}'{}; ground_truth '{gold}'; match={}",
            if unparsed { " (fallback)" } else { "" },
            if correct { "True" } else { "False" }
        );
        Ok(GradingResult {
            correct,
            unparsed,
            confidence: Some(if correct { 1.0 } else { 0.0 }),
            extracted: Some(pred),
            ground_truth: Some(gold.to_string()),
            reasoning: Some(reasoning),
        })
    }
}

#[cfg(test)]
mod tests {
    use aiperf_core::model::metrics::accuracy::GradingResult;

    use super::MmluProGrader;
    use crate::accuracy::Grader;

    async fn grade(text: &str, gold: &str) -> GradingResult {
        MmluProGrader::new().grade(text, gold).await.unwrap()
    }

    #[tokio::test]
    async fn underscore_closers_are_not_word_suffixes() {
        for text in [
            "_The answer is B_",
            "__The answer is B__",
            "__Answer: B__",
            "Answer: B_",
            "The answer is B_",
            "The answer is B_{1}",
        ] {
            let result = grade(text, "B").await;
            assert!(result.correct, "{text}");
            assert_eq!(result.extracted.as_deref(), Some("B"), "{text}");
        }
        for text in [
            "The answer is B__init__",
            "Answer: B_1",
            "The answer is Algebra",
            "Answer: B选项",
            "The answer is Bです。",
            "The answer is B한글",
        ] {
            let result = grade(text, "B").await;
            assert!(!result.correct, "{text}");
        }
    }

    #[tokio::test]
    async fn explicit_choices_require_a_word_end() {
        for text in [
            "The answer is Algebra",
            "Answer: Algebra",
            "The answer is A²",
        ] {
            let result = grade(text, "A").await;
            assert!(!result.correct, "{text}");
            assert_ne!(result.extracted.as_deref(), Some("A"), "{text}");
        }
        for suffix in [
            "", ".", ")", "\u{301}", "\u{200d}", "\u{fe0f}", "\u{e31}", "\u{e48}",
        ] {
            for prefix in ["The answer is ", "The answer is (", "Answer: "] {
                let text = format!("{prefix}J{suffix}");
                assert!(grade(&text, "J").await.correct, "{text}");
            }
        }
        for text in [
            "The answer is J. The answer is Algebra",
            "Answer: J\nAnswer: Algebra",
        ] {
            assert!(grade(text, "J").await.correct, "{text}");
        }
    }

    #[tokio::test]
    async fn grades_canonical_and_all_official_fallback_tiers() {
        let primary = grade("Reasoning. The answer is (J)", "J").await;
        assert!(primary.correct);
        assert!(!primary.unparsed);

        let labelled = grade("work\nAnswer: C", "C").await;
        assert!(labelled.correct);
        assert!(labelled.unparsed);

        let final_letter = grade("A was considered, but finally J", "J").await;
        assert!(final_letter.correct);
        assert!(final_letter.unparsed);
        assert_eq!(final_letter.extracted.as_deref(), Some("J"));

        // The official last-letter fallback would interpret a standalone pronoun
        // "I" as option I, so use text with no standalone A-J token here.
        let missing = grade("Unable to determine", "A").await;
        assert!(!missing.correct);
        assert!(missing.unparsed);
        // Python returns an empty extracted answer (not null) on no match.
        assert_eq!(missing.extracted.as_deref(), Some(""));
    }

    #[tokio::test]
    async fn canonical_pattern_matches_official_case_sensitivity() {
        let result = grade("The Answer Is (B)", "B").await;
        assert!(result.correct);
        assert!(
            result.unparsed,
            "non-canonical case reaches the standalone fallback"
        );
    }
}
