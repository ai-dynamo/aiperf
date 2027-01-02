// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A-D multiple-choice extraction and exact comparison.
//!
//! Ported from the reference implementation's multiple-choice grader and its
//! choice-extraction helper (the 3-tier A-J cascade specialized to
//! A-D). Mirrors `_extract_with_flag`: a bare-letter first line and an explicit
//! `"answer is (X)"` (tier 1) are clean parses; every other path is an unparsed
//! fallback.

use std::sync::LazyLock;

use crate::accuracy::GraderError;
use aiperf_core::model::metrics::accuracy::GradingResult;
use async_trait::async_trait;
use regex::Regex;

use super::pystr;
use crate::accuracy::Grader;

// The reference implementation's `_compiled("ABCD")` tiers.
static CHOICE_TIER1: LazyLock<Regex> =
    LazyLock::new(|| crate::literal_regex::literal_regex(r"answer is \(?([A-D])\)?"));
static CHOICE_TIER2: LazyLock<Regex> =
    LazyLock::new(|| crate::literal_regex::literal_regex(r"[aA]nswer:[\s\x1c-\x1f]*([A-D])"));

/// Adapts the reference implementation's `extract_choice_letter(text, "ABCD")` with
/// native word-end validation on explicit choice captures.
///
/// Returns `(letter, tier)`: tier 1 = clean `"answer is (X)"` (last valid match), 2 =
/// `"Answer: X"` fallback (last valid match), 3 = last standalone A-D. `None` = no match.
fn extract_choice_letter(text: &str) -> Option<(char, u8)> {
    if let Some(letter) = pystr::last_choice_capture(&CHOICE_TIER1, text) {
        return Some((letter, 1));
    }
    if let Some(letter) = pystr::last_choice_capture(&CHOICE_TIER2, text) {
        return Some((letter, 2));
    }
    if let Some(letter) = pystr::standalone_letters(text, 'D').last() {
        return Some((letter, 3));
    }
    None
}

/// First-line A-D grader with the shared cascade fallback.
#[derive(Debug, Clone, Copy, Default)]
pub struct MultipleChoiceGrader;

impl MultipleChoiceGrader {
    /// Builds the grader.
    pub fn new() -> Self {
        Self
    }

    /// `_extract_with_flag`: returns `(answer, unparsed)`.
    fn extract_with_flag(&self, response_text: &str) -> (String, bool) {
        let first_line = pystr::strip(
            response_text
                .split_once('\n')
                .map_or(response_text, |(line, _)| line),
        );
        if matches!(first_line, "A" | "B" | "C" | "D") {
            return (first_line.to_string(), false);
        }
        let choice = extract_choice_letter(response_text);
        match choice {
            // Explicit CoT answer statement -> clean parse.
            Some((letter, 1)) => return (letter.to_string(), false),
            // "Answer: X" beats the first-line lone-letter regex, but is a fallback.
            Some((letter, 2)) => return (letter.to_string(), true),
            _ => {}
        }
        // First-line lone-letter fallback (messy non-CoT output).
        if let Some(letter) = pystr::standalone_letters(first_line, 'D').next() {
            return (letter.to_string(), true);
        }
        // Whole-text last-standalone letter (tier 3, last resort).
        if let Some((letter, _)) = choice {
            return (letter.to_string(), true);
        }
        (first_line.to_string(), true)
    }

    /// Returns `(answer, used_fallback)`.
    pub fn extract_answer(&self, response_text: &str) -> (String, bool) {
        self.extract_with_flag(response_text)
    }
}

#[async_trait(?Send)]
impl Grader for MultipleChoiceGrader {
    fn name(&self) -> &'static str {
        "multiple-choice"
    }

    fn export_name(&self) -> &'static str {
        "multiple_choice"
    }

    async fn grade(
        &self,
        response_text: &str,
        ground_truth: &str,
    ) -> Result<GradingResult, GraderError> {
        let (prediction, fallback) = self.extract_answer(response_text);
        let gold = pystr::strip(ground_truth);
        let correct = !prediction.is_empty() && prediction == gold;
        Ok(GradingResult {
            correct,
            unparsed: fallback,
            confidence: Some(if correct { 1.0 } else { 0.0 }),
            extracted: Some(prediction.clone()),
            ground_truth: Some(gold.to_string()),
            // Authored byte-for-byte like the reference implementation's `grade`.
            reasoning: Some(format!(
                "first-line-of-response extracted to '{prediction}'{}; ground_truth stripped to '{gold}'; match={}",
                if fallback { " (regex fallback)" } else { "" },
                if correct { "True" } else { "False" }
            )),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            let result = MultipleChoiceGrader::new().grade(text, "B").await.unwrap();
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
            let result = MultipleChoiceGrader::new().grade(text, "B").await.unwrap();
            assert!(!result.correct, "{text}");
        }
    }

    #[tokio::test]
    async fn explicit_choices_require_a_word_end() {
        let grader = MultipleChoiceGrader::new();
        for text in [
            "The answer is Algebra",
            "Answer: Algebra",
            "The answer is A²",
        ] {
            let result = grader.grade(text, "A").await.unwrap();
            assert!(!result.correct, "{text}");
            assert_ne!(result.extracted.as_deref(), Some("A"), "{text}");
        }
        for suffix in [
            "", ".", ")", "\u{301}", "\u{200d}", "\u{fe0f}", "\u{e31}", "\u{e48}",
        ] {
            for prefix in ["The answer is ", "The answer is (", "Answer: "] {
                let text = format!("{prefix}A{suffix}");
                assert!(grader.grade(&text, "A").await.unwrap().correct, "{text}");
            }
        }
        for text in [
            "The answer is B. The answer is Algebra",
            "Answer: B\nAnswer: Algebra",
        ] {
            assert!(grader.grade(text, "B").await.unwrap().correct, "{text}");
        }
    }

    #[tokio::test]
    async fn follows_first_line_and_fallback_contract() {
        let grader = MultipleChoiceGrader::new();
        let exact = grader.grade("A\nreason", "A").await.unwrap();
        assert!(exact.correct);
        assert!(!exact.unparsed);
        // "answer is (X)" (tier 1) is a CLEAN parse, not a fallback.
        let clean_cot = grader.grade("The answer is (B).", "B").await.unwrap();
        assert!(clean_cot.correct);
        assert!(!clean_cot.unparsed);
        assert_eq!(clean_cot.extracted.as_deref(), Some("B"));
        // A bare "Answer: X" label (tier 2) is a fallback.
        let label = grader.grade("Answer: C", "C").await.unwrap();
        assert!(label.correct);
        assert!(label.unparsed);
        // CoT that echoes the option list then states the answer scores clean.
        let echo = grader
            .grade("A. 0, B. 4, C. 2, D. 6\nThe answer is B.", "B")
            .await
            .unwrap();
        assert!(echo.correct);
        assert!(!echo.unparsed);
    }
}
