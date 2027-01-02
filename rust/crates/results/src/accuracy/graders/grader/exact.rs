// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict DeepEval-compatible exact-match grader.
//!
//! Ported from the reference implementation's exact-match grader.

use crate::accuracy::GraderError;
use aiperf_core::model::metrics::accuracy::GradingResult;
use async_trait::async_trait;

use super::pystr;
use crate::accuracy::Grader;

/// Strict, case-sensitive `trim(prediction) == trim(gold)` grader.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExactMatchGrader;

#[async_trait(?Send)]
impl Grader for ExactMatchGrader {
    fn name(&self) -> &'static str {
        "exact-match"
    }

    fn export_name(&self) -> &'static str {
        "exact_match"
    }

    async fn grade(
        &self,
        response_text: &str,
        ground_truth: &str,
    ) -> Result<GradingResult, GraderError> {
        let prediction = pystr::strip(response_text);
        let gold = pystr::strip(ground_truth);
        let unparsed = prediction.is_empty() && !gold.is_empty();
        let correct = !prediction.is_empty() && prediction == gold;
        Ok(GradingResult {
            correct,
            unparsed,
            confidence: Some(if correct { 1.0 } else { 0.0 }),
            extracted: Some(prediction.to_string()),
            ground_truth: Some(gold.to_string()),
            // Authored byte-for-byte like the reference implementation's `grade`, including
            // Python's capitalized True/False.
            reasoning: Some(format!(
                "strict equality: stripped pred '{prediction}' vs gold '{gold}'; match={}{}",
                if correct { "True" } else { "False" },
                if unparsed { " (empty response)" } else { "" }
            )),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn strict_case_and_whitespace_contract() {
        let grader = ExactMatchGrader;
        assert!(grader.grade(" A ", "A").await.unwrap().correct);
        assert!(!grader.grade("a", "A").await.unwrap().correct);
        assert!(!grader.grade("A.", "A").await.unwrap().correct);
        assert!(grader.grade("", "A").await.unwrap().unparsed);
        assert!(!grader.grade("", "").await.unwrap().unparsed);
    }

    /// Replays every oracle-captured `exact-match` row field-for-field.
    ///
    /// The corpus pins the edges where a port could drift: CPython's four
    /// information separators (`\x1c`-`\x1f`), NBSP and ideographic space,
    /// ZWSP, combining marks, empty input, and the missing-answer `unparsed`
    /// flag. This is the evidence that the grader is proven equivalent to the
    /// oracle and therefore stays the native default.
    #[tokio::test]
    async fn oracle_captured_verdicts_match_field_for_field() {
        const CORPUS: &str =
            include_str!("../../../../tests/accuracy_graders/gold/oracle_adversarial.json");
        let corpus: serde_json::Value = serde_json::from_str(CORPUS).expect("valid corpus");
        let grader = ExactMatchGrader;
        let mut compared = 0;
        for case in corpus["cases"].as_array().expect("cases") {
            if case["grader"].as_str() != Some("exact-match") {
                continue;
            }
            let id = case["id"].as_str().expect("id");
            let expected = &case["result"];
            let result = grader
                .grade(
                    case["response"].as_str().expect("response"),
                    case["ground_truth"].as_str().expect("ground_truth"),
                )
                .await
                .expect("grade");
            assert_eq!(
                result.correct,
                expected["correct"].as_bool().unwrap(),
                "{id}"
            );
            assert_eq!(
                result.unparsed,
                expected["unparsed"].as_bool().unwrap(),
                "{id}"
            );
            assert_eq!(
                result.confidence,
                Some(expected["confidence"].as_f64().unwrap()),
                "{id}"
            );
            assert_eq!(
                result.extracted.as_deref(),
                expected["extracted"].as_str(),
                "{id}"
            );
            assert_eq!(
                result.ground_truth.as_deref(),
                expected["ground_truth"].as_str(),
                "{id}"
            );
            assert_eq!(
                result.reasoning.as_deref(),
                expected["reasoning"].as_str(),
                "{id}"
            );
            compared += 1;
        }
        assert_eq!(
            compared, 8,
            "every oracle-captured exact-match row replayed"
        );
    }
}
