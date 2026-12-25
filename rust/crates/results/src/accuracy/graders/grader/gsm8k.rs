// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! GSM8K quasi-exact-match grader with the inherited chat fallback.
//!
//! Ported from the reference GSM8K grader.

use crate::accuracy::GraderError;
use aiperf_core::model::metrics::accuracy::GradingResult;
use async_trait::async_trait;
use regex::Regex;

use super::pystr;
use crate::accuracy::Grader;

const INVALID: &str = "[invalid]";

/// Native GSM8K grader.
#[derive(Debug)]
pub struct Gsm8kGrader {
    marker: Regex,
    number: Regex,
}

impl Gsm8kGrader {
    /// Builds the precompiled grader.
    pub fn new() -> Self {
        Self {
            marker: crate::literal_regex::literal_regex(r"#### (-?[0-9.,]+)"),
            number: crate::literal_regex::literal_regex(r"-?[0-9][0-9,]*(?:\.[0-9]+)?"),
        }
    }

    /// Lighteval-compatible `#### <number>` normalization.
    pub fn normalize_gold(&self, text: &str) -> String {
        self.marker
            .captures(text)
            .and_then(|captures| captures.get(1))
            .map(|value| pystr::strip(value.as_str()).replace(',', ""))
            .unwrap_or_else(|| INVALID.to_string())
    }

    /// Returns `(answer, used_last_number_fallback)`.
    pub fn extract_answer(&self, text: &str) -> (String, bool) {
        let marked = self.normalize_gold(text);
        if marked != INVALID {
            return (marked, false);
        }
        self.number
            .find_iter(text)
            .last()
            .map(|value| (value.as_str().replace(',', ""), true))
            .unwrap_or_else(|| (INVALID.to_string(), true))
    }
}

impl Default for Gsm8kGrader {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait(?Send)]
impl Grader for Gsm8kGrader {
    fn name(&self) -> &'static str {
        "gsm8k"
    }

    fn export_name(&self) -> &'static str {
        "lighteval_gsm8k"
    }

    async fn grade(
        &self,
        response_text: &str,
        ground_truth: &str,
    ) -> Result<GradingResult, GraderError> {
        let gold = self.normalize_gold(pystr::strip(ground_truth));
        let (prediction, fallback) = self.extract_answer(pystr::strip(response_text));
        let parseable = prediction != INVALID;
        let correct = parseable && gold != INVALID && numbers_match(&gold, &prediction);
        Ok(GradingResult {
            correct,
            unparsed: fallback || !parseable,
            confidence: Some(if correct { 1.0 } else { 0.0 }),
            extracted: Some(prediction.clone()),
            ground_truth: Some(gold.clone()),
            // Authored byte-for-byte like the reference `grade`, including the
            // three-way note and Python's capitalized True/False.
            reasoning: Some(format!(
                "gsm8k quasi-exact-match: gold '{gold}' vs pred '{prediction}'; match={}{}",
                if correct { "True" } else { "False" },
                if !parseable {
                    " (no number in response)"
                } else if fallback {
                    " (no #### marker; used last-number fallback)"
                } else {
                    ""
                }
            )),
        })
    }
}

fn numbers_match(gold: &str, prediction: &str) -> bool {
    match (gold.parse::<f64>(), prediction.parse::<f64>()) {
        (Ok(gold_value), Ok(prediction_value))
            if gold_value.is_finite() && prediction_value.is_finite() =>
        {
            (gold_value - prediction_value).abs() <= 1e-6
        }
        (Ok(_), Ok(_)) => canonical_decimal(gold) == canonical_decimal(prediction),
        _ => gold == prediction,
    }
}

#[derive(PartialEq, Eq)]
struct DecimalAnswer<'a> {
    is_negative: bool,
    integer: &'a str,
    fraction: &'a str,
}

/// Compare overflowed answers without treating distinct same-sign infinities
/// as equal; only leading integer and trailing decimal zeros are ignored.
fn canonical_decimal(text: &str) -> DecimalAnswer<'_> {
    let value = text.strip_prefix('-').unwrap_or(text);
    let (integer, fraction) = value.split_once('.').unwrap_or((value, ""));
    DecimalAnswer {
        is_negative: text.starts_with('-'),
        integer: integer.trim_start_matches('0'),
        fraction: fraction.trim_end_matches('0'),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn marker_and_chat_fallback_are_distinguished() {
        let grader = Gsm8kGrader::new();
        let gold = "work\n#### 24";
        let canonical = grader.grade("#### 24", gold).await.unwrap();
        assert!(canonical.correct);
        assert!(!canonical.unparsed);
        let chat = grader.grade("The answer is 24.0", gold).await.unwrap();
        assert!(chat.correct);
        assert!(chat.unparsed);
        assert_eq!(grader.normalize_gold("#### 1,234"), "1234");
    }
}
