// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native equivalents of the inherited lighteval extractive graders.
//!
//! Source configurations: the Python oracle's Lighteval grader.
//!
//! The pinned Python oracle provides these graders through its `accuracy` extra
//! (Lighteval, SymPy, and latex2sympy2-extended). This Rust product does not ship
//! that extra: the native-first evaluator in the CLI host's `accuracy_native.rs`
//! grades registered benchmarks without Python. Installing Python dependencies
//! does not change the native implementation.
//!
//! GPQA reproduces Lighteval's NativeLetters extraction. The expression and
//! LaTeX graders delegate to [`super::lighteval`], a bounded native
//! approximation of the oracle's extractive match: extraction follows the
//! oracle's patterns, and a response scores correct only when its answer is
//! provably equal to the gold. Where the oracle's own comparison is
//! mathematically wrong the native verdict follows the mathematics (an
//! adjudicated exception). This engine makes no oracle-comparability claim.

use crate::accuracy::GraderError;
use aiperf_core::model::metrics::accuracy::GradingResult;
use async_trait::async_trait;
use regex::Regex;

use super::lighteval::{GoldTarget, certainly_verdict};
use super::math::Cmp;
use super::pystr;
use crate::accuracy::Grader;

/// Expression-extraction grader used by AIME24/AIME25 (`expr_gold_metric`).
#[derive(Debug, Default)]
pub struct ExpressionGrader {
    _private: (),
}

/// LaTeX boxed-expression grader used by MATH-500 (`latex_gold_metric`).
#[derive(Debug, Default)]
pub struct LatexGrader {
    _private: (),
}

/// Native-letter extractive grader used by GPQA-Diamond.
///
/// Uses Lighteval's English/NativeLetters extraction priorities, selecting the
/// rightmost match in the first matching priority group. Mid-sentence bare
/// letters are not extracted without an answer anchor. Pinned regression
/// vectors cover these rules, invalid gold, and Python whitespace.
#[derive(Debug)]
pub struct GpqaGrader {
    patterns: Result<Vec<Regex>, aiperf_core::env::EnvError>,
}

/// Name of the environment variable controlling the final-answer anchor search window.
///
/// @env type: u16 (Unicode scalar values, 0..=65535)
/// @env default: const
/// @env description: GPQA final-answer anchor search ceiling. Read per grader construction; invalid values or regex compilation failures are hard grading errors naming the variable. Non-default values change grading policy.
pub const GPQA_FINAL_ANSWER_WINDOW_ENV: &str = "AIPERF_ACCURACY_GPQA_FINAL_ANSWER_WINDOW";
const DEFAULT_GPQA_FINAL_ANSWER_WINDOW: u16 = 100;

/// Name of the environment variable controlling the answer anchor search window.
///
/// @env type: u16 (Unicode scalar values, 0..=65535)
/// @env default: const
/// @env description: GPQA answer and answer-colon anchor search ceiling. Read per grader construction; invalid values or regex compilation failures are hard grading errors naming the variable. Non-default values change grading policy.
pub const GPQA_ANSWER_WINDOW_ENV: &str = "AIPERF_ACCURACY_GPQA_ANSWER_WINDOW";
const DEFAULT_GPQA_ANSWER_WINDOW: u16 = 50;

fn gpqa_window(name: &'static str, default: u16) -> Result<u16, aiperf_core::env::EnvError> {
    aiperf_core::env::read_raw(name)?
        .map(|value| {
            value.parse::<u16>().map_err(|_| {
                aiperf_core::env::EnvError::new(name, "expected an integer in 0..=65535")
            })
        })
        .unwrap_or(Ok(default))
}

impl GpqaGrader {
    /// Builds the precompiled GPQA extractor, retaining configuration failures
    /// for `check_available` and `grade` to report as hard errors.
    pub fn new() -> Self {
        Self {
            patterns: Self::load_patterns(),
        }
    }

    fn load_patterns() -> Result<Vec<Regex>, aiperf_core::env::EnvError> {
        let final_window = gpqa_window(
            GPQA_FINAL_ANSWER_WINDOW_ENV,
            DEFAULT_GPQA_FINAL_ANSWER_WINDOW,
        )?;
        let answer_window = gpqa_window(GPQA_ANSWER_WINDOW_ENV, DEFAULT_GPQA_ANSWER_WINDOW)?;
        // A-D, each accepting the bare letter or a parenthesized `(A)`.
        let indices = r"(?P<indices>A|\(A\)|B|\(B\)|C|\(C\)|D|\(D\))";
        // `answer_re` = optional bold + letter + a terminating suffix, anchored to
        // start-of-string or a preceding space.
        // Python's `$` also matches just before one terminal LF, not CRLF or
        // multiple newlines. Consume that LF only at the absolute string end.
        let suffix = r"(?:\*\*)?(?:\.|,|[\s\x1c-\x1f]?:| |\n?\z)";
        let answer_re = format!(r"(?:^| )(?:\*\*)?{indices}{suffix}");
        let answer_re_start = format!(r"^(?:\*\*)?{indices}{suffix}");
        let answer_re_line_start = format!(r"\n(?:\*\*)?{indices}{suffix}");
        // Python IGNORECASE also folds dotted/dotless I into ASCII i.
        // Priority order (lowest first), matching lighteval's regex list.
        let sources = [
            format!(
                r"(?i:f[iİı]nal answer [iİı]s)\:?[\s\x1c-\x1f]*{indices}\.?[\s\x1c-\x1f]?I hope"
            ),
            format!(
                r"(?i:f[iİı]nal answer.{{0,{final_window}}}?)[\s\x1c-\x1f]+is\:?[\s\x1c-\x1f]*{indices}"
            ),
            format!(r"(?i:answer)[\s\x1c-\x1f]?:.{{0,{answer_window}}}?{answer_re}"),
            format!(r"(?i:answer).{{0,{answer_window}}}?{answer_re}"),
            answer_re_start,
            answer_re_line_start,
        ];
        sources
            .iter()
            .enumerate()
            .map(|(index, source)| {
                let var = if index == 1 {
                    GPQA_FINAL_ANSWER_WINDOW_ENV
                } else {
                    GPQA_ANSWER_WINDOW_ENV
                };
                Regex::new(source).map_err(|error| {
                    aiperf_core::env::EnvError::new(
                        var,
                        format!("GPQA regex compilation failed: {error}"),
                    )
                })
            })
            .collect()
    }

    /// Extract the answer letter exactly as lighteval does, or `None`.
    fn extract_letter(&self, text: &str) -> Option<char> {
        for pattern in self.patterns.as_ref().ok()? {
            // Rightmost match wins within a priority group (lighteval sorts by end
            // descending); each pattern is its own priority, so scan all matches
            // and keep the one ending furthest right.
            let mut best: Option<(usize, char)> = None;
            for captures in pattern.captures_iter(text) {
                let matched = captures.name("indices")?;
                let letter = matched
                    .as_str()
                    .trim_start_matches('(')
                    .trim_end_matches(')')
                    .chars()
                    .next()?;
                let end = matched.end();
                if best.is_none_or(|(best_end, _)| end >= best_end) {
                    best = Some((end, letter));
                }
            }
            if let Some((_, letter)) = best {
                return Some(letter);
            }
        }
        None
    }
}

impl Default for GpqaGrader {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait(?Send)]
impl Grader for ExpressionGrader {
    fn name(&self) -> &'static str {
        "expression"
    }

    fn export_name(&self) -> &'static str {
        "lighteval_expr"
    }

    async fn grade(
        &self,
        response_text: &str,
        ground_truth: &str,
    ) -> Result<GradingResult, GraderError> {
        let verdict = certainly_verdict(response_text, ground_truth, GoldTarget::Expression);
        Ok(lighteval_result(
            "LightevalExprGrader",
            verdict.map(|verdict| verdict == Cmp::Equal),
            matches!(verdict, Some(Cmp::Unsupported)),
            response_text,
            ground_truth,
        ))
    }
}

/// Format a binary metric result, or the oracle's caught-exception outcome.
fn lighteval_result(
    python_class: &str,
    score: Option<bool>,
    unsupported: bool,
    response_text: &str,
    ground_truth: &str,
) -> GradingResult {
    let correct = score == Some(true);
    let score_text = match score {
        Some(true) => "1.0",
        Some(false) => "0.0",
        None => "None",
    };
    GradingResult {
        correct,
        unparsed: score.is_none(),
        confidence: Some(if correct { 1.0 } else { 0.0 }),
        extracted: Some(pystr::strip(response_text).to_string()),
        ground_truth: Some(pystr::strip(ground_truth).to_string()),
        reasoning: Some(format!(
            "lighteval {python_class}: score={score_text} (threshold 0.5){}{}",
            if score.is_none() {
                " (raised exception)"
            } else {
                ""
            },
            // An unproved comparison is user-visible, never
            // indistinguishable from a proved-wrong answer.
            if !correct && unsupported {
                " (unsupported: outside the pinned comparison model)"
            } else {
                ""
            }
        )),
    }
}

#[async_trait(?Send)]
impl Grader for LatexGrader {
    fn name(&self) -> &'static str {
        "latex"
    }

    fn export_name(&self) -> &'static str {
        "lighteval_latex"
    }

    async fn grade(
        &self,
        response_text: &str,
        ground_truth: &str,
    ) -> Result<GradingResult, GraderError> {
        let verdict = certainly_verdict(response_text, ground_truth, GoldTarget::Latex);
        Ok(lighteval_result(
            "LightevalLatexGrader",
            verdict.map(|verdict| verdict == Cmp::Equal),
            matches!(verdict, Some(Cmp::Unsupported)),
            response_text,
            ground_truth,
        ))
    }
}

#[async_trait(?Send)]
impl Grader for GpqaGrader {
    fn check_available(&self) -> Result<(), GraderError> {
        self.patterns
            .as_ref()
            .map(|_| ())
            .map_err(|error| GraderError::GraderExecution(error.to_string()))
    }

    fn name(&self) -> &'static str {
        "gpqa"
    }

    fn export_name(&self) -> &'static str {
        "lighteval_gpqa"
    }

    async fn grade(
        &self,
        response_text: &str,
        ground_truth: &str,
    ) -> Result<GradingResult, GraderError> {
        self.check_available()?;
        let gold = pystr::strip(ground_truth).to_uppercase();
        if !matches!(gold.as_str(), "A" | "B" | "C" | "D") {
            // Python's _safe_compute catches invalid gold and records a grading
            // failure rather than aborting the entire grade batch.
            return Ok(lighteval_result(
                "LightevalGPQAGrader",
                None,
                false,
                response_text,
                ground_truth,
            ));
        }
        // Lighteval extraction is case-sensitive on the letter (lowercase never
        // matches); the decision compares the extracted letter to the gold.
        let extracted = self.extract_letter(response_text);
        let correct = extracted == gold.chars().next();
        Ok(lighteval_result(
            "LightevalGPQAGrader",
            Some(correct),
            false,
            response_text,
            ground_truth,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpqa_window_override() {
        const CHILD: &str = "AIPERF_GPQA_WINDOW_TEST_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let text = format!("answer:{} A", "x".repeat(60));
            assert_eq!(GpqaGrader::new().extract_letter(&text), Some('A'));
            return;
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "accuracy::graders::grader::extractive::tests::gpqa_window_override",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env_remove("AIPERF_ACCURACY_GPQA_FINAL_ANSWER_WINDOW")
            .env("AIPERF_ACCURACY_GPQA_ANSWER_WINDOW", "80")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[tokio::test]
    async fn gpqa_window_policy() {
        const CHILD: &str = "AIPERF_GPQA_POLICY_TEST_CHILD";
        if let Ok(mode) = std::env::var(CHILD) {
            let grader = GpqaGrader::new();
            if mode == "invalid" {
                let var = std::env::var("AIPERF_GPQA_TEST_INVALID_VAR").unwrap();
                assert!(
                    grader
                        .check_available()
                        .unwrap_err()
                        .to_string()
                        .contains(&var)
                );
                assert!(
                    grader
                        .grade("A", "A")
                        .await
                        .unwrap_err()
                        .to_string()
                        .contains(&var)
                );
                assert!(
                    grader
                        .grade("A", "invalid gold")
                        .await
                        .unwrap_err()
                        .to_string()
                        .contains(&var)
                );
            } else if mode == "final" {
                assert_eq!(
                    grader.extract_letter(&format!("final answer{} is B", "x".repeat(110))),
                    Some('B')
                );
            } else if mode == "zero" {
                assert_eq!(grader.extract_letter("answer: A"), Some('A'));
                assert_eq!(grader.extract_letter("answer:x A"), None);
                assert_eq!(grader.extract_letter("final answer is B"), Some('B'));
            } else {
                for (text, expected) in [
                    (format!("final answer{} is B", "x".repeat(100)), Some('B')),
                    (format!("final answer{} is B", "x".repeat(101)), None),
                    (format!("answer:{} A", "x".repeat(50)), Some('A')),
                    (format!("answer:{} A", "x".repeat(51)), None),
                    ("reason\nAnswer: C".to_owned(), Some('C')),
                    ("After analysis, C is correct".to_owned(), None),
                    ("A\n".to_owned(), Some('A')),
                    ("A\n\n".to_owned(), None),
                ] {
                    assert_eq!(grader.extract_letter(&text), expected, "{text:?}");
                }
            }
            return;
        }
        let run = |mode: &str, vars: &[(&str, &str)]| {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command
                .args([
                    "--exact",
                    "accuracy::graders::grader::extractive::tests::gpqa_window_policy",
                    "--nocapture",
                ])
                .env(CHILD, mode)
                .env_remove(GPQA_FINAL_ANSWER_WINDOW_ENV)
                .env_remove(GPQA_ANSWER_WINDOW_ENV);
            for (name, value) in vars {
                command.env(name, value);
            }
            let output = command.output().unwrap();
            assert!(
                output.status.success(),
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        };
        run("defaults", &[]);
        run("final", &[(GPQA_FINAL_ANSWER_WINDOW_ENV, "120")]);
        run(
            "zero",
            &[
                (GPQA_FINAL_ANSWER_WINDOW_ENV, "0"),
                (GPQA_ANSWER_WINDOW_ENV, "0"),
            ],
        );
        for name in [GPQA_FINAL_ANSWER_WINDOW_ENV, GPQA_ANSWER_WINDOW_ENV] {
            for value in ["not-a-number", "-1", "65536", "18446744073709551616", ""] {
                run(
                    "invalid",
                    &[(name, value), ("AIPERF_GPQA_TEST_INVALID_VAR", name)],
                );
            }
        }
    }

    #[test]
    fn gpqa_final_answer_anchors_fold_dotted_and_dotless_i_like_cpython() {
        // Lighteval compiles these anchors with CPython `re`, whose IGNORECASE
        // equates U+0130 (dotted İ) and U+0131 (dotless ı) with ASCII `i`
        // inside `(?i:...)`. The trailing `is` sits outside the group and stays
        // case-sensitive, so an uppercase `Is` must not match.
        let grader = GpqaGrader::new();
        let patterns = grader.patterns.expect("valid GPQA patterns");
        let prefixed = &patterns[0];
        let just_is = &patterns[1];
        for (variant, label) in [
            ('i', "ASCII i"),
            ('\u{130}', "dotted İ"),
            ('\u{131}', "dotless ı"),
        ] {
            assert!(
                prefixed.is_match(&format!("f{variant}nal answer {variant}s B. I hope")),
                "the first-priority anchor must accept {label}"
            );
            assert!(
                just_is.is_match(&format!("f{variant}nal answer, after review, is B")),
                "the second-priority anchor must accept {label}"
            );
        }
        assert!(
            !just_is.is_match("final answer, after review, Is B"),
            "the `is` outside the case-insensitive group stays case-sensitive"
        );
    }

    #[tokio::test]
    async fn grades_expression_latex_and_gpqa_shapes() {
        assert!(
            ExpressionGrader::default()
                .grade("work \\boxed{42}", "42")
                .await
                .unwrap()
                .correct
        );
        assert!(
            LatexGrader::default()
                .grade("\\boxed{1/2}", "solution \\boxed{\\frac{1}{2}}")
                .await
                .unwrap()
                .correct
        );
        // Matches lighteval's extraction: "Answer: C" on its own line extracts C.
        let gpqa = GpqaGrader::new()
            .grade("reason\nAnswer: C", "C")
            .await
            .unwrap();
        assert!(gpqa.correct);
        assert!(!gpqa.unparsed);
        // Lighteval does NOT extract a mid-sentence bare letter, and neither do we.
        let free_text = GpqaGrader::new()
            .grade("After analysis, C is correct", "C")
            .await
            .unwrap();
        assert!(!free_text.correct);
    }

    #[tokio::test]
    async fn fallback_strings_do_not_bypass_gold_extraction() {
        let expression = ExpressionGrader::default();
        let latex = LatexGrader::default();
        // Pinned oracle/adjudicated witnesses: raw fallback gold must not
        // acquire scalar semantics after extraction has declined it.
        for (grader, response, gold) in [
            (&expression as &dyn Grader, "\\boxed{204}", "+204"),
            (&expression, "\\boxed{0.33333}", "\\frac{1}{3}"),
            (&latex as &dyn Grader, "\\boxed{1.00000}", "1"),
            (&latex, "\\boxed{2}", "two"),
            (&latex, "\\boxed{2}", ""),
        ] {
            let result = grader.grade(response, gold).await.unwrap();
            assert!(!result.correct, "{}: {response} vs {gold}", grader.name());
            assert!(!result.unparsed);
            assert_eq!(result.confidence, Some(0.0));
            assert!(!result.reasoning.unwrap().contains("unsupported"));
        }
        // Delimited/boxed gold still participates in parsed comparison.
        assert!(
            latex
                .grade("\\boxed{1.00000}", "$1$")
                .await
                .unwrap()
                .correct
        );
        assert!(
            expression
                .grade("\\boxed{204}", "204")
                .await
                .unwrap()
                .correct
        );
    }

    /// The extractive graders mark unproved comparisons at the
    /// value level — an equation whose side does not parse is unsupported,
    /// while fallback-string mismatches stay proved-unequal (the oracle's
    /// fallback rule compares for equality only).
    #[tokio::test]
    async fn unsupported_extractive_comparisons_are_marked_in_the_verdict() {
        // Well-formed symbolic forms the oracle's CAS would prove equal are
        // UNPROVED natively and marked (source-delta witness: the oracle
        // returns true for these).
        let result = LatexGrader::default()
            .grade("$(x+1)^2$", "$x^2+2x+1$")
            .await
            .unwrap();
        assert!(!result.correct);
        assert!(!result.unparsed);
        let reasoning = result.reasoning.unwrap();
        assert!(
            reasoning.contains("unsupported: outside the pinned comparison model"),
            "{reasoning}"
        );
        // An equation whose side does not parse is unproved, marked (the
        // value comparison threads the tri-state). Non-assignment equation
        // variants (`2x=(x+1)^2`, a statement not a relation) with unparseable
        // sides are likewise unproved.
        let result = LatexGrader::default()
            .grade("$2x=(x+1)^2$", "$2x=x^2+2x+1$")
            .await
            .unwrap();
        assert!(!result.correct);
        assert!(
            result
                .reasoning
                .unwrap()
                .contains("unsupported: outside the pinned comparison model")
        );
        let result = LatexGrader::default()
            .grade("$x=(x+1)^2$", "$x=x^2+2x+1$")
            .await
            .unwrap();
        assert!(!result.correct);
        assert!(
            result
                .reasoning
                .unwrap()
                .contains("unsupported: outside the pinned comparison model")
        );
        // Raw fallback gold has no parsed value; its unequal spelling is
        // decisive, without a marker or numeric aliases.
        let result = LatexGrader::default()
            .grade("\\boxed{0.42}", "42")
            .await
            .unwrap();
        assert!(!result.correct);
        let reasoning = result.reasoning.unwrap();
        assert!(reasoning.contains("score=0.0"), "{reasoning}");
        assert!(!reasoning.contains("unsupported"), "{reasoning}");
        // A proved-unequal supported pair carries no marker.
        let result = ExpressionGrader::default()
            .grade("the answer is \\boxed{24}", "25")
            .await
            .unwrap();
        assert!(!result.correct);
        let reasoning = result.reasoning.unwrap();
        assert!(reasoning.contains("score=0.0"), "{reasoning}");
        assert!(!reasoning.contains("unsupported"), "{reasoning}");
    }

    #[tokio::test]
    async fn grades_solution_text_golds_boxed_first() {
        let latex = LatexGrader::default();
        // MATH-500 shape: prose solution with the boxed answer before trailing
        // environments; the boxed answer outranks the last environment.
        let gold =
            "We have that $r = 3$. Therefore the answer is $\\boxed{2}$, independent of $k$.";
        assert!(latex.grade("\\boxed{2}", gold).await.unwrap().correct);
        assert!(!latex.grade("\\boxed{3}", gold).await.unwrap().correct);
        // \\dfrac and \\tfrac expand like \\frac in both directions.
        assert!(
            latex
                .grade(
                    "\\boxed{\\dfrac{1}{2}}",
                    "The answer is $\\boxed{\\frac{1}{2}}$."
                )
                .await
                .unwrap()
                .correct
        );
        assert!(
            latex
                .grade(
                    "\\boxed{\\frac{1}{2}}",
                    "The answer is $\\boxed{\\dfrac{1}{2}}$."
                )
                .await
                .unwrap()
                .correct
        );
        // Escaped dollars and currency never open a math environment.
        let expression = ExpressionGrader::default();
        assert!(
            expression
                .grade("It costs 5$ and then 3$ total", "3")
                .await
                .unwrap()
                .correct
        );
        // An anchored answer beats an earlier environment decoy, in both orders.
        assert!(
            expression
                .grade("We know $204$ is wrong. Answer: 210", "210")
                .await
                .unwrap()
                .correct
        );
        assert!(
            !expression
                .grade("We know $204$ is wrong. Answer: 210", "204")
                .await
                .unwrap()
                .correct
        );
        assert!(
            expression
                .grade("We have $x=3$. Therefore the answer is 204.", "204")
                .await
                .unwrap()
                .correct
        );
    }
}
