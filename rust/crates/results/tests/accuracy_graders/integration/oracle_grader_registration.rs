// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Executable proof that every `accuracy_grader` plugin id declared by the
//! pinned Python oracle is registered natively *and* actually grades.
//!
//! Oracle source: `src/aiperf/plugin/plugins.yaml` at the pinned
//! `ea6756d171`, section `accuracy_grader:` (line 1496). The pinned revision
//! declares exactly nine ids, at lines
//! 1497 (`exact_match`), 1504 (`math`), 1510 (`multiple_choice`), 1516
//! (`code_execution`), 1524 (`lighteval_expr`), 1534 (`lighteval_latex`),
//! 1542 (`lighteval_gpqa`), 1549 (`lighteval_gsm8k`) and 1558 (`mmlu_pro`).
//!
//! Registration is read from the same link-time slice the runtime registry
//! consumes (`aiperf_results::accuracy::grader_declarations`), so a grader that exists
//! as a type but is never registered fails here. Grading calls each registered
//! factory's own `Grader::grade`; a registration that resolves but errors, or
//! a grader whose expression evaluator silently abstains, fails here too.
//!
//! `code_execution` is the one exception to "the registered factory's own
//! instance": it is graded through the same production `CodeExecutionGrader`
//! with an injected `CodeExecutor` stub, not the registered factory's default
//! sandbox backend, because that backend is an environment prerequisite
//! (`/usr/bin/bwrap`, seen in `CodeExecutionGrader::check_available`) while
//! the grading path this test covers — payload decode, code-block extraction,
//! binary pass@1 verdict rendering and `GradingResult` construction — is the
//! production implementation. The all-cases reduction itself runs inside the
//! sandboxed runner behind that seam, and the real bubblewrap backend has its
//! own `#[ignore]` tests in `src/accuracy/graders/grader/code_execution.rs`.

use std::rc::Rc;

use aiperf_results::accuracy::graders::{
    CodeExecutionGrader, CodeExecutionOutcome, CodeExecutionRequest, CodeExecutor,
};
use aiperf_results::accuracy::{Grader, GraderError, GraderRegistration, grader_declarations};

/// `(oracle plugin id from plugins.yaml, canonical native name)`.
///
/// The oracle id is also the `Grader::export_name` the native grader must
/// report, because that string is what lands in per-record accuracy exports.
const ORACLE_GRADERS: [(&str, &str); 9] = [
    ("exact_match", "exact-match"),
    ("math", "math"),
    ("multiple_choice", "multiple-choice"),
    ("code_execution", "code-execution"),
    ("lighteval_expr", "expression"),
    ("lighteval_latex", "latex"),
    ("lighteval_gpqa", "gpqa"),
    ("lighteval_gsm8k", "gsm8k"),
    ("mmlu_pro", "mmlu-pro"),
];

fn registration_for(oracle_id: &str) -> &'static GraderRegistration {
    grader_declarations()
        .into_iter()
        .find(|registration| {
            registration.name == oracle_id || registration.aliases.contains(&oracle_id)
        })
        .unwrap_or_else(|| {
            panic!("oracle accuracy_grader id {oracle_id:?} has no native registration")
        })
}

#[test]
fn every_oracle_accuracy_grader_id_is_registered_natively() {
    let declarations = grader_declarations();
    assert_eq!(
        declarations.len(),
        ORACLE_GRADERS.len(),
        "native registry must declare exactly the nine oracle graders, found {:?}",
        declarations
            .iter()
            .map(|registration| registration.name)
            .collect::<Vec<_>>()
    );

    let mut canonical: Vec<&str> = declarations.iter().map(|r| r.name).collect();
    canonical.sort_unstable();
    let mut expected: Vec<&str> = ORACLE_GRADERS.iter().map(|(_, name)| *name).collect();
    expected.sort_unstable();
    assert_eq!(
        canonical, expected,
        "canonical native grader name set drifted"
    );

    for (oracle_id, canonical_name) in ORACLE_GRADERS {
        let registration = registration_for(oracle_id);
        assert_eq!(
            registration.name, canonical_name,
            "oracle id {oracle_id:?} resolves to the wrong canonical name"
        );
        let grader = (registration.factory)();
        assert_eq!(grader.name(), canonical_name);
        assert_eq!(
            grader.export_name(),
            oracle_id,
            "export name for {canonical_name:?} must be the oracle plugin id"
        );
        println!(
            "REGISTERED oracle_id={oracle_id} canonical={canonical_name} \
             origin={}:{}:{} impl={} aliases={:?} export_name={}",
            registration.origin.module,
            registration.origin.line,
            registration.origin.column,
            registration.origin.implementation,
            registration.aliases,
            grader.export_name()
        );
    }
}

/// Executor stub that reports the candidate as passing whenever a code block
/// was extracted, so the grader's own binary verdict rendering runs without a
/// sandbox.
struct PassingExecutor;

#[async_trait::async_trait(?Send)]
impl CodeExecutor for PassingExecutor {
    fn check_available(&self) -> Result<(), GraderError> {
        Ok(())
    }

    async fn execute(
        &self,
        request: &CodeExecutionRequest,
    ) -> Result<CodeExecutionOutcome, GraderError> {
        Ok(CodeExecutionOutcome {
            passed: !request.code.trim().is_empty(),
            failed_case: None,
            refusal: None,
            diagnostic: None,
        })
    }
}

fn code_execution_grader() -> CodeExecutionGrader {
    CodeExecutionGrader::new(Rc::new(PassingExecutor))
}

/// LiveCodeBench ground-truth payload shape (`public_test_cases` JSON array).
const LCB_GOLD: &str =
    r#"{"public_test_cases":[{"input":"1\n3","output":"[4]"}],"metadata":{"func_name":"add"}}"#;

#[tokio::test]
async fn every_registered_grader_grades_a_real_input() {
    // (oracle id, response, ground truth, expected `correct`, expected export name)
    let cases: Vec<(&str, &str, &str, bool)> = vec![
        ("exact_match", "42", "42", true),
        ("exact_match", "42", "43", false),
        ("math", "The answer is \\boxed{42}", "42", true),
        ("math", "The answer is \\boxed{41}", "42", false),
        ("multiple_choice", "The answer is (B).", "B", true),
        ("multiple_choice", "The answer is (B).", "C", false),
        (
            "code_execution",
            "```python\nclass Solution:\n    def add(self, left, right):\n        return (left + right,)\n```",
            LCB_GOLD,
            true,
        ),
        (
            "code_execution",
            "no code block in this response",
            LCB_GOLD,
            false,
        ),
        ("lighteval_expr", "work \\boxed{42}", "42", true),
        ("lighteval_expr", "work \\boxed{41}", "42", false),
        (
            "lighteval_latex",
            "\\boxed{1/2}",
            "solution \\boxed{\\frac{1}{2}}",
            true,
        ),
        ("lighteval_latex", "\\boxed{1/3}", "\\boxed{1/2}", false),
        ("lighteval_gpqa", "reason\nAnswer: C", "C", true),
        ("lighteval_gpqa", "reason\nAnswer: C", "D", false),
        ("lighteval_gsm8k", "#### 24", "work\n#### 24", true),
        ("lighteval_gsm8k", "#### 25", "work\n#### 24", false),
        ("mmlu_pro", "Reasoning. The answer is (J)", "J", true),
        ("mmlu_pro", "Reasoning. The answer is (J)", "A", false),
    ];

    let mut graded = std::collections::BTreeSet::new();
    for (oracle_id, response, gold, expected) in cases {
        let grader: Rc<dyn Grader> = if oracle_id == "code_execution" {
            Rc::new(code_execution_grader())
        } else {
            (registration_for(oracle_id).factory)()
        };
        assert_eq!(grader.export_name(), oracle_id);
        let result = grader
            .grade(response, gold)
            .await
            .unwrap_or_else(|error| panic!("{oracle_id}: grade failed: {error}"));
        assert_eq!(
            result.correct, expected,
            "{oracle_id}: grade({response:?}, {gold:?}) -> {result:?}"
        );
        println!(
            "GRADE oracle_id={oracle_id} response={response:?} gold={gold:?} \
             correct={} unparsed={} extracted={:?} reasoning={:?}",
            result.correct, result.unparsed, result.extracted, result.reasoning
        );
        graded.insert(oracle_id);
    }

    // Every one of the nine oracle graders must appear above; a silently
    // skipped grader is not covered.
    let expected: std::collections::BTreeSet<&str> =
        ORACLE_GRADERS.iter().map(|(id, _)| *id).collect();
    assert_eq!(
        graded, expected,
        "grading coverage does not match the oracle set"
    );
}
