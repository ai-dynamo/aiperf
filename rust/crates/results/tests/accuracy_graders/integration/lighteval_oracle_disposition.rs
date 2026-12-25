// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The native `lighteval_expr` / `lighteval_latex` graders against the
//! oracle-captured corpora.
//!
//! Every corpus here was produced by running the pinned oracle
//! (`62510dc2b2d86a2d7a07be1a4eacdefb03369f89`) over the same inputs:
//!
//! - the `math_grading_oracle.json` corpus carries the full oracle
//!   `GradingResult` for each row (the oracle's `lighteval_grader`);
//! - the `oracle_gate4b.json` and `oracle_math500.json.zst` goldens
//!   carry the oracle verdict for each row.
//!
//! The native graders are a bounded approximation that never claims oracle
//! comparability; the oracle-exact path is the default `python` engine. Their
//! disagreement with the oracle is bounded to the adjudicated departure
//! classes declared below. These tests pin that boundary: a change that adds a disagreement
//! class fails loudly instead of silently moving the engine further from the
//! oracle.
//!
//! What the pin is and is not:
//!
//! - It is a **disagreement** pin. It compares native against the oracle, so a
//!   native verdict that is mathematically wrong in the same way the oracle is
//!   wrong produces no disagreement and passes silently. Those rows are not
//!   invisible by accident: the ones this record names are pinned individually
//!   by [`native_inherits_the_oracles_implicit_multiplication_verdicts`], and
//!   the rest is stated as a limit rather than claimed as coverage.
//! - It covers the `expression` and `latex` graders only. `gsm8k` rows in these
//!   corpora are skipped, so no closure claim here reaches the native GSM8K
//!   grader, and the row total below is the expression/latex count.

use aiperf_results::accuracy::Grader;
use aiperf_results::accuracy::graders::{ExpressionGrader, LatexGrader};

const CONTRACTS_CORPUS: &str = include_str!("../../../../../contracts/math_grading_oracle.json");
const GATE4B_CORPUS: &str = include_str!("../gold/oracle_gate4b.json");
const MATH500_CORPUS: &[u8] = include_bytes!("../gold/oracle_math500.json.zst");

// Capture provenance, independent of the live grader protocol identity.
const FIXTURE_CAPTURE_REVISION: &str = "62510dc2b2d86a2d7a07be1a4eacdefb03369f89";

/// Rows the oracle credits and the native engine cannot prove. Each is a
/// declared departure class: the two
/// symbolic-equivalence rows are the disclosed CAS residual (the oracle's CAS
/// proves `(x+1)^2 == x^2+2x+1`, the bounded evaluator does not, so here the
/// oracle is mathematically right and native abstains; this is distinct from
/// the "outside the value model" class, which is `\binom`/`\log`/`\pi`), the
/// multifactorial rows
/// are the adjudicated `oracle-wrong` class (the oracle reads `3!!` as
/// `(3!)!`), and `latex-implicit-mult-5` is the implicit-call class (the oracle
/// credits `2(3)` against `5`).
const ABSTAINED: &[(&str, &[&str])] = &[
    (
        "contracts",
        &["latex-delimited", "control-latex-symbolic-residual"],
    ),
    (
        "gate4b",
        &[
            "expr-boxed-factorial",
            "latex-factorial",
            "latex-implicit-mult-5",
        ],
    ),
    ("math500", &[]),
];

/// Rows the native engine credits and the oracle rejects. The native accuracy
/// record declares these as the adjudicated `oracle-wrong` multifactorial
/// class; the frozen-scope rule forbids adding more.
const OVERCLAIMED: &[(&str, &[&str])] = &[
    ("contracts", &[]),
    ("gate4b", &["expr-boxed-factorial-3", "latex-factorial-3"]),
    ("math500", &[]),
];

struct Row {
    id: String,
    grader: String,
    oracle_correct: bool,
    native_correct: bool,
    native_reasoning: String,
}

/// Grade every `expression` / `latex` row of one corpus with the native
/// graders. `oracle_correct` reads the row's `correct` field, or the full
/// `result.correct` when the corpus carries full oracle results.
async fn native_verdicts(corpus: &serde_json::Value) -> Vec<Row> {
    assert_eq!(
        corpus["oracle_revision"].as_str(),
        Some(FIXTURE_CAPTURE_REVISION),
        "the corpus must be the pinned capture"
    );
    let expression = ExpressionGrader::default();
    let latex = LatexGrader::default();
    let mut rows = Vec::new();
    for case in corpus["cases"].as_array().expect("cases array") {
        let grader: &dyn Grader = match case["grader"].as_str().expect("grader") {
            "expression" => &expression,
            "latex" => &latex,
            _ => continue,
        };
        let response = case["response"].as_str().expect("response");
        let gold = case["ground_truth"].as_str().expect("ground_truth");
        let native = grader.grade(response, gold).await.expect("native grade");
        let oracle_correct = case["result"]["correct"]
            .as_bool()
            .or_else(|| case["correct"].as_bool())
            .expect("oracle verdict");
        rows.push(Row {
            id: case["id"].as_str().expect("id").to_string(),
            grader: grader.name().to_string(),
            oracle_correct,
            native_correct: native.correct,
            native_reasoning: native.reasoning.unwrap_or_default(),
        });
    }
    rows
}

fn corpus(name: &str) -> serde_json::Value {
    match name {
        "contracts" => serde_json::from_str(CONTRACTS_CORPUS).expect("contracts corpus"),
        "gate4b" => serde_json::from_str(GATE4B_CORPUS).expect("gate4b corpus"),
        "math500" => {
            serde_json::from_str(&aiperf_core::fsio::test_util::decode_str(MATH500_CORPUS))
                .expect("math500 corpus")
        }
        other => panic!("unknown corpus {other}"),
    }
}

/// The ids of the rows matching `keep`, sorted: the pin is a set comparison, so
/// a corpus reorder that keeps the same rows does not fail it.
fn ids(rows: &[Row], keep: impl Fn(&Row) -> bool) -> Vec<String> {
    let mut ids: Vec<String> = rows
        .iter()
        .filter(|row| keep(row))
        .map(|row| row.id.clone())
        .collect();
    ids.sort();
    ids
}

fn pinned(table: &[(&str, &[&str])], name: &str) -> Vec<String> {
    let mut pinned: Vec<String> = table
        .iter()
        .find(|(corpus, _)| *corpus == name)
        .unwrap_or_else(|| panic!("no pinned set for {name}"))
        .1
        .iter()
        .map(|id| id.to_string())
        .collect();
    pinned.sort();
    pinned
}

/// The native engine's disagreement with the oracle is exactly the declared
/// departure classes, on every corpus.
#[tokio::test]
async fn native_extractive_graders_match_the_declared_departures() {
    let mut total = 0usize;
    for (name, _) in ABSTAINED {
        let rows = native_verdicts(&corpus(name)).await;
        assert!(!rows.is_empty(), "{name}: the corpus must carry rows");
        total += rows.len();
        assert_eq!(
            ids(&rows, |row| row.oracle_correct && !row.native_correct),
            pinned(ABSTAINED, name),
            "{name}: rows the oracle credits and the native engine cannot prove"
        );
        assert_eq!(
            ids(&rows, |row| row.native_correct && !row.oracle_correct),
            pinned(OVERCLAIMED, name),
            "{name}: rows the native engine credits and the oracle rejects"
        );
    }
    assert_eq!(total, 59 + 57 + 1068, "corpus row count");
}

/// Diagnostic detail for the overclaimed rows, printed with `-- --nocapture`.
///
/// This is a diagnostic companion to
/// [`native_extractive_graders_match_the_declared_departures`], not a second
/// pin, so it must not pass vacuously: a corpus whose pinned overclaim set is
/// non-empty must actually produce those rows here.
#[tokio::test]
async fn native_extractive_overclaim_detail() {
    for (name, _) in OVERCLAIMED {
        let expected = pinned(OVERCLAIMED, name);
        let mut printed = Vec::new();
        for row in native_verdicts(&corpus(name)).await {
            if row.native_correct && !row.oracle_correct {
                println!(
                    "OVERCLAIM {name} {} [{}]: {}",
                    row.id, row.grader, row.native_reasoning
                );
                printed.push(row.id);
            }
        }
        printed.sort();
        assert_eq!(
            printed, expected,
            "{name}: the diagnostic must cover the pinned overclaims"
        );
    }
}

/// Rows where native and the oracle agree on a verdict the mathematics does not
/// support. The disagreement pin above cannot see these: there is no
/// disagreement to see. They are disclosed here rather than left to be
/// discovered, and they are inherited, not adjudicated — the native engine
/// reproduces the oracle's implicit-multiplication reading instead of deciding
/// it independently.
///
/// `2(3)` is `6`. Against gold `2` the oracle credits it and native credits it
/// too; against gold `6` the oracle rejects it and native rejects it too. Native
/// therefore inherits the oracle's reading in both directions - it credits a
/// false answer and rejects a true one. The latex/boxed forms return false for
/// both golds, which is right against `5` (the oracle credits that false answer,
/// so the row is in `ABSTAINED`) and wrong against `6` (both reject a true one).
///
/// If this test fails because native stopped inheriting the oracle's reading,
/// that is an improvement: move the row into the disagreement pin and delete it
/// from the table below.
#[tokio::test]
async fn native_inherits_the_oracles_implicit_multiplication_verdicts() {
    const SHARED: &[(&str, bool)] = &[
        // (row id, the oracle's - and native's - verdict)
        ("expr-implicit-mult", false),
        ("expr-implicit-mult-2", true),
        ("expr-boxed-implicit-mult", false),
        ("latex-implicit-mult", false),
    ];
    let rows = native_verdicts(&corpus("gate4b")).await;
    for (id, oracle_correct) in SHARED {
        let row = rows
            .iter()
            .find(|row| row.id == *id)
            .unwrap_or_else(|| panic!("gate4b: missing row {id}"));
        assert_eq!(
            row.oracle_correct, *oracle_correct,
            "gate4b/{id}: the corpus verdict moved"
        );
        assert_eq!(
            row.native_correct, *oracle_correct,
            "gate4b/{id}: native must inherit the oracle's verdict here; \
             if it now decides this independently, move the row into the disagreement pin"
        );
    }
}
