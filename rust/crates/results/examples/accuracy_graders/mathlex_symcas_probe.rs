// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Replay the pinned Python math-grader oracle corpora, separating the two
//! measurements:
//!
//! - **pipeline**: the case's native family grader grades (response,
//!   ground_truth) exactly as in production — this is the baseline.
//! - **engine-only**: the mathlex+symcas prototype compares an EXTRACTED
//!   answer pair. Extraction is labeled by source: the oracle's own recorded
//!   extraction for the shapes corpus rows that carry one — 2,500
//!   reference-indexed MATH-500 rows plus 261 inline-gold rows
//!   (`extract_source=oracle-extraction`) — or the native math grader's ported
//!   extraction for `math`-family rows (`extract_source=math-native`). The
//!   latex/expression graders report the whole stripped response in
//!   `GradingResult.extracted`, so their rows are never fed prose to the
//!   engine: they are pipeline-only (`engine-input-unavailable`).
//!
//! Usage: `mathlex_symcas_probe <corpus.json>...`. The report records the
//! oracle verdict (`correct`, nested `result.correct`, or `oracle` field),
//! the adjudicated `expected` verdict where the corpus carries one, and both
//! measurements per case; it never changes production grading behavior.

use std::time::Instant;

use aiperf_results::accuracy::Grader;
use aiperf_results::accuracy::graders::{
    ExactMatchGrader, ExpressionGrader, GpqaGrader, Gsm8kGrader, LatexGrader, MathGrader,
    MmluProGrader, MultipleChoiceGrader, PrototypeVerdict, symbolic_equivalent,
};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
struct Corpus {
    oracle_revision: String,
    /// Source tables for `ground_truth_ref` cases (e.g. `inputs.math500[i]`).
    inputs: Option<Value>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    id: String,
    grader: String,
    response: String,
    ground_truth: Option<String>,
    /// Index into `inputs.math500` for the shapes corpus.
    ground_truth_ref: Option<usize>,
    /// The oracle's own extraction records (shapes corpus).
    prediction: Option<Extraction>,
    gold: Option<Extraction>,
    correct: Option<bool>,
    /// The adjudicated corpus records the oracle verdict under `oracle` and
    /// the adjudicated verdict under `expected`.
    oracle: Option<bool>,
    expected: Option<bool>,
    math_mode: Option<String>,
    result: Option<NestedResult>,
}

#[derive(Deserialize)]
struct Extraction {
    fallback: Option<String>,
    value_type: Option<String>,
}

#[derive(Deserialize)]
struct NestedResult {
    correct: Option<bool>,
}

/// The symbolic-equivalence families this prototype measures.
const SYMBOLIC_FAMILIES: &[&str] = &["math", "expression", "latex"];

fn bump(map: &mut serde_json::Map<String, Value>, key: String) {
    let entry = map.entry(key).or_insert_with(|| json!(0));
    *entry = json!(entry.as_u64().unwrap_or(0) + 1);
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    if paths.is_empty() {
        return Err("at least one corpus path is required".into());
    }
    let graders: Vec<Box<dyn Grader>> = vec![
        Box::new(ExactMatchGrader),
        Box::new(MultipleChoiceGrader::new()),
        Box::new(MmluProGrader::new()),
        Box::new(Gsm8kGrader::new()),
        Box::new(MathGrader::new()),
        Box::new(ExpressionGrader::default()),
        Box::new(LatexGrader::default()),
        Box::new(GpqaGrader::new()),
    ];
    let math_grader = MathGrader::new();
    let mut rows = Vec::<Value>::new();
    let mut class_counts = serde_json::Map::<String, Value>::new();
    let mut channel_counts = serde_json::Map::<String, Value>::new();
    let mut unsupported_counts = serde_json::Map::<String, Value>::new();
    let mut skipped = serde_json::Map::<String, Value>::new();
    let mut engine_micros = Vec::<u128>::new();
    let mut corpora = Vec::<Value>::new();
    let mut verdict_rows = 0u64;
    // Agreement accounting, computed per row and totaled here.
    let mut pipeline_agree = 0u64;
    let mut union_agree = 0u64;
    let mut engine_rows = 0u64;
    let mut pipeline_overcredit = 0u64;
    let mut engine_overcredit = 0u64;
    let mut union_overcredit = 0u64;

    for path in &paths {
        let corpus: Corpus = serde_json::from_slice(&std::fs::read(path)?)?;
        let mut corpus_rows = 0usize;
        let mut corpus_verdict_rows = 0usize;
        for case in &corpus.cases {
            corpus_rows += 1;
            if !SYMBOLIC_FAMILIES.contains(&case.grader.as_str()) {
                bump(&mut skipped, "grader-out-of-scope".to_string());
                continue;
            }
            let oracle = case
                .correct
                .or_else(|| case.result.as_ref().and_then(|r| r.correct))
                .or(case.oracle);
            let Some(oracle) = oracle else {
                bump(&mut skipped, "no-oracle-verdict".to_string());
                continue;
            };
            corpus_verdict_rows += 1;
            verdict_rows += 1;
            // Reference text: an inline ground truth, else the shapes corpus's
            // indexed MATH-500 answer, else the oracle's extracted gold.
            let reference = case
                .ground_truth
                .clone()
                .or_else(|| {
                    case.ground_truth_ref.and_then(|index| {
                        corpus
                            .inputs
                            .as_ref()?
                            .get("math500")?
                            .as_array()?
                            .get(index)?
                            .get("answer")?
                            .as_str()
                            .map(str::to_string)
                    })
                })
                .or_else(|| case.gold.as_ref().and_then(|g| g.fallback.clone()));
            let Some(reference) = reference else {
                bump(&mut skipped, "no-reference".to_string());
                continue;
            };
            // Pipeline measurement: the production grader on the raw inputs.
            let grader = graders
                .iter()
                .find(|grader| grader.name() == case.grader)
                .ok_or_else(|| format!("unknown grader {}", case.grader))?;
            let pipeline = match grader.grade(&case.response, &reference).await {
                Ok(result) => result.correct,
                Err(error) => {
                    bump(&mut class_counts, "grader-error".to_string());
                    rows.push(json!({
                        "corpus": path,
                        "id": case.id,
                        "grader": case.grader,
                        "oracle": oracle,
                        "class": "grader-error",
                        "error": error.to_string(),
                    }));
                    continue;
                }
            };
            // Engine-only measurement, only where a genuine extraction exists.
            let engine_input: Option<(String, String, &'static str)> = if let Some(pair) = case
                .prediction
                .as_ref()
                .and_then(|p| p.fallback.clone())
                .filter(|text| !text.is_empty())
                .map(|prediction_fallback| {
                    let gold_fallback = case
                        .gold
                        .as_ref()
                        .and_then(|g| g.fallback.clone())
                        .filter(|text| !text.is_empty());
                    (prediction_fallback, gold_fallback)
                }) {
                match pair {
                    (prediction, Some(gold)) => Some((prediction, gold, "oracle-extraction")),
                    (prediction, None) => {
                        Some((prediction, reference.clone(), "oracle-extraction-pred-only"))
                    }
                }
            } else if case.grader == "math" {
                // The math grader's extraction is the ported oracle
                // extraction; latex/expression graders report the whole
                // response in `extracted`, so their rows are pipeline-only.
                let (extracted, _fallback) = math_grader.extract_answer(&case.response);
                if extracted.is_empty() {
                    None
                } else {
                    Some((extracted, reference.clone(), "math-native"))
                }
            } else {
                None
            };
            let engine = match engine_input {
                Some((prediction, gold, extract_source)) => {
                    let started = Instant::now();
                    let verdict = symbolic_equivalent(&prediction, &gold);
                    let micros = started.elapsed().as_micros();
                    engine_micros.push(micros);
                    let (equivalent, channel) = match &verdict {
                        PrototypeVerdict::Equivalent(channel) => {
                            bump(&mut channel_counts, (*channel).to_string());
                            (true, Value::String((*channel).to_string()))
                        }
                        PrototypeVerdict::NotEquivalent => (false, Value::Null),
                        PrototypeVerdict::Unsupported(reason) => {
                            bump(&mut unsupported_counts, reason.clone());
                            (false, Value::String(format!("unsupported:{reason}")))
                        }
                        PrototypeVerdict::Panic => {
                            bump(&mut unsupported_counts, "panic".to_string());
                            (false, Value::String("panic".to_string()))
                        }
                    };
                    engine_rows += 1;
                    Some((equivalent, channel, extract_source, micros))
                }
                None => {
                    bump(&mut skipped, "engine-input-unavailable".to_string());
                    None
                }
            };
            let engine_equivalent = engine.as_ref().map(|(eq, _, _, _)| *eq);
            let union = pipeline || engine_equivalent.unwrap_or(false);
            let class = match (pipeline, engine_equivalent, oracle) {
                (true, Some(true), true) => "confirm-true",
                (true, Some(true), false) => "overcredit-both",
                (true, Some(false), true) => "native-true-engine-blind",
                (true, Some(false), false) => "native-overcredit",
                (false, Some(true), true) => "fixed-by-engine",
                (false, Some(true), false) => "engine-overcredit",
                (false, Some(false), true) => "miss-persists",
                (false, Some(false), false) => "confirm-false",
                (true, None, true) => "confirm-true-pipeline-only",
                (true, None, false) => "native-overcredit-pipeline-only",
                (false, None, true) => "miss-pipeline-only",
                (false, None, false) => "confirm-false-pipeline-only",
            };
            bump(&mut class_counts, class.to_string());
            if pipeline == oracle {
                pipeline_agree += 1;
            } else if pipeline && !oracle {
                pipeline_overcredit += 1;
            }
            if union == oracle {
                union_agree += 1;
            }
            if engine_equivalent == Some(true) && !oracle {
                engine_overcredit += 1;
            }
            if union && !oracle {
                union_overcredit += 1;
            }
            let mut row = json!({
                "corpus": path,
                "id": case.id,
                "grader": case.grader,
                "math_mode": case.math_mode,
                "oracle": oracle,
                "pipeline_native": pipeline,
                "class": class,
            });
            if let Some(expected) = case.expected {
                row["expected"] = json!(expected);
            }
            if let Some((equivalent, channel, extract_source, micros)) = engine {
                row["engine"] = json!({
                    "equivalent": equivalent,
                    "channel": channel,
                    "extract_source": extract_source,
                    "micros": micros,
                    "prediction_value_type": case.prediction.as_ref().and_then(|p| p.value_type.as_deref()),
                    "gold_value_type": case.gold.as_ref().and_then(|g| g.value_type.as_deref()),
                });
            }
            rows.push(row);
        }
        corpora.push(json!({
            "path": path,
            "oracle_revision": corpus.oracle_revision,
            "rows": corpus_rows,
            "verdict_rows": corpus_verdict_rows,
        }));
    }

    engine_micros.sort_unstable();
    let timing = if engine_micros.is_empty() {
        json!({"calls": 0})
    } else {
        json!({
            "calls": engine_micros.len(),
            "mean_micros": engine_micros.iter().sum::<u128>() / engine_micros.len() as u128,
            "p50_micros": engine_micros[engine_micros.len() / 2],
            "max_micros": engine_micros[engine_micros.len() - 1],
        })
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "probe": "mathlex_symcas_probe",
            "dependency_revisions": {
                "mathlex": aiperf_results::accuracy::graders::MATHLEX_VERSION,
                "symcas": aiperf_results::accuracy::graders::SYMCAS_VERSION,
            },
            "corpora": corpora,
            "summary": {
                "verdict_rows": verdict_rows,
                "pipeline_agree_with_oracle": pipeline_agree,
                "union_agree_with_oracle": union_agree,
                "engine_rows": engine_rows,
                "pipeline_overcredit": pipeline_overcredit,
                "engine_overcredit": engine_overcredit,
                "union_overcredit": union_overcredit,
                "classes": class_counts,
                "equivalence_channels": channel_counts,
                "unsupported_reasons": unsupported_counts,
                "skipped": skipped,
                "engine_timing": timing,
            },
            "cases": rows,
        }))?
    );
    Ok(())
}
