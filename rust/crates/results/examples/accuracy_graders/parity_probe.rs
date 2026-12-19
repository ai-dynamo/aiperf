// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Replay oracle cases through the actual native public graders.

use aiperf_results::accuracy::Grader;
use aiperf_results::accuracy::graders::{
    ExactMatchGrader, ExpressionGrader, GpqaGrader, Gsm8kGrader, LatexGrader, MathGrader,
    MmluProGrader, MultipleChoiceGrader,
};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
struct Corpus {
    oracle_revision: String,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    id: String,
    grader: String,
    response: String,
    ground_truth: String,
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("corpus path required")?;
    let corpus: Corpus = serde_json::from_slice(&std::fs::read(path)?)?;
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
    let mut rows = Vec::<Value>::new();
    for case in &corpus.cases {
        let grader = graders
            .iter()
            .find(|grader| grader.name() == case.grader)
            .ok_or_else(|| format!("unknown grader {}", case.grader))?;
        let outcome = match grader.grade(&case.response, &case.ground_truth).await {
            Ok(result) => json!({"result": result}),
            Err(error) => json!({"error": error.to_string()}),
        };
        rows.push(json!({"id": case.id, "grader": case.grader, "outcome": outcome}));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "oracle_revision": corpus.oracle_revision,
            "cases": rows,
        }))?
    );
    Ok(())
}
