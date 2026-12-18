// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Default pure companion for every pinned chat protocol, input, metric and inventory vector.

use super::*;

#[test]
fn chat_command_matches_pinned_oracle_golden() {
    if crate::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(chat_command_matches_pinned_oracle_golden)
        ),
        &[],
    ) {
        return;
    }
    let _guard = CHAT_ENV_GUARD.lock().unwrap();
    let _knobs = [
        ChatEnvRestore::set(CHAT_CONNECT_TIMEOUT_ENV, "10.0"),
        ChatEnvRestore::set(CHAT_READ_TIMEOUT_ENV, "300.0"),
    ];
    let golden = golden();
    let mut failures = Vec::new();
    let mut seen_divergences = Vec::new();
    check_pure_cases(&golden, &mut failures, &mut seen_divergences);
    assert_stats_inventory(&golden);
    for case in golden["stats_cases"].as_array().unwrap() {
        let chunks: Vec<Chunk> = case["events"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|event| {
                let (content, reasoning) = split_delta(&event["delta"]);
                if content.is_empty() && reasoning.is_empty() {
                    None
                } else {
                    Some(Chunk {
                        perf_ns: event["perf_ns"].as_i64().unwrap().max(0) as u128,
                        content,
                        reasoning,
                    })
                }
            })
            .collect();
        let last_usage = (!case["usage"].is_null()).then(|| case["usage"].clone());
        check_stats_case(
            case,
            observe_chunks(&chunks, last_usage.as_ref()),
            &mut failures,
            &mut seen_divergences,
        );
    }
    finish_assertions(seen_divergences, failures);
}

fn observe_chunks(chunks: &[Chunk], last_usage: Option<&Value>) -> StatsObservation {
    let first_perf = chunks.first().map(|chunk| chunk.perf_ns);
    let last_perf = chunks.last().map(|chunk| chunk.perf_ns);
    let isl = last_usage.and_then(prompt_tokens);
    let cache_read = last_usage.and_then(cache_read_tokens);
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
    let output: String = chunks.iter().map(|chunk| chunk.content.as_str()).collect();
    let reasoning: String = chunks
        .iter()
        .map(|chunk| chunk.reasoning.as_str())
        .collect();
    // The production turn-result computation, shared with `run_turn`.
    let (block, assistant_text) = turn_stats_and_assistant_text(chunks, last_usage, &tokenizer);
    let osl = combine_osl(
        count_generated_side(&tokenizer, &output),
        count_generated_side(&tokenizer, &reasoning),
    )
    .0;
    let actual_metrics = derive_metrics(first_perf, last_perf, osl, isl, cache_read);
    // Production counting must agree with the oracle's real o200k counts.
    let actual_counts = json!({
        "output_tokens": count_generated_side(&tokenizer, &output).flatten(),
        "reasoning_tokens": count_generated_side(&tokenizer, &reasoning).flatten(),
    });
    StatsObservation {
        actual_metrics,
        actual_counts,
        block,
        assistant_text,
        isl,
        cache_read,
    }
}
