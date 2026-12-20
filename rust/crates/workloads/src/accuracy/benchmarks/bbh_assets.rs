// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Embedded DeepEval BigBench-Hard CoT / shot prompt assets.
//!
//! Vendored from `deepeval.benchmarks.big_bench_hard.{cot,shot}_prompts` so the
//! native BBH loader gets its canonical per-subtask prompt without Python or a
//! network fetch (the assets are bundled by DeepEval, not published on the Hub).

/// The canonical CoT prompt asset for a BBH subtask (`task.value`).
pub fn bbh_cot_prompt(task: &str) -> Option<&'static str> {
    Some(match task {
        "boolean_expressions" => {
            include_str!("../../../assets/accuracy/bbh/cot_prompts/boolean_expressions.txt")
        }
        "causal_judgement" => {
            include_str!("../../../assets/accuracy/bbh/cot_prompts/causal_judgement.txt")
        }
        "date_understanding" => {
            include_str!("../../../assets/accuracy/bbh/cot_prompts/date_understanding.txt")
        }
        "disambiguation_qa" => {
            include_str!("../../../assets/accuracy/bbh/cot_prompts/disambiguation_qa.txt")
        }
        "dyck_languages" => {
            include_str!("../../../assets/accuracy/bbh/cot_prompts/dyck_languages.txt")
        }
        "formal_fallacies" => {
            include_str!("../../../assets/accuracy/bbh/cot_prompts/formal_fallacies.txt")
        }
        "geometric_shapes" => {
            include_str!("../../../assets/accuracy/bbh/cot_prompts/geometric_shapes.txt")
        }
        "hyperbaton" => include_str!("../../../assets/accuracy/bbh/cot_prompts/hyperbaton.txt"),
        "logical_deduction_five_objects" => {
            include_str!(
                "../../../assets/accuracy/bbh/cot_prompts/logical_deduction_five_objects.txt"
            )
        }
        "logical_deduction_seven_objects" => {
            include_str!(
                "../../../assets/accuracy/bbh/cot_prompts/logical_deduction_seven_objects.txt"
            )
        }
        "logical_deduction_three_objects" => {
            include_str!(
                "../../../assets/accuracy/bbh/cot_prompts/logical_deduction_three_objects.txt"
            )
        }
        "movie_recommendation" => {
            include_str!("../../../assets/accuracy/bbh/cot_prompts/movie_recommendation.txt")
        }
        "multistep_arithmetic_two" => {
            include_str!("../../../assets/accuracy/bbh/cot_prompts/multistep_arithmetic_two.txt")
        }
        "navigate" => include_str!("../../../assets/accuracy/bbh/cot_prompts/navigate.txt"),
        "object_counting" => {
            include_str!("../../../assets/accuracy/bbh/cot_prompts/object_counting.txt")
        }
        "penguins_in_a_table" => {
            include_str!("../../../assets/accuracy/bbh/cot_prompts/penguins_in_a_table.txt")
        }
        "reasoning_about_colored_objects" => {
            include_str!(
                "../../../assets/accuracy/bbh/cot_prompts/reasoning_about_colored_objects.txt"
            )
        }
        "ruin_names" => include_str!("../../../assets/accuracy/bbh/cot_prompts/ruin_names.txt"),
        "salient_translation_error_detection" => {
            include_str!(
                "../../../assets/accuracy/bbh/cot_prompts/salient_translation_error_detection.txt"
            )
        }
        "snarks" => include_str!("../../../assets/accuracy/bbh/cot_prompts/snarks.txt"),
        "sports_understanding" => {
            include_str!("../../../assets/accuracy/bbh/cot_prompts/sports_understanding.txt")
        }
        "temporal_sequences" => {
            include_str!("../../../assets/accuracy/bbh/cot_prompts/temporal_sequences.txt")
        }
        "tracking_shuffled_objects_five_objects" => {
            include_str!(
                "../../../assets/accuracy/bbh/cot_prompts/tracking_shuffled_objects_five_objects.txt"
            )
        }
        "tracking_shuffled_objects_seven_objects" => {
            include_str!(
                "../../../assets/accuracy/bbh/cot_prompts/tracking_shuffled_objects_seven_objects.txt"
            )
        }
        "tracking_shuffled_objects_three_objects" => {
            include_str!(
                "../../../assets/accuracy/bbh/cot_prompts/tracking_shuffled_objects_three_objects.txt"
            )
        }
        "web_of_lies" => include_str!("../../../assets/accuracy/bbh/cot_prompts/web_of_lies.txt"),
        "word_sorting" => include_str!("../../../assets/accuracy/bbh/cot_prompts/word_sorting.txt"),
        _ => return None,
    })
}

/// The canonical non-CoT (shot) prompt asset for a BBH subtask.
pub fn bbh_shot_prompt(task: &str) -> Option<&'static str> {
    Some(match task {
        "boolean_expressions" => {
            include_str!("../../../assets/accuracy/bbh/shot_prompts/boolean_expressions.txt")
        }
        "causal_judgement" => {
            include_str!("../../../assets/accuracy/bbh/shot_prompts/causal_judgement.txt")
        }
        "date_understanding" => {
            include_str!("../../../assets/accuracy/bbh/shot_prompts/date_understanding.txt")
        }
        "disambiguation_qa" => {
            include_str!("../../../assets/accuracy/bbh/shot_prompts/disambiguation_qa.txt")
        }
        "dyck_languages" => {
            include_str!("../../../assets/accuracy/bbh/shot_prompts/dyck_languages.txt")
        }
        "formal_fallacies" => {
            include_str!("../../../assets/accuracy/bbh/shot_prompts/formal_fallacies.txt")
        }
        "geometric_shapes" => {
            include_str!("../../../assets/accuracy/bbh/shot_prompts/geometric_shapes.txt")
        }
        "hyperbaton" => include_str!("../../../assets/accuracy/bbh/shot_prompts/hyperbaton.txt"),
        "logical_deduction_five_objects" => {
            include_str!(
                "../../../assets/accuracy/bbh/shot_prompts/logical_deduction_five_objects.txt"
            )
        }
        "logical_deduction_seven_objects" => {
            include_str!(
                "../../../assets/accuracy/bbh/shot_prompts/logical_deduction_seven_objects.txt"
            )
        }
        "logical_deduction_three_objects" => {
            include_str!(
                "../../../assets/accuracy/bbh/shot_prompts/logical_deduction_three_objects.txt"
            )
        }
        "movie_recommendation" => {
            include_str!("../../../assets/accuracy/bbh/shot_prompts/movie_recommendation.txt")
        }
        "multistep_arithmetic_two" => {
            include_str!("../../../assets/accuracy/bbh/shot_prompts/multistep_arithmetic_two.txt")
        }
        "navigate" => include_str!("../../../assets/accuracy/bbh/shot_prompts/navigate.txt"),
        "object_counting" => {
            include_str!("../../../assets/accuracy/bbh/shot_prompts/object_counting.txt")
        }
        "penguins_in_a_table" => {
            include_str!("../../../assets/accuracy/bbh/shot_prompts/penguins_in_a_table.txt")
        }
        "reasoning_about_colored_objects" => {
            include_str!(
                "../../../assets/accuracy/bbh/shot_prompts/reasoning_about_colored_objects.txt"
            )
        }
        "ruin_names" => include_str!("../../../assets/accuracy/bbh/shot_prompts/ruin_names.txt"),
        "salient_translation_error_detection" => {
            include_str!(
                "../../../assets/accuracy/bbh/shot_prompts/salient_translation_error_detection.txt"
            )
        }
        "snarks" => include_str!("../../../assets/accuracy/bbh/shot_prompts/snarks.txt"),
        "sports_understanding" => {
            include_str!("../../../assets/accuracy/bbh/shot_prompts/sports_understanding.txt")
        }
        "temporal_sequences" => {
            include_str!("../../../assets/accuracy/bbh/shot_prompts/temporal_sequences.txt")
        }
        "tracking_shuffled_objects_five_objects" => {
            include_str!(
                "../../../assets/accuracy/bbh/shot_prompts/tracking_shuffled_objects_five_objects.txt"
            )
        }
        "tracking_shuffled_objects_seven_objects" => {
            include_str!(
                "../../../assets/accuracy/bbh/shot_prompts/tracking_shuffled_objects_seven_objects.txt"
            )
        }
        "tracking_shuffled_objects_three_objects" => {
            include_str!(
                "../../../assets/accuracy/bbh/shot_prompts/tracking_shuffled_objects_three_objects.txt"
            )
        }
        "web_of_lies" => include_str!("../../../assets/accuracy/bbh/shot_prompts/web_of_lies.txt"),
        "word_sorting" => {
            include_str!("../../../assets/accuracy/bbh/shot_prompts/word_sorting.txt")
        }
        _ => return None,
    })
}

/// All 27 BBH subtask ids (matches the native registry / DeepEval enum).
pub const BBH_TASKS: &[&str] = &[
    "boolean_expressions",
    "causal_judgement",
    "date_understanding",
    "disambiguation_qa",
    "dyck_languages",
    "formal_fallacies",
    "geometric_shapes",
    "hyperbaton",
    "logical_deduction_five_objects",
    "logical_deduction_seven_objects",
    "logical_deduction_three_objects",
    "movie_recommendation",
    "multistep_arithmetic_two",
    "navigate",
    "object_counting",
    "penguins_in_a_table",
    "reasoning_about_colored_objects",
    "ruin_names",
    "salient_translation_error_detection",
    "snarks",
    "sports_understanding",
    "temporal_sequences",
    "tracking_shuffled_objects_five_objects",
    "tracking_shuffled_objects_seven_objects",
    "tracking_shuffled_objects_three_objects",
    "web_of_lies",
    "word_sorting",
];
