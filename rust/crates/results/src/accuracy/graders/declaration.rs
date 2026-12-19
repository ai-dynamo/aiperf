// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Link-time declarations for native accuracy graders.
//!
//! The [`Grader`](crate::accuracy::Grader) extension seam owns its
//! registration slice in the `accuracy` module; each grader declares its own
//! record here, and the runtime registry reads the collected set through
//! [`crate::accuracy::grader_declarations`]. A linked record is inert
//! until a consumer reads the slice.

use std::rc::Rc;

use linkme::distributed_slice;

use crate::accuracy::graders::{
    CodeExecutionGrader, ExactMatchGrader, ExpressionGrader, GpqaGrader, Gsm8kGrader, LatexGrader,
    MathGrader, MmluProGrader, MultipleChoiceGrader,
};

macro_rules! accuracy_grader_declaration {
    ($registration:ident, $name:literal, $plugin_id:literal, [$($alias:literal),* $(,)?], $constructor:expr) => {
        #[distributed_slice($crate::accuracy::GRADER_REGISTRATIONS)]
        static $registration: $crate::accuracy::GraderRegistration =
            $crate::accuracy::GraderRegistration {
                origin: aiperf_core::registry::declaration_origin::DeclarationOrigin {
                    module: module_path!(),
                    line: line!(),
                    column: column!(),
                    implementation: stringify!($constructor),
                },
                name: $name,
                plugin_id: $plugin_id,
                aliases: &[$($alias),*],
                factory: || Rc::new($constructor),
            };
    };
}

accuracy_grader_declaration!(
    MMLU_PRO_GRADER_REGISTRATION,
    "mmlu-pro",
    "mmlu_pro",
    ["mmlu_pro"],
    MmluProGrader::default()
);
accuracy_grader_declaration!(
    EXACT_MATCH_GRADER_REGISTRATION,
    "exact-match",
    "exact_match",
    ["exact_match"],
    ExactMatchGrader
);
accuracy_grader_declaration!(
    MULTIPLE_CHOICE_GRADER_REGISTRATION,
    "multiple-choice",
    "multiple_choice",
    ["multiple_choice"],
    MultipleChoiceGrader
);
accuracy_grader_declaration!(
    MATH_GRADER_REGISTRATION,
    "math",
    "math",
    [],
    MathGrader::default()
);
accuracy_grader_declaration!(
    EXPRESSION_GRADER_REGISTRATION,
    "expression",
    "lighteval_expr",
    ["lighteval_expr"],
    ExpressionGrader::default()
);
accuracy_grader_declaration!(
    LATEX_GRADER_REGISTRATION,
    "latex",
    "lighteval_latex",
    ["lighteval_latex"],
    LatexGrader::default()
);
accuracy_grader_declaration!(
    GPQA_GRADER_REGISTRATION,
    "gpqa",
    "lighteval_gpqa",
    ["lighteval_gpqa"],
    GpqaGrader::default()
);
accuracy_grader_declaration!(
    GSM8K_GRADER_REGISTRATION,
    "gsm8k",
    "lighteval_gsm8k",
    ["lighteval_gsm8k"],
    Gsm8kGrader::default()
);
accuracy_grader_declaration!(
    CODE_EXECUTION_GRADER_REGISTRATION,
    "code-execution",
    "code_execution",
    ["code_execution"],
    CodeExecutionGrader::default()
);
