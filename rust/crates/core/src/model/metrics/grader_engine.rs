// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! The closed accuracy grading-engine selection.
//!
//! The engine is authored per run, but an omitted selection is resolved per
//! grader by [`default_engine_for`]: `native` where the Rust grader is proven
//! equivalent to the oracle's implementation or the grade/v1 pool cannot serve
//! it (`code_execution`, graders linked through the open registry), otherwise
//! the oracle-backed `python` engine. `python` runs the vendored oracle grader classes in the
//! private grade/v1 process pool and records the validated pool identity in
//! every accuracy artifact; explicit `native` selects the bounded Rust
//! graders, whose results carry the not-comparable-with-Python-AIPerf disclosure label on
//! every surface. There is no `auto` spelling and no automatic fallback
//! between engines.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// The closed grading-engine value set.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum GraderEngine {
    /// The vendored oracle grader classes in the grade/v1 process pool.
    Python,
    /// The native Rust graders, carrying the not-comparable-with-Python-AIPerf disclosure
    /// label on every surface.
    Native,
}

impl GraderEngine {
    /// The canonical wire/authoring spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Python => "python",
            Self::Native => "native",
        }
    }
}

/// The engine an omitted `graderEngine` selects for `grader_id`.
///
/// The default is per grader: native is the default only where the
/// Rust implementation is *proven* equivalent to the oracle's; every grader
/// whose equivalence is unproven keeps the oracle-backed Python engine.
///
/// `grader_id` may be the oracle plugin id (`Grader::export_name`) or any
/// in-tree grader spelling the registry accepts — a canonical name such as
/// `gsm8k` or `mmlu-pro`, or an alias — with Unicode case folding and `-`/`_`
/// equivalence. Whitespace is preserved, matching registry lookup. The id is
/// normalized to the oracle id first, so every accepted spelling of one grader
/// resolves to the same engine. This classifies in-tree graders only:
/// whether a loaded grader is in tree (and so pool served) is decided by the
/// evaluator from its registration, never from its name.
pub fn default_engine_for(grader_id: &str) -> GraderEngine {
    let normalized = crate::registry::registry_id::normalize_ident(grader_id);
    match oracle_grader_id(&normalized).unwrap_or(normalized.as_str()) {
        // Proven equivalent. `ExactMatchGrader` reproduces the oracle's
        // `ExactMatchGrader` field-for-field: the same `str.strip()` on both
        // sides (native `pystr::strip` adds CPython's four information
        // separators, `\x1c`-`\x1f`, to Unicode White_Space), the same empty
        // and missing-answer rules, and the same confidence and reasoning
        // text. The oracle-captured adversarial corpus pins the whitespace,
        // separator, NBSP, ideographic-space, ZWSP, combining-mark, empty and
        // missing-answer edges.
        "exact_match" => GraderEngine::Native,
        // LiveCodeBench keeps the native isolated code executor under either
        // engine; the Python engine has no pool route for it, so
        // native is the only honest label.
        "code_execution" => GraderEngine::Native,
        // Not proven equivalent, so the oracle-backed engine stays the
        // default: `math` withholds four symbolic classes the oracle credits;
        // `multiple_choice`/`mmlu_pro` add word-end validation the oracle
        // extraction lacks; the Lighteval extractive graders have pinned
        // abstentions and overclaims; `lighteval_gsm8k` diverges on distinct
        // overflowed answers; `lighteval_gpqa` has no exhaustive
        // differential proof.
        "math" | "multiple_choice" | "mmlu_pro" | "lighteval_expr" | "lighteval_latex"
        | "lighteval_gpqa" | "lighteval_gsm8k" => GraderEngine::Python,
        // Any other id is a grader linked through the open grader registry
        // (a third-party extension). The grade/v1 pool serves only the closed
        // oracle set above, so an extension grader has no Python route: native
        // is the only engine that can grade it, and labelling it `python`
        // would both mis-disclose the engine and demand a Python environment
        // the grader never uses. An id the registry refuses never loads.
        _ => GraderEngine::Native,
    }
}

/// The oracle plugin id for a normalized in-tree grader name that differs from it.
///
/// `spelling` must already be Unicode-lowercased with `-` folded to `_` and no
/// trimming. Returns `None` for a spelling that is already an oracle id or names
/// no in-tree grader. The table mirrors the in-tree grader declarations'
/// canonical names; a test in the evaluator crate, which sees both, keeps them
/// in step.
fn oracle_grader_id(spelling: &str) -> Option<&'static str> {
    Some(match spelling {
        "expression" => "lighteval_expr",
        "latex" => "lighteval_latex",
        "gpqa" => "lighteval_gpqa",
        "gsm8k" => "lighteval_gsm8k",
        _ => return None,
    })
}

impl fmt::Display for GraderEngine {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Error rejecting anything outside the closed engine set.
#[derive(Debug, thiserror::Error)]
#[error(
    "unknown accuracy grader engine {0:?}; expected \"python\" or \"native\" \
     (there is no \"auto\" spelling: the omitted default is per grader — native \
     where the Rust grader is proven equivalent to Python AIPerf's or the python \
     engine cannot serve it, otherwise python)"
)]
pub struct UnknownGraderEngine(pub String);

impl FromStr for GraderEngine {
    type Err = UnknownGraderEngine;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "python" => Ok(Self::Python),
            "native" => Ok(Self::Native),
            other => Err(UnknownGraderEngine(other.to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The omitted-selection default is per grader, not one global engine:
    /// native where the Rust grader is proven equivalent to the oracle or the
    /// python engine cannot serve it.
    #[test]
    fn omitted_default_is_per_grader() {
        // Proven equivalent (or native-only, like the isolated code executor).
        for grader in ["exact_match", "code_execution"] {
            assert_eq!(default_engine_for(grader), GraderEngine::Native, "{grader}");
        }
        // Every other pool-served grader keeps the oracle-backed engine.
        for grader in [
            "math",
            "multiple_choice",
            "mmlu_pro",
            "lighteval_expr",
            "lighteval_latex",
            "lighteval_gpqa",
            "lighteval_gsm8k",
        ] {
            assert_eq!(default_engine_for(grader), GraderEngine::Python, "{grader}");
        }
        // Every in-tree spelling resolves like its oracle id under Unicode
        // case folding and dash/underscore equivalence, without trimming.
        for (spelling, oracle_id) in [
            ("exact-match", "exact_match"),
            ("code-execution", "code_execution"),
            ("multiple-choice", "multiple_choice"),
            ("mmlu-pro", "mmlu_pro"),
            ("expression", "lighteval_expr"),
            ("latex", "lighteval_latex"),
            ("gpqa", "lighteval_gpqa"),
            ("gsm8k", "lighteval_gsm8k"),
            ("lighteval-expr", "lighteval_expr"),
            ("lighteval-latex", "lighteval_latex"),
            ("lighteval-gpqa", "lighteval_gpqa"),
            ("lighteval-gsm8k", "lighteval_gsm8k"),
            ("MMLU-Pro", "mmlu_pro"),
            ("Math", "math"),
            ("EXACT_MATCH", "exact_match"),
        ] {
            assert_eq!(
                default_engine_for(spelling),
                default_engine_for(oracle_id),
                "{spelling:?} must resolve like {oracle_id}"
            );
        }
        assert_eq!(default_engine_for("gsm8k"), GraderEngine::Python);
        assert_eq!(default_engine_for("mmlu-pro"), GraderEngine::Python);
        // A grader outside the oracle pool's closed set (a linked extension
        // grader) has no Python route, so it resolves native.
        assert_eq!(
            default_engine_for("third_party_grader"),
            GraderEngine::Native
        );
    }

    #[test]
    fn wire_spellings_are_lowercase() {
        assert_eq!(
            serde_json::to_string(&GraderEngine::Python).expect("encode"),
            "\"python\""
        );
        assert_eq!(
            serde_json::to_string(&GraderEngine::Native).expect("encode"),
            "\"native\""
        );
        assert_eq!(
            serde_json::from_str::<GraderEngine>("\"native\"").expect("decode"),
            GraderEngine::Native
        );
    }

    #[test]
    fn auto_and_unknown_spellings_are_rejected() {
        for spelling in ["auto", "not_an_engine", "", "python3"] {
            assert!(spelling.parse::<GraderEngine>().is_err(), "{spelling}");
            assert!(serde_json::from_str::<GraderEngine>(&format!("\"{spelling}\"")).is_err());
        }
        let error = "auto".parse::<GraderEngine>().expect_err("auto rejected");
        assert!(error.to_string().contains("no \"auto\" spelling"));
    }
}
