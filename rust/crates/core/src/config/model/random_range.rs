// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Authored random ISL/OSL range syntax.
//!
//! Only the authored surface lives here so the Config-v2 DTOs can name it. The
//! checked lowering into bounds and the reference draw streams stay in
//! `aiperf_workloads::dataset::synthesis::random_range`, which draws from the
//! reference RNG backends.

use serde::{Deserialize, Serialize};

/// Reference benchmark whose random-dataset behavior is reproduced.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RandomCorpusStyle {
    /// vLLM `RandomDataset` semantics.
    #[default]
    Vllm,
    /// SGLang `--dataset-name random-ids` semantics.
    Sglang,
}

/// Public scalar or independent input/output ratio syntax.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum RandomRangeRatioInput {
    /// One ratio applied to both windows.
    Same(f64),
    /// Independent vLLM input/output ratios.
    Split {
        /// Input window ratio.
        input: f64,
        /// Output window ratio.
        output: f64,
    },
}

impl<'de> Deserialize<'de> for RandomRangeRatioInput {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum AuthoredRatio {
            Same(f64),
            Split(SplitRatio),
        }

        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct SplitRatio {
            input: f64,
            output: f64,
        }

        Ok(match AuthoredRatio::deserialize(deserializer)? {
            AuthoredRatio::Same(value) => Self::Same(value),
            AuthoredRatio::Split(value) => Self::Split {
                input: value.input,
                output: value.output,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ratio_input_rejects_bool_and_unknown_object_fields() {
        assert!(serde_json::from_str::<RandomRangeRatioInput>("true").is_err());
        assert!(
            serde_json::from_str::<RandomRangeRatioInput>(
                r#"{"input":0.2,"output":0.4,"unexpected":1}"#,
            )
            .is_err()
        );
    }
}
