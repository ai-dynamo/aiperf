// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Passive original reference-work observations; decoding grants no execution authority.

use aiperf_core::model::agent::tool::ToolTermination;

/// Original reference-work observation, independent of grading or Agent output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum ReferenceSolutionRecord {
    /// The actual selected private solution lacked `solve.sh`; no fallback or command ran.
    MissingSolution {},
    /// The original program allowance expired before terminal dispatch; no command ran.
    AllowanceExpired {},
    /// The original terminal command's genuine disposition.
    Terminated {
        /// Returned by the original dispatcher, not inferred from verifier output.
        termination: ToolTermination,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_wire_is_preserved_and_predispatch_expiry_is_distinct() {
        for (record, expected) in [
            (
                ReferenceSolutionRecord::MissingSolution {},
                serde_json::json!({"status": "missing_solution"}),
            ),
            (
                ReferenceSolutionRecord::AllowanceExpired {},
                serde_json::json!({"status": "allowance_expired"}),
            ),
            (
                ReferenceSolutionRecord::Terminated {
                    termination: ToolTermination::Exited { code: 17 },
                },
                serde_json::json!({"status": "terminated", "termination": {"exited": {"code": 17}}}),
            ),
        ] {
            assert_eq!(serde_json::to_value(record).unwrap(), expected);
            assert_eq!(
                serde_json::from_value::<ReferenceSolutionRecord>(expected.clone()).unwrap(),
                record
            );
            let mut invalid = expected;
            invalid["unexpected"] = serde_json::json!(true);
            assert!(serde_json::from_value::<ReferenceSolutionRecord>(invalid).is_err());
        }
    }
}
