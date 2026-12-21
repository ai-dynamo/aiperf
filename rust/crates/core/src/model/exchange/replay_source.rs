// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original recorded-request identity, independent of runtime replay cursors.

use serde::{Deserialize, Serialize};

/// Provenance of one reconstructed request in its original source trace.
///
/// Source positions are not session turn indices: filtering, snapshots, nested
/// requests, and replay recycling must not renumber them.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplaySource {
    /// Original trace identifier, not the sampled runtime conversation id.
    pub trace_id: String,
    /// Original position in the trace's outer request list.
    pub outer_index: i64,
    /// Original nested request position; absent for main and flat-chain turns.
    pub inner_index: Option<i64>,
    /// Loader reconstruction kind, such as `weka_main` or `weka_subagent`.
    pub kind: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retains_original_positions_and_rejects_unknown_fields() {
        let source = ReplaySource {
            trace_id: "original-trace".into(),
            outer_index: 17,
            inner_index: Some(9),
            kind: "weka_subagent".into(),
        };
        let mut wire = serde_json::to_value(&source).unwrap();
        assert_eq!(
            serde_json::from_value::<ReplaySource>(wire.clone()).unwrap(),
            source
        );
        wire["turn_index"] = serde_json::json!(0);
        assert!(serde_json::from_value::<ReplaySource>(wire).is_err());
    }
}
