// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Shared bounded Docker-info identity parsing, not live connection authority.

use crate::docker::EvalExecutionError;
use serde_json::Value;

/// Parse the daemon's opaque ID from an already bounded actual info response.
/// Connection provenance and operation admission remain with the live provider.
pub(crate) fn parse_daemon_id(bytes: &[u8]) -> Result<String, EvalExecutionError> {
    let refused =
        || EvalExecutionError::ProcessFailure("Docker daemon identity is unestablished".into());
    let info: Value = serde_json::from_slice(bytes).map_err(|_| refused())?;
    info["ID"]
        .as_str()
        .filter(|id| !id.is_empty() && id.len() <= 128)
        .map(str::to_owned)
        .ok_or_else(refused)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn actual_info_id_is_nonempty_bounded_and_requires_complete_json() {
        for id in ["opaque-daemon".to_owned(), "a".repeat(128)] {
            let bytes = serde_json::to_vec(&serde_json::json!({"ID": id})).unwrap();
            assert_eq!(parse_daemon_id(&bytes).unwrap(), id);
        }
        for value in [
            serde_json::json!({}),
            serde_json::json!({"ID": null}),
            serde_json::json!({"ID": 1}),
            serde_json::json!({"ID": ""}),
            serde_json::json!({"ID": "a".repeat(129)}),
        ] {
            assert!(parse_daemon_id(&serde_json::to_vec(&value).unwrap()).is_err());
        }
        assert!(parse_daemon_id(b"{\"ID\":\"opaque-daemon\"} trailing").is_err());
    }
}
