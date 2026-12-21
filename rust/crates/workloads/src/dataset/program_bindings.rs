// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Recorded-message patch declarations and dataset-local scalar binding keys.

use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::segment_store::program::{ProgramId, SpliceKey};
use serde::{Deserialize, Serialize};

use crate::dataset::error::{DatasetError, Result};

pub(crate) const SOURCE_ORDINAL_LIMIT: u32 = 1 << 30;
pub(crate) const SOURCE_TAG_MASK: u32 = 0xc000_0000;
pub(crate) const RESULT_SOURCE_TAG: u32 = 0x8000_0000;
pub(crate) const SESSION_VALUE_SOURCE_TAG: u32 = 0xc000_0000;

/// Allocate a scalar key in the dataset interpreter's session-value family.
/// Sparse keys do not allocate intermediate slots.
pub fn session_value_key(index: u32) -> Result<SpliceKey> {
    if index >= SOURCE_ORDINAL_LIMIT {
        return Err(invalid("session-value index exceeds its key namespace"));
    }
    Ok(SpliceKey(SESSION_VALUE_SOURCE_TAG | index))
}

/// Logical recorded-request window, independent of shared immutable content.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MessageWindow {
    /// Complete content root of this window's first original request.
    pub root: ProgramId,
    /// Original conversation turn index at replacement or conversation start.
    /// Identical-content replacements share a root, never a reply namespace.
    pub first_turn: usize,
}

/// A JSON-string-safe, fixed-width lowercase hexadecimal session value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionTextValue {
    /// Symbolic session key; never the runtime value itself.
    pub key: SpliceKey,
    /// Number of lowercase ASCII hexadecimal bytes.
    pub width: u16,
}

impl SessionTextValue {
    pub(crate) fn validate_policy(self) -> Result<()> {
        if self.key.0 & SOURCE_TAG_MASK != SESSION_VALUE_SOURCE_TAG || self.width == 0 {
            return Err(invalid("invalid session text-value declaration"));
        }
        Ok(())
    }

    /// Validate without formatting, escaping, or exposing a value in diagnostics.
    pub fn validate(self, value: &[u8]) -> Result<()> {
        self.validate_policy()?;
        if value.len() != usize::from(self.width)
            || !value
                .iter()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
        {
            return Err(invalid(
                "session text value must match its lowercase-hex width",
            ));
        }
        Ok(())
    }
}

/// An exact message occurrence in a node's own authored fragments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MessageTextTarget {
    /// Source node containing the carrier, not a flattened message ordinal.
    pub node: ProgramId,
    /// Transcript item ordinal within that node.
    pub item: u32,
    /// Message ordinal within that item's JSON array. String content receives
    /// a string-edge insertion; array content receives a separate edge text
    /// part containing the ASCII-trimmed marker. Existing parts stay unchanged.
    pub message: u32,
}

/// Edge of the carrier's content string or parts array receiving the insertion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextEdge {
    /// Insert at the start of the string or before every original array part.
    Prefix,
    /// Insert at the end of the string or after every original array part.
    Suffix,
}

/// Which prepared request roots include a recorded-message insertion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MessagePatchScope {
    /// Use the insertion during both warmup and profiling.
    All,
    /// Keep profiling and authored exports unpatched.
    WarmupOnly,
}

/// Immutable layout for a recorded window's string or text-part insertion.
/// Source fragments remain unchanged. Large static literals are segment handles;
/// only the separately bound session value varies between realized sessions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MessageTextPatch {
    /// Exact source carrier occurrence.
    pub target: MessageTextTarget,
    /// Prefix or suffix placement on the selected message's content.
    pub edge: TextEdge,
    /// Optional JSON-string segment preceding the value.
    pub before: Option<Handle>,
    /// Optional JSON-string segment following the value.
    pub after: Option<Handle>,
    /// A dynamic scalar, or `None` for an entirely static insertion.
    pub value: Option<SessionTextValue>,
    /// Execution-phase applicability; authored exports are always unpatched.
    pub scope: MessagePatchScope,
}

fn invalid(message: &str) -> DatasetError {
    DatasetError::Validation(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_keys_are_disjoint_and_bounded() {
        assert_eq!(session_value_key(0).unwrap(), SpliceKey(0xc000_0000));
        assert_eq!(
            session_value_key(SOURCE_ORDINAL_LIMIT - 1).unwrap(),
            SpliceKey(u32::MAX)
        );
        assert!(session_value_key(SOURCE_ORDINAL_LIMIT).is_err());
        assert_eq!(RESULT_SOURCE_TAG & SOURCE_TAG_MASK, RESULT_SOURCE_TAG);
    }

    #[test]
    fn scalar_values_require_exact_lowercase_hex() {
        let policy = SessionTextValue {
            key: session_value_key(0).unwrap(),
            width: 12,
        };
        assert!(policy.validate(b"012345abcdef").is_ok());
        for value in [
            b"012345ABCDEf".as_slice(),
            b"012345abcde",
            b"012345abcdef0",
            b"012345abcde\"",
        ] {
            assert!(policy.validate(value).is_err());
        }
        assert!(
            SessionTextValue {
                key: SpliceKey(0),
                width: 12
            }
            .validate(b"012345abcdef")
            .is_err()
        );
    }
}
