// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The closed Kubernetes inline-records carrier at the transport boundary:
//! decoding it from a `spec` object, and tombstoning it in every
//! diagnostic/display copy this client produces.
//!
//! The authoring bridge — detaching, restoring and materializing a carried
//! source through the Config-v2 pipeline — stays in the command host, which
//! is the only layer that may run that pipeline.

use aiperf_core::kubernetes_contracts::inline_records::{InlineRecords, InlineRecordsError};

/// Decode only the closed sidecar from a `spec` object.
///
/// Returns `None` when the spec carries no `inlineRecords` member. A present
/// member that does not decode is a closed [`InlineRecordsError`], never
/// serde's input-bearing message.
pub fn carrier(spec: &serde_json::Value) -> Result<Option<InlineRecords>, InlineRecordsError> {
    spec.get("inlineRecords")
        .map(|value| {
            serde_json::from_value(value.clone()).map_err(|_| InlineRecordsError::Malformed)
        })
        .transpose()
}

/// Marker replacing the carrier in a diagnostic/display copy: the exact
/// records text and its binding digest are not display data, and the copy is
/// explicitly non-replayable (no digest is ever recomputed over redacted
/// text as if it were executable input). Mirrors the Python persistence
/// tombstone (`aiperf.common.redact.INLINE_RECORDS_OMITTED`).
pub const INLINE_RECORDS_OMITTED: &str = "omitted-non-replayable";

/// Tombstone any `spec.inlineRecords` carrier and the known serialized
/// last-applied manifest annotation in a diagnostic or display copy
/// (list/get/watch/status output), never decoding their text. The
/// publication path — the operational manifest preview of a
/// publication-validated document — must not pass through here: it keeps the
/// real carrier bytes so the preview stays the exact submittable object.
pub fn tombstone_inline_records_in_display_copy(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(fields) => {
            tombstone_inline_records_at(fields);
            for child in fields.values_mut() {
                tombstone_inline_records_in_display_copy(child);
            }
        }
        serde_json::Value::Array(values) => {
            values
                .iter_mut()
                .for_each(tombstone_inline_records_in_display_copy);
        }
        _ => {}
    }
}

/// Tombstone the two carrier fields of one object node, in place.
///
/// Split out so a redaction walk that already visits every object node can
/// apply the tombstone in the same traversal instead of paying a second full
/// pass over the tree.
pub fn tombstone_inline_records_at(fields: &mut serde_json::Map<String, serde_json::Value>) {
    // This exact annotation is a serialized resource copy, not ordinary
    // workload text. Omit it wholesale even when malformed or when the
    // live carrier is absent; parsing it would create another unsafe
    // display decode and could leave stale carrier text behind.
    if let Some(annotation) = fields
        .get_mut("metadata")
        .and_then(serde_json::Value::as_object_mut)
        .and_then(|metadata| metadata.get_mut("annotations"))
        .and_then(serde_json::Value::as_object_mut)
        .and_then(|annotations| {
            annotations.get_mut("kubectl.kubernetes.io/last-applied-configuration")
        })
    {
        *annotation = serde_json::Value::String(INLINE_RECORDS_OMITTED.to_owned());
    }
    if let Some(serde_json::Value::Object(spec)) = fields.get_mut("spec")
        && spec.contains_key("inlineRecords")
    {
        spec.insert(
            "inlineRecords".to_owned(),
            serde_json::Value::String(INLINE_RECORDS_OMITTED.to_owned()),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Known serialized resource copies are private even when malformed or
    /// stale; unrelated annotation values and workload strings stay untouched.
    #[test]
    fn display_copies_tombstone_serialized_last_applied_without_decoding_it() {
        let mut document = serde_json::json!({
            "items": [{
                "metadata": {"annotations": {
                    "kubectl.kubernetes.io/last-applied-configuration": "malformed-copy-records-canary sha256:copy-digest-canary {",
                    "ordinary": "ordinary-user-text",
                }},
                "spec": {"inlineRecords": {
                    "json": "live-records-canary", "digest": "sha256:live-digest-canary",
                }},
            }],
            "benchmark": {"text": "ordinary-user-text"},
        });
        tombstone_inline_records_in_display_copy(&mut document);
        assert_eq!(
            document["items"][0]["metadata"]["annotations"]["kubectl.kubernetes.io/last-applied-configuration"],
            INLINE_RECORDS_OMITTED
        );
        assert_eq!(
            document["items"][0]["spec"]["inlineRecords"],
            INLINE_RECORDS_OMITTED
        );
        assert_eq!(
            document["items"][0]["metadata"]["annotations"]["ordinary"],
            "ordinary-user-text"
        );
        assert_eq!(document["benchmark"]["text"], "ordinary-user-text");
        let text = serde_json::to_string(&document).unwrap();
        for canary in [
            "live-records-canary",
            "sha256:live-digest-canary",
            "malformed-copy-records-canary",
            "sha256:copy-digest-canary",
        ] {
            assert!(!text.contains(canary), "diagnostic leaked {canary}");
        }
        // A stale last-applied copy stays private without any live carrier.
        let mut annotation_only = serde_json::json!({"metadata": {"annotations": {
            "kubectl.kubernetes.io/last-applied-configuration": "copy-only-canary",
        }}});
        tombstone_inline_records_in_display_copy(&mut annotation_only);
        assert!(
            !serde_json::to_string(&annotation_only)
                .unwrap()
                .contains("copy-only-canary")
        );
    }

    #[test]
    fn display_copies_tombstone_the_carrier_without_decoding_it() {
        let carrier = || {
            serde_json::json!({
                "version": 1,
                "entries": [{
                    "owner": "/dataset/records",
                    "phase": "authored",
                    "json": "[{\"hash_ids\":[18446744073709551616]}]",
                    "digest": "sha256:0123456789abcdef",
                }],
            })
        };
        let mut document = serde_json::json!({
            "spec": {"benchmark": {"dataset": {"type": "file"}}, "inlineRecords": carrier()},
        });
        tombstone_inline_records_in_display_copy(&mut document);
        assert_eq!(
            document["spec"]["inlineRecords"],
            serde_json::Value::String(INLINE_RECORDS_OMITTED.to_owned())
        );
        let text = serde_json::to_string(&document).unwrap();
        assert!(!text.contains("18446744073709551616"));
        assert!(!text.contains("sha256:0123456789abcdef"));
        // Watch envelopes and list items tombstone at any depth.
        let mut envelope = serde_json::json!({
            "type": "ADDED",
            "object": {"spec": {"benchmark": {}, "inlineRecords": carrier()}},
            "items": [{"spec": {"benchmark": {}, "inlineRecords": carrier()}}],
        });
        tombstone_inline_records_in_display_copy(&mut envelope);
        let text = serde_json::to_string(&envelope).unwrap();
        assert!(!text.contains("18446744073709551616"));
        assert!(!text.contains("sha256:0123456789abcdef"));
        assert_eq!(
            envelope["object"]["spec"]["inlineRecords"],
            INLINE_RECORDS_OMITTED
        );
        assert_eq!(
            envelope["items"][0]["spec"]["inlineRecords"],
            INLINE_RECORDS_OMITTED
        );
        // A carrier-free document is untouched, and a `benchmark.inlineRecords`
        // member is user data, not the carrier (the CRD never admits one there).
        let mut plain = serde_json::json!({
            "spec": {"benchmark": {"inlineRecords": "user-data", "dataset": {}}},
        });
        tombstone_inline_records_in_display_copy(&mut plain);
        assert_eq!(
            plain["spec"]["benchmark"]["inlineRecords"],
            serde_json::Value::String("user-data".to_owned())
        );
    }
}
