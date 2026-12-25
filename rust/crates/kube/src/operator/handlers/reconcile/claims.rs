// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! RFC 6902 JSON-patch op builders and live-state predicates for the two
//! durable AIPerfJob claim annotations.
//!
//! Ports `client_cache._build_claim_patch_ops` and
//! `monitor._startup_failure_claim_ops` plus the pure half of the claim
//! predicates (`client_cache.is_completion_claimed`,
//! `monitor._completion_claim_is_live`). The op lists are byte-exact: two
//! operator replicas (or a kopf operator and this one during a mixed
//! rollout) serialize completion and stable-startup-failure cleanup through
//! the same `test`-op fences, and a divergence either double-claims or
//! permanently blocks a claim.
//!
//! The `test`-op preconditions deliberately avoid user-derived documents:
//! the apiserver compares scalar `test` values by raw JSON bytes and Go
//! escapes `>` as `>`, so a whole-map `test` over the annotations map
//! (which carries kopf's serialized spec copy) is rejected with 422 on
//! every attempt. `metadata.resourceVersion` pins the same state without
//! that hazard; snapshots without a resource version retain the metadata or
//! annotations-map fallback.

use aiperf_core::cpython_compat::repr::{value_is_truthy, value_str};
use aiperf_core::kubernetes_contracts::vocabulary::annotations;
#[cfg(any(test, feature = "test-util"))]
use chrono::{DateTime, Utc};
use serde_json::{Map, Value, json};

#[cfg(any(test, feature = "test-util"))]
use crate::operator::handlers::reconcile::timestamp;

/// Maximum future clock lead tolerated for a completion claim, in seconds.
///
/// Claims are stamped and evaluated by the operator's injected UTC-monotonic
/// clock, but a peer operator can have a slightly different wall-clock anchor.
/// This fixed bound preserves that tolerance without letting a user-writable
/// annotation suppress terminal enforcement until an arbitrary future date.
pub(crate) const MAX_FUTURE_SKEW_SECONDS: f64 = 60.0;

/// Whether a claim age is inside the future-skew allowance and trust window.
#[must_use]
pub(crate) fn claim_age_is_live(age: f64, trust_window_seconds: f64) -> bool {
    (-MAX_FUTURE_SKEW_SECONDS..trust_window_seconds).contains(&age)
}

/// Escape one JSON Pointer reference token per RFC 6901.
///
/// `~` becomes `~0` first, then `/` becomes `~1`; the order is
/// load-bearing. Mirrors `monitor._json_pointer_token`.
#[must_use]
pub fn json_pointer_token(value: &str) -> String {
    value.replace('~', "~0").replace('/', "~1")
}

/// The metadata member of `body` as an object, treating a missing member as
/// empty. A present-but-null `metadata` crashes the Python original; here it
/// reads as empty, which can only produce a patch the apiserver rejects.
fn body_metadata(body: &Value) -> Option<&Map<String, Value>> {
    body.get("metadata").and_then(Value::as_object)
}

/// Build the JSON-patch ops that atomically claim the completion annotation.
///
/// Mirrors `client_cache._build_claim_patch_ops`:
///
/// 1. `test /metadata/uid` when the snapshot carries a uid, so the claim
///    cannot land on a same-name CR that replaced the observed one.
/// 2. One precondition: `test /metadata/resourceVersion` whenever the
///    snapshot has one (every apiserver-sourced body does); otherwise the
///    whole `/metadata` map when it has no annotations object, else the
///    `/metadata/annotations` map.
/// 3. `add /metadata/annotations {}` when the annotations object is absent.
/// 4. `add` of the completion-claimed annotation set to `timestamp`.
///
/// `timestamp` is supplied by the caller (Python defaults it to
/// `format_timestamp()` at call time) so the winner can latch the exact
/// value it patched for same-tick claim-age reads.
#[must_use]
pub fn build_completion_claim_ops(body: &Value, timestamp: &str) -> Vec<Value> {
    let metadata = body_metadata(body);
    let mut patch_ops = Vec::new();
    if let Some(uid) = metadata.and_then(|m| m.get("uid")).filter(|v| !v.is_null()) {
        patch_ops.push(json!({
            "op": "test",
            "path": "/metadata/uid",
            "value": value_str(uid),
        }));
    }
    let existing_annotations = metadata
        .and_then(|m| m.get("annotations"))
        .filter(|v| !v.is_null());
    let resource_version = metadata
        .and_then(|m| m.get("resourceVersion"))
        .filter(|v| !v.is_null());
    if let Some(resource_version) = resource_version {
        patch_ops.push(json!({
            "op": "test",
            "path": "/metadata/resourceVersion",
            "value": resource_version.clone(),
        }));
    } else if existing_annotations.is_none() {
        // Snapshot the metadata map so a later caller-side mutation (latching
        // the claim into a mutable body) cannot retroactively alter this
        // test-op precondition.
        let snapshot = metadata.cloned().unwrap_or_default();
        patch_ops.push(json!({
            "op": "test",
            "path": "/metadata",
            "value": Value::Object(snapshot),
        }));
    } else if let Some(existing) = existing_annotations {
        patch_ops.push(json!({
            "op": "test",
            "path": "/metadata/annotations",
            "value": existing.clone(),
        }));
    }
    if existing_annotations.is_none() {
        patch_ops.push(json!({"op": "add", "path": "/metadata/annotations", "value": {}}));
    }
    patch_ops.push(json!({
        "op": "add",
        "path": format!(
            "/metadata/annotations/{}",
            json_pointer_token(annotations::COMPLETION_CLAIMED)
        ),
        "value": timestamp,
    }));
    patch_ops
}

/// Build the atomic parent preconditions for stable-blocker cleanup.
///
/// Mirrors `monitor._startup_failure_claim_ops`: `test` ops on
/// `/metadata/uid`, `/metadata/resourceVersion`, and `/status/phase` (values
/// exactly as observed, `null` when absent), then `add
/// /metadata/annotations {}` when the object is absent, then the claim `add`
/// whose value is the `status.startupIssue` fingerprint being claimed.
#[must_use]
pub fn build_startup_failure_claim_ops(body: &Value, fingerprint: &str) -> Vec<Value> {
    let metadata = body_metadata(body);
    let status = body.get("status").and_then(Value::as_object);
    let mut operations = vec![
        json!({
            "op": "test",
            "path": "/metadata/uid",
            "value": metadata
                .and_then(|m| m.get("uid"))
                .cloned()
                .unwrap_or(Value::Null),
        }),
        json!({
            "op": "test",
            "path": "/metadata/resourceVersion",
            "value": metadata
                .and_then(|m| m.get("resourceVersion"))
                .cloned()
                .unwrap_or(Value::Null),
        }),
        json!({
            "op": "test",
            "path": "/status/phase",
            "value": status
                .and_then(|s| s.get("phase"))
                .cloned()
                .unwrap_or(Value::Null),
        }),
    ];
    if metadata
        .and_then(|m| m.get("annotations"))
        .filter(|v| !v.is_null())
        .is_none()
    {
        operations.push(json!({"op": "add", "path": "/metadata/annotations", "value": {}}));
    }
    operations.push(json!({
        "op": "add",
        "path": format!(
            "/metadata/annotations/{}",
            json_pointer_token(annotations::STARTUP_FAILURE_CLAIMED)
        ),
        "value": fingerprint,
    }));
    operations
}

/// The annotations map of `body`, with a missing or explicit-null
/// `annotations` member reading as absent (matching Python's `or {}`).
fn body_annotations(body: &Value) -> Option<&Map<String, Value>> {
    body_metadata(body)
        .and_then(|m| m.get("annotations"))
        .and_then(Value::as_object)
}

/// Return whether the CR body already carries the completion-claimed
/// annotation. Mirrors `client_cache.is_completion_claimed`.
#[must_use]
pub fn is_completion_claimed(body: &Value) -> bool {
    body_annotations(body)
        .and_then(|a| a.get(annotations::COMPLETION_CLAIMED))
        .is_some_and(value_is_truthy)
}

/// Return whether `body` carries a completion claim young enough to trust.
///
/// Mirrors `monitor._completion_claim_is_live`: a claim with no parsable
/// timestamp carries no verifiable evidence and is not honoured, and neither
/// is one whose age has reached `trust_window_seconds`
/// (`AIPERF_COMPLETION_CLAIM_TRUST_WINDOW_SECONDS`, default 900) or whose
/// timestamp is more than `MAX_FUTURE_SKEW_SECONDS` in the future. The
/// annotation is user-writable metadata, so an unbounded freshness interval
/// would let a forged value permanently disable `spec.timeoutSeconds`
/// enforcement.
///
/// The process-local latched-timestamp fallback
/// for same-tick claims is in-process state owned by the engine; this
/// predicate consults only the body. Callers holding a latched timestamp can
/// evaluate [`super::completion_retry::claim_age_seconds`] directly.
#[must_use]
#[cfg(any(test, feature = "test-util"))]
pub fn completion_claim_is_live(
    body: &Value,
    now: DateTime<Utc>,
    trust_window_seconds: f64,
) -> bool {
    if !is_completion_claimed(body) {
        return false;
    }
    let claim = body_annotations(body)
        .and_then(|a| a.get(annotations::COMPLETION_CLAIMED))
        .and_then(Value::as_str);
    let Some(age) = claim
        .and_then(timestamp::parse_timestamp)
        .map(|claimed_at| timestamp::elapsed_seconds(now, claimed_at))
    else {
        return false;
    };
    claim_age_is_live(age, trust_window_seconds)
}

/// The outcome of the pre-flight check before submitting a startup-failure
/// claim patch. Mirrors the annotation pre-checks in
/// `monitor._claim_startup_failure`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StartupFailureClaimVerdict {
    /// The live CR already carries this exact fingerprint claim; the caller
    /// owns the cleanup without submitting another patch.
    AlreadyClaimed,
    /// A different startup-failure claim or any completion claim is present;
    /// the caller must abandon the cleanup.
    Blocked,
    /// No competing claim; the caller may submit the claim patch.
    Available,
}

/// Decide whether a startup-failure claim for `fingerprint` may proceed
/// against the observed `body`. Mirrors the pre-patch checks in
/// `monitor._claim_startup_failure`: the two claim annotations are mutually
/// exclusive so cleanup cannot race a successful completion path.
#[must_use]
pub fn startup_failure_claim_verdict(
    body: &Value,
    fingerprint: &str,
) -> StartupFailureClaimVerdict {
    let annotations = body_annotations(body);
    let existing = annotations
        .and_then(|a| a.get(annotations::STARTUP_FAILURE_CLAIMED))
        .filter(|v| !v.is_null());
    if let Some(existing) = existing {
        if existing.as_str() == Some(fingerprint) {
            return StartupFailureClaimVerdict::AlreadyClaimed;
        }
        return StartupFailureClaimVerdict::Blocked;
    }
    if annotations
        .and_then(|a| a.get(annotations::COMPLETION_CLAIMED))
        .is_some_and(value_is_truthy)
    {
        return StartupFailureClaimVerdict::Blocked;
    }
    StartupFailureClaimVerdict::Available
}

#[cfg(test)]
mod tests {
    use super::*;

    const TS: &str = "2026-01-01T00:00:01Z";

    #[test]
    fn json_pointer_token_escapes_in_rfc6901_order() {
        assert_eq!(json_pointer_token("a/b~c"), "a~1b~0c");
        assert_eq!(
            json_pointer_token(annotations::COMPLETION_CLAIMED),
            "aiperf.nvidia.com~1completion-claimed"
        );
        assert_eq!(
            json_pointer_token(annotations::STARTUP_FAILURE_CLAIMED),
            "aiperf.nvidia.com~1startup-failure-claimed"
        );
    }

    #[test]
    fn completion_claim_ops_with_uid_and_resource_version_never_test_annotations() {
        let body = json!({
            "metadata": {
                "uid": "job-uid",
                "resourceVersion": "42",
                "annotations": {
                    "kopf.zalando.org/last-handled-configuration":
                        "{\"spec\":{\"command\":\"echo hi > /tmp/x && cat < /tmp/x\"}}",
                },
            }
        });
        let ops = build_completion_claim_ops(&body, TS);
        assert_eq!(
            Value::Array(ops),
            json!([
                {"op": "test", "path": "/metadata/uid", "value": "job-uid"},
                {"op": "test", "path": "/metadata/resourceVersion", "value": "42"},
                {
                    "op": "add",
                    "path": "/metadata/annotations/aiperf.nvidia.com~1completion-claimed",
                    "value": TS,
                },
            ])
        );
    }

    #[test]
    fn completion_claim_ops_with_annotations_and_no_resource_version_test_the_map() {
        let body = json!({
            "metadata": {
                "annotations": {"aiperf.nvidia.com/other": "value"},
            }
        });
        let ops = build_completion_claim_ops(&body, TS);
        assert_eq!(
            Value::Array(ops),
            json!([
                {
                    "op": "test",
                    "path": "/metadata/annotations",
                    "value": {"aiperf.nvidia.com/other": "value"},
                },
                {
                    "op": "add",
                    "path": "/metadata/annotations/aiperf.nvidia.com~1completion-claimed",
                    "value": TS,
                },
            ])
        );
    }

    #[test]
    fn completion_claim_ops_with_resource_version_and_no_annotations_create_parent() {
        let body = json!({"metadata": {"resourceVersion": "42"}});
        let ops = build_completion_claim_ops(&body, TS);
        assert_eq!(
            Value::Array(ops),
            json!([
                {"op": "test", "path": "/metadata/resourceVersion", "value": "42"},
                {"op": "add", "path": "/metadata/annotations", "value": {}},
                {
                    "op": "add",
                    "path": "/metadata/annotations/aiperf.nvidia.com~1completion-claimed",
                    "value": TS,
                },
            ])
        );
    }

    #[test]
    fn completion_claim_ops_with_uid_only_test_the_whole_metadata_map() {
        let body = json!({"metadata": {"uid": "job-uid"}});
        let ops = build_completion_claim_ops(&body, TS);
        assert_eq!(
            Value::Array(ops),
            json!([
                {"op": "test", "path": "/metadata/uid", "value": "job-uid"},
                {"op": "test", "path": "/metadata", "value": {"uid": "job-uid"}},
                {"op": "add", "path": "/metadata/annotations", "value": {}},
                {
                    "op": "add",
                    "path": "/metadata/annotations/aiperf.nvidia.com~1completion-claimed",
                    "value": TS,
                },
            ])
        );
    }

    #[test]
    fn completion_claim_ops_with_empty_metadata_test_an_empty_metadata_map() {
        let ops = build_completion_claim_ops(&json!({"metadata": {}}), TS);
        assert_eq!(
            Value::Array(ops),
            json!([
                {"op": "test", "path": "/metadata", "value": {}},
                {"op": "add", "path": "/metadata/annotations", "value": {}},
                {
                    "op": "add",
                    "path": "/metadata/annotations/aiperf.nvidia.com~1completion-claimed",
                    "value": TS,
                },
            ])
        );
    }

    #[test]
    fn startup_failure_claim_ops_test_only_identity_and_phase() {
        let body = json!({
            "metadata": {
                "uid": "job-uid",
                "resourceVersion": "42",
                "annotations": {
                    "kopf.zalando.org/last-handled-configuration":
                        "{\"spec\":{\"command\":\"echo hi > /tmp/x\"}}",
                },
            },
            "spec": {"podTemplate": {"command": ["sh", "-c", "echo hi > /tmp/x"]}},
            "status": {
                "phase": "Pending",
                "startupIssue": {
                    "reason": "ErrImagePull",
                    "message": "rpc error: code = Unknown desc = <nil> & more",
                },
            },
        });
        let ops = build_startup_failure_claim_ops(&body, "fingerprint");
        assert_eq!(
            Value::Array(ops),
            json!([
                {"op": "test", "path": "/metadata/uid", "value": "job-uid"},
                {"op": "test", "path": "/metadata/resourceVersion", "value": "42"},
                {"op": "test", "path": "/status/phase", "value": "Pending"},
                {
                    "op": "add",
                    "path": "/metadata/annotations/aiperf.nvidia.com~1startup-failure-claimed",
                    "value": "fingerprint",
                },
            ])
        );
    }

    #[test]
    fn startup_failure_claim_ops_create_a_missing_annotations_parent() {
        let body = json!({
            "metadata": {"uid": "job-uid", "resourceVersion": "42"},
            "status": {"phase": "Pending"},
        });
        let ops = build_startup_failure_claim_ops(&body, "fingerprint");
        assert_eq!(
            Value::Array(ops),
            json!([
                {"op": "test", "path": "/metadata/uid", "value": "job-uid"},
                {"op": "test", "path": "/metadata/resourceVersion", "value": "42"},
                {"op": "test", "path": "/status/phase", "value": "Pending"},
                {"op": "add", "path": "/metadata/annotations", "value": {}},
                {
                    "op": "add",
                    "path": "/metadata/annotations/aiperf.nvidia.com~1startup-failure-claimed",
                    "value": "fingerprint",
                },
            ])
        );
    }

    #[test]
    fn startup_failure_claim_ops_test_null_for_absent_identity_fields() {
        let ops = build_startup_failure_claim_ops(&json!({}), "fingerprint");
        assert_eq!(
            Value::Array(ops),
            json!([
                {"op": "test", "path": "/metadata/uid", "value": null},
                {"op": "test", "path": "/metadata/resourceVersion", "value": null},
                {"op": "test", "path": "/status/phase", "value": null},
                {"op": "add", "path": "/metadata/annotations", "value": {}},
                {
                    "op": "add",
                    "path": "/metadata/annotations/aiperf.nvidia.com~1startup-failure-claimed",
                    "value": "fingerprint",
                },
            ])
        );
    }

    #[test]
    fn is_completion_claimed_requires_a_truthy_annotation() {
        assert!(is_completion_claimed(&json!({
            "metadata": {"annotations": {annotations::COMPLETION_CLAIMED: TS}}
        })));
        assert!(!is_completion_claimed(&json!({"metadata": {}})));
        assert!(!is_completion_claimed(
            &json!({"metadata": {"annotations": null}})
        ));
        assert!(!is_completion_claimed(&json!({
            "metadata": {"annotations": {annotations::COMPLETION_CLAIMED: ""}}
        })));
    }

    #[test]
    fn completion_claim_is_live_only_within_the_trust_window() {
        let now = DateTime::from_timestamp(1_767_225_600, 0).expect("in range");
        let body = |ts: &Value| json!({"metadata": {"annotations": {annotations::COMPLETION_CLAIMED: ts}}});
        let claimed = timestamp::format_timestamp(now);
        assert!(completion_claim_is_live(&body(&json!(claimed)), now, 900.0));
        // Exactly at the window boundary the claim is stale.
        let boundary = timestamp::format_timestamp(now - chrono::TimeDelta::seconds(900));
        assert!(!completion_claim_is_live(
            &body(&json!(boundary)),
            now,
            900.0
        ));
        // Unparsable and empty timestamps carry no verifiable evidence.
        assert!(!completion_claim_is_live(
            &body(&json!("garbage")),
            now,
            900.0
        ));
        assert!(!completion_claim_is_live(&body(&json!("")), now, 900.0));
        assert!(!completion_claim_is_live(
            &json!({"metadata": {}}),
            now,
            900.0
        ));
    }

    #[test]
    fn completion_claim_is_live_bounds_future_clock_skew() {
        let now = DateTime::from_timestamp(1_767_225_600, 0).expect("in range");
        let body =
            |ts: &str| json!({"metadata": {"annotations": {annotations::COMPLETION_CLAIMED: ts}}});
        let skew_boundary = timestamp::format_timestamp(
            now + chrono::TimeDelta::seconds(MAX_FUTURE_SKEW_SECONDS as i64),
        );
        assert!(completion_claim_is_live(&body(&skew_boundary), now, 900.0));
        let excessive_skew = timestamp::format_timestamp(
            now + chrono::TimeDelta::seconds(MAX_FUTURE_SKEW_SECONDS as i64 + 1),
        );
        assert!(!completion_claim_is_live(
            &body(&excessive_skew),
            now,
            900.0
        ));
        assert!(!completion_claim_is_live(
            &body("2999-01-01T00:00:00Z"),
            now,
            f64::INFINITY
        ));
    }

    #[test]
    fn startup_failure_claim_verdict_mirrors_the_mutual_exclusion() {
        let body = |annotations: Value| json!({"metadata": {"annotations": annotations}});
        assert_eq!(
            startup_failure_claim_verdict(
                &body(json!({annotations::STARTUP_FAILURE_CLAIMED: "fp"})),
                "fp"
            ),
            StartupFailureClaimVerdict::AlreadyClaimed
        );
        assert_eq!(
            startup_failure_claim_verdict(
                &body(json!({annotations::STARTUP_FAILURE_CLAIMED: "other"})),
                "fp"
            ),
            StartupFailureClaimVerdict::Blocked
        );
        assert_eq!(
            startup_failure_claim_verdict(
                &body(json!({annotations::COMPLETION_CLAIMED: TS})),
                "fp"
            ),
            StartupFailureClaimVerdict::Blocked
        );
        assert_eq!(
            startup_failure_claim_verdict(&body(json!({})), "fp"),
            StartupFailureClaimVerdict::Available
        );
        assert_eq!(
            startup_failure_claim_verdict(&json!({"metadata": {}}), "fp"),
            StartupFailureClaimVerdict::Available
        );
    }
}
