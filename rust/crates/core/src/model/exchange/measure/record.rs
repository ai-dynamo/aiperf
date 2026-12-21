// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The output of a request: responses + timing + trace + error.

use std::collections::BTreeMap;
use std::fmt;

use crate::model::exchange::measure::{ErrorDetails, Response, TraceData};

/// A completed (or failed) request with its responses and timing.
#[derive(Clone, Default)]
pub struct RequestRecord {
    /// Runtime-only secret provenance for artifact/diagnostic redaction.
    pub secret_values: crate::model::exchange::redact::SecretValues,
    /// Clock-ns when dispatch started.
    pub start_ns: i64,
    /// Actual request headers after transport defaults and endpoint overrides
    /// were composed.
    pub request_headers: BTreeMap<String, String>,
    /// Clock-ns when the request completed, if it did.
    pub end_ns: Option<i64>,
    /// Clock-ns of the first response byte (streaming start).
    pub recv_start_ns: Option<i64>,
    /// HTTP status code, if a response header was received.
    pub status: Option<u16>,
    /// Response headers, normalized to lowercase names. Control-plane clients use
    /// this for explicit redirect and cache handling.
    pub response_headers: BTreeMap<String, String>,
    /// Captured response frames or body records, including raw-only evidence.
    /// Retained failure/control/download bytes do not establish model success.
    pub responses: Vec<Response>,
    /// Response frames the transport folded into a running reduction as they
    /// arrived instead of retaining. Zero when the record retains its frames.
    /// [`Self::observed_response_count`] reports both planes together.
    pub folded_response_count: usize,
    /// Clock-ns of the last response frame a streaming fold absorbed. `None`
    /// when the record retains its frames; [`Self::responses`] then supplies
    /// the same timestamp.
    pub folded_last_response_ns: Option<i64>,
    /// Runtime-only raw-evidence suffix from an unfinished terminal wire trial.
    /// No validated response may be appended after this suffix. Producers that
    /// clear or replace responses must update this count; invalid ranges fail closed.
    pub trailing_wire_only_responses: usize,
    /// Exact request/response bytes were discarded after the optional raw tee
    /// exceeded its retention limit or could not allocate retention storage.
    /// The cause deliberately covers both: the wire tee does not distinguish them.
    /// This is not an absent transport exchange
    /// and must remain labelled when raw artifacts are published.
    pub raw_omitted_due_to_resource_limit: bool,
    /// Failure detail, if any.
    pub error: Option<ErrorDetails>,
    /// Best-effort cleanup failure retained beside, but never in place of, the
    /// primary request failure. This diagnostic does not alter terminal state.
    pub cleanup_error: Option<ErrorDetails>,
    /// Fine-grained trace timing.
    pub trace: Option<TraceData>,
    /// Clock-ns when the request was cancelled, if applicable.
    pub cancellation_ns: Option<i64>,
    /// The response body was fully drained even though dispatch returned an
    /// error (a non-2xx status), so the underlying HTTP/1 connection is clean
    /// and may be returned to the pool. Lets the transport reuse a lease on
    /// 4xx/5xx instead of forcing a fresh connect during error storms.
    pub reusable_connection: bool,
    /// This request was a non-generating prewarm that performs no inference
    /// (authored `generate: false`). Its usage is all-zero and it is excluded
    /// from every aggregate.
    pub is_prewarm: bool,
}

impl fmt::Debug for RequestRecord {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let redact_headers = |headers: &BTreeMap<String, String>| {
            headers
                .iter()
                .map(|(name, value)| {
                    let value = if name.eq_ignore_ascii_case("location") {
                        self.secret_values.redact_url(value)
                    } else if crate::model::exchange::redact::is_sensitive_header_name(name) {
                        crate::model::exchange::redact::REDACTED_VALUE.to_owned()
                    } else {
                        self.secret_values.redact_text(value)
                    };
                    (name.clone(), value)
                })
                .collect::<BTreeMap<_, _>>()
        };
        formatter
            .debug_struct("RequestRecord")
            .field("secret_values", &self.secret_values)
            .field("start_ns", &self.start_ns)
            .field("request_headers", &redact_headers(&self.request_headers))
            .field("end_ns", &self.end_ns)
            .field("recv_start_ns", &self.recv_start_ns)
            .field("status", &self.status)
            .field("response_headers", &redact_headers(&self.response_headers))
            .field("response_count", &self.responses.len())
            .field("folded_response_count", &self.folded_response_count)
            .field("folded_last_response_ns", &self.folded_last_response_ns)
            .field(
                "trailing_wire_only_responses",
                &self.trailing_wire_only_responses,
            )
            .field(
                "raw_omitted_due_to_resource_limit",
                &self.raw_omitted_due_to_resource_limit,
            )
            .field(
                "error",
                &self.error.as_ref().map(|error| {
                    error
                        .clone()
                        .redact_secrets(&self.secret_values)
                        .into_redacted()
                }),
            )
            .field(
                "cleanup_error",
                &self.cleanup_error.as_ref().map(|error| {
                    error
                        .clone()
                        .redact_secrets(&self.secret_values)
                        .into_redacted()
                }),
            )
            .field("has_trace", &self.trace.is_some())
            .field("cancellation_ns", &self.cancellation_ns)
            .field("reusable_connection", &self.reusable_connection)
            .field("is_prewarm", &self.is_prewarm)
            .finish()
    }
}

impl RequestRecord {
    /// Keep only sanitized primary/cleanup diagnostics. Drops payload-adjacent
    /// headers, response frames, and trace allocations in default-export mode.
    pub fn into_error_projection(self) -> Self {
        Self {
            error: self
                .error
                .map(|error| error.redact_secrets(&self.secret_values).into_redacted()),
            cleanup_error: self
                .cleanup_error
                .map(|error| error.redact_secrets(&self.secret_values).into_redacted()),
            ..Self::default()
        }
    }

    /// A fresh record stamped at `start_ns`.
    pub fn started(start_ns: i64) -> Self {
        Self {
            start_ns,
            ..Self::default()
        }
    }
    pub fn was_cancelled(&self) -> bool {
        self.cancellation_ns.is_some()
    }
    /// Response items the transport observed, retained plus folded.
    pub fn observed_response_count(&self) -> usize {
        self.responses
            .len()
            .saturating_add(self.folded_response_count)
    }
    pub fn has_error(&self) -> bool {
        self.error.is_some()
    }
    /// Borrow only validated inference frames, excluding the raw-only suffix.
    /// An invalid suffix count is not an empty or truncated inference response.
    pub fn inference_responses(&self) -> Option<&[Response]> {
        let end = self
            .responses
            .len()
            .checked_sub(self.trailing_wire_only_responses)?;
        self.responses.get(..end)
    }

    /// Valid when there is no error and at least one inference response exists.
    ///
    /// A folded stream keeps no frames but reports its absorbed frame count, so
    /// a folded record is valid on the same evidence a retained one is.
    pub fn is_valid(&self) -> bool {
        !self.has_error()
            && self.start_ns >= 0
            && self
                .inference_responses()
                .is_some_and(|responses| !responses.is_empty() || self.folded_response_count > 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::exchange::measure::{ErrorDetails, Response, TextResponse};

    #[test]
    fn inference_prefix_excludes_terminal_wire_only_evidence_and_checks_range() {
        let response = |text: &str, perf_ns| {
            Response::Text(TextResponse {
                perf_ns,
                text: text.into(),
                body: bytes::Bytes::copy_from_slice(text.as_bytes()),
                content_type: Some("application/json".into()),
            })
        };
        let mut record = RequestRecord {
            responses: vec![response("model", 17), response("partial-control", 31)],
            ..Default::default()
        };
        assert_eq!(record.inference_responses().unwrap().len(), 2);
        record.trailing_wire_only_responses = 1;
        let prefix = record.inference_responses().unwrap();
        assert_eq!(prefix.len(), 1);
        assert!(std::ptr::eq(prefix.as_ptr(), record.responses.as_ptr()));
        assert!(record.is_valid());
        assert_eq!(record.responses.len(), 2, "raw evidence remains present");
        let Response::Text(raw) = &record.responses[1] else {
            panic!("original body")
        };
        assert_eq!(raw.body.as_ref(), b"partial-control");
        assert_eq!(raw.perf_ns, 31);
        record.trailing_wire_only_responses = 2;
        assert!(record.inference_responses().unwrap().is_empty());
        assert!(!record.is_valid(), "raw-only bytes are not inference");
        record.trailing_wire_only_responses = 3;
        assert!(record.inference_responses().is_none());
        assert!(!record.is_valid(), "invalid suffix is never saturated away");
        record.responses.clear();
        assert!(record.inference_responses().is_none());
        record.trailing_wire_only_responses = 0;
        assert!(record.inference_responses().unwrap().is_empty());
    }

    #[test]
    fn error_projection_drops_wire_only_suffix_marker_with_its_frames() {
        let record = RequestRecord {
            trailing_wire_only_responses: 1,
            error: Some(ErrorDetails::other("original error")),
            ..Default::default()
        }
        .into_error_projection();
        assert_eq!(record.trailing_wire_only_responses, 0);
        assert!(record.inference_responses().unwrap().is_empty());
        assert_eq!(record.error.unwrap().message, "original error");
    }

    #[test]
    fn env_secret_values_are_removed_from_non_raw_error_projection() {
        let secret = "opaque-account-canary";
        let record = RequestRecord {
            secret_values: crate::model::exchange::redact::SecretValues::new([secret.into()]),
            error: Some(ErrorDetails::other(format!("provider echoed {secret}"))),
            ..RequestRecord::default()
        }
        .into_error_projection();
        assert!(!format!("{record:?}").contains(secret));
        assert_eq!(
            record.error.unwrap().message,
            "provider echoed [REDACTED:env-sourced]"
        );
    }

    #[test]
    fn debug_redacts_containing_headers_diagnostics_and_bodies() {
        let secret = "tenant/secret value";
        let record = RequestRecord {
            secret_values: crate::model::exchange::redact::SecretValues::new([secret.into()]),
            request_headers: BTreeMap::from([
                ("X-Tenant".into(), format!("prefix {secret} suffix")),
                ("Authorization".into(), "Bearer independent-secret".into()),
            ]),
            response_headers: BTreeMap::from([(
                "Location".into(),
                "https://example.test/tenant%2Fsecret%20value".into(),
            )]),
            responses: vec![Response::Text(TextResponse {
                perf_ns: 20,
                text: secret.into(),
                body: bytes::Bytes::copy_from_slice(secret.as_bytes()),
                content_type: None,
            })],
            error: Some(ErrorDetails::other(format!("provider echoed {secret}"))),
            ..RequestRecord::started(10)
        };
        let debug = format!("{record:?}");
        for forbidden in [
            "tenant/secret value",
            "tenant%2Fsecret+value",
            "independent-secret",
        ] {
            assert!(!debug.contains(forbidden), "{debug}");
        }
        assert!(debug.contains("response_count: 1"), "{debug}");
        assert!(debug.contains("prefix"), "{debug}");
        assert!(debug.contains("suffix"), "{debug}");
        assert!(debug.contains("Authorization"), "{debug}");
    }

    #[test]
    fn error_projection_retains_diagnostics_without_payload_adjacent_state() {
        let record = RequestRecord {
            request_headers: BTreeMap::from([("private-header".into(), "private-value".into())]),
            response_headers: BTreeMap::from([(
                "private-response-header".into(),
                "private-value".into(),
            )]),
            responses: vec![Response::Text(TextResponse {
                perf_ns: 20,
                text: "private-body".into(),
                body: bytes::Bytes::from_static(b"private-body"),
                content_type: None,
            })],
            trace: Some(TraceData::default()),
            error: Some(ErrorDetails::http(401, "authentication rejected")),
            cleanup_error: Some(ErrorDetails::other(
                "https://host.test/abort?opaque=private-value",
            )),
            ..RequestRecord::started(10)
        }
        .into_error_projection();
        assert_eq!(record.error.unwrap().code, Some(401));
        assert!(
            !record
                .cleanup_error
                .unwrap()
                .message
                .contains("private-value")
        );
        assert!(record.request_headers.is_empty());
        assert!(record.response_headers.is_empty());
        assert!(record.responses.is_empty());
        assert!(record.trace.is_none());
    }

    #[test]
    fn valid_when_has_response_and_no_error() {
        let r = RequestRecord {
            start_ns: 10,
            request_headers: BTreeMap::from([("Content-Type".into(), "application/json".into())]),
            responses: vec![Response::Text(TextResponse {
                perf_ns: 20,
                text: "x".into(),
                body: bytes::Bytes::from_static(b"x"),
                content_type: None,
            })],
            ..RequestRecord::started(10)
        };
        assert!(r.is_valid());
        assert!(!r.has_error());
        assert!(!r.was_cancelled());
        assert_eq!(
            r.request_headers.get("Content-Type").map(String::as_str),
            Some("application/json")
        );
    }

    #[test]
    fn invalid_when_error_present() {
        let mut r = RequestRecord::started(10);
        r.error = Some(ErrorDetails::http(500, "boom"));
        assert!(!r.is_valid());
        assert!(r.has_error());
    }

    #[test]
    fn cancellation_flag() {
        let mut r = RequestRecord::started(10);
        r.cancellation_ns = Some(99);
        assert!(r.was_cancelled());
    }
}
