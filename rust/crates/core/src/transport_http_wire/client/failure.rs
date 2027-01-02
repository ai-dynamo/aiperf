// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Classification of HTTP exchange failures into the oracle's failure classes.
//!
//! The exported `ErrorDetails.type` names the condition the way the oracle's
//! aiohttp client does (see [`FailureClass`]). The class depends on the
//! exchange phase as well as the error: a failure while reading the response
//! body is always a payload failure, while a failure before the response head
//! arrived is classified from the underlying hyper/IO error.

use crate::cpython_compat::repr::python_repr_str;
use crate::model::exchange::measure::ErrorDetails;
use crate::model::exchange::measure::FailureClass;
use crate::model::exchange::measure::TimeoutDeadline;

/// The exchange phase a failure surfaced in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExchangePhase {
    /// Connection handshake, request send, or awaiting the response head.
    Head,
    /// Reading the response body after a head was received.
    Body,
}

/// A failure that can name its oracle failure class.
pub(crate) trait ClassifyFailure {
    /// The class this failure exports under in `phase`, or `None` when the
    /// oracle has no corresponding condition.
    fn failure_class(&self, phase: ExchangePhase) -> Option<FailureClass>;
}

impl ClassifyFailure for hyper::Error {
    fn failure_class(&self, phase: ExchangePhase) -> Option<FailureClass> {
        if phase == ExchangePhase::Body {
            return Some(FailureClass::Payload);
        }
        if self.is_parse() {
            return Some(FailureClass::MalformedResponse);
        }
        if self.is_incomplete_message() || self.is_canceled() || self.is_closed() {
            return Some(FailureClass::ServerDisconnected);
        }
        io_source(self).and_then(|error| error.failure_class(phase))
    }
}

impl ClassifyFailure for std::io::Error {
    fn failure_class(&self, phase: ExchangePhase) -> Option<FailureClass> {
        Some(match (phase, self.kind()) {
            (ExchangePhase::Body, _) => FailureClass::Payload,
            (ExchangePhase::Head, std::io::ErrorKind::UnexpectedEof) => {
                FailureClass::ServerDisconnected
            }
            (ExchangePhase::Head, _) => FailureClass::Os,
        })
    }
}

/// The innermost `std::io::Error` in `error`'s source chain, if any.
fn io_source(error: &hyper::Error) -> Option<&std::io::Error> {
    let mut source = std::error::Error::source(error);
    while let Some(current) = source {
        if let Some(io) = current.downcast_ref::<std::io::Error>() {
            return Some(io);
        }
        source = current.source();
    }
    None
}

/// The oracle's exported message for an expired total deadline. aiohttp's
/// `TimerContext.__exit__` explicitly chains a `CancelledError`, but the outer
/// exception still has no arguments, so its repr is `TimeoutError()`.
/// The already-expired timer precheck has the same text without a cause.
pub(crate) const TOTAL_TIMEOUT_MESSAGE: &str = "TimeoutError()";

/// Make the exported type head `error`'s `cause_chain`, as the oracle's
/// `from_exception` always does, even for a bare raise.
///
/// An absent or empty chain becomes the one-element head. A chain already
/// headed by the exported type is kept as is. Any other chain gains the head in
/// front, so every native inner name survives and none is invented; the native
/// already-expired precheck has no wrapped error; active deadline waits retain
/// their timeout-converted cancellation.
pub(crate) fn ensure_chain_head(mut error: ErrorDetails) -> ErrorDetails {
    let head = error.report_type().to_owned();
    match error.cause_chain.as_mut() {
        Some(chain) if chain.first() == Some(&head) => {}
        Some(chain) => chain.insert(0, head),
        None => error.cause_chain = Some(vec![head]),
    }
    error
}

/// Normalize only the expired deadline's outer text, retaining its actual
/// cause and chain. `TimeoutError()` has empty arguments, not necessarily an
/// absent cancellation cause. Kind, retry, and suite classification are unchanged.
pub(crate) fn expired_total_deadline(mut error: ErrorDetails) -> ErrorDetails {
    error.message = TOTAL_TIMEOUT_MESSAGE.to_owned();
    error.timeout_deadline = Some(TimeoutDeadline::Total);
    ensure_chain_head(error)
}

/// The diagnostic prefix of a read-idle deadline failure.
const READ_IDLE_TIMEOUT_PREFIX: &str = "response read idle timeout after ";

/// Render a nanosecond bound as the seconds a user authored.
///
/// The bound is configured in seconds, so the diagnostic must speak seconds
/// too: a user who set `0.5` must read `0.5 s`, never a rounded `0 s` or the
/// raw `500000000ns`. Whole seconds stay bare (`300 s`); a fractional part is
/// printed with its significant digits only (`0.5 s`, `0.001 s`).
fn idle_seconds(idle_ns: i64) -> String {
    const NS_PER_SEC: i64 = 1_000_000_000;
    let whole = idle_ns / NS_PER_SEC;
    let fraction = idle_ns % NS_PER_SEC;
    if fraction == 0 {
        return whole.to_string();
    }
    let digits = format!("{fraction:09}");
    format!("{whole}.{}", digits.trim_end_matches('0'))
}

/// A read-idle deadline failure: no byte moved on the connection — neither a
/// response byte nor a request-body write — for longer than the configured
/// bound.
///
/// This shares `ErrorKind::Timeout` and the exported `TimeoutError()` class
/// with an expired total deadline, but it is a different condition: a stalled
/// exchange, not a budget exhausted. The transport therefore leaves this
/// diagnostic alone when it normalizes the total deadline's text, so a
/// five-minute stall is never reported as a six-hour timeout.
///
/// The message names the setting and both ways out of it. A user measuring a
/// legitimately slow server sees that the request timed out and how to restore
/// the pre-feature behaviour: raise the bound, or set it to `0` to disable it.
pub(crate) fn read_idle_timeout(idle_ns: i64) -> ErrorDetails {
    idle_timeout(
        idle_ns,
        "no bytes moved on the connection",
        "allow a longer silence",
    )
}

/// HTTP/2 has no per-stream wire-progress source before the response head.
/// Its head bound is elapsed time, including upload, not evidence of silence.
pub(crate) fn multiplexed_head_timeout(idle_ns: i64) -> ErrorDetails {
    idle_timeout(
        idle_ns,
        "HTTP/2 response-head wait exceeded; fixed elapsed-time bound includes upload, not a byte-idle measurement",
        "allow a longer head wait",
    )
}

fn idle_timeout(idle_ns: i64, reason: &str, remedy: &str) -> ErrorDetails {
    ErrorDetails {
        kind: crate::model::exchange::measure::ErrorKind::Timeout,
        code: None,
        message: format!(
            "{READ_IDLE_TIMEOUT_PREFIX}{} s ({reason}); increase \
             benchmark.endpoint.readIdleTimeout (--read-idle-timeout-seconds) to {remedy}, \
             or set it to 0 to disable this bound",
            idle_seconds(idle_ns)
        ),
        cause: None,
        cause_chain: None,
        response_observation: None,
        timeout_deadline: Some(TimeoutDeadline::ReadIdle),
        report_type_override: None,
    }
}

/// True when `error` is a read-idle deadline failure rather than an expired
/// total deadline.
///
/// The two share a kind and an exported class, so the discriminator is the
/// structural [`ErrorDetails::timeout_deadline`] provenance — never the
/// diagnostic text, which secret redaction rewrites.
pub(crate) fn is_read_idle_timeout(error: &ErrorDetails) -> bool {
    error.timeout_deadline == Some(TimeoutDeadline::ReadIdle)
}

/// The exported message of a malformed-framing `ClientResponseError`.
///
/// aiohttp exports `repr(ClientResponseError)`, which carries the parser's
/// message as `message=<repr>` after `RequestInfo`, the redirect history, and
/// the parser's status code.
/// Only the parser message is native evidence here; the Python request-info
/// object, history tuple, and status convention are not reproduced.
pub(crate) fn client_response_error_message(parser_message: &str) -> String {
    format!(
        "ClientResponseError(message={})",
        python_repr_str(parser_message)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_idle_provenance_survives_message_redaction() {
        // A provenance secret equal to a word in the diagnostic rewrites the
        // message. Classification must read the structural provenance, not the
        // text, or the read-idle failure becomes the total deadline's
        // `TimeoutError()` and loses its diagnostic.
        let secrets = crate::model::exchange::redact::SecretValues::new(["idle".to_owned()]);
        let redacted = read_idle_timeout(300_000_000_000).redact_secrets(&secrets);
        assert_ne!(
            redacted.message,
            read_idle_timeout(300_000_000_000).message,
            "the secret must actually rewrite the diagnostic for this test to mean anything"
        );
        assert!(is_read_idle_timeout(&redacted));

        // The same redaction on a total-deadline failure must not make it look
        // like a read-idle failure.
        let total = expired_total_deadline(ErrorDetails::timeout()).redact_secrets(&secrets);
        assert!(!is_read_idle_timeout(&total));
        assert_eq!(total.timeout_deadline, Some(TimeoutDeadline::Total));
    }

    #[test]
    fn read_idle_diagnostic_names_its_setting_and_both_ways_out() {
        // A user measuring a legitimately slow server must learn how to restore
        // the behaviour that worked before this bound existed: raise it, or
        // disable it. The message therefore names both spellings of the setting
        // and the `0` escape hatch.
        let message = read_idle_timeout(300_000_000_000).message;
        assert_eq!(
            message,
            "response read idle timeout after 300 s (no bytes moved on the connection); increase \
             benchmark.endpoint.readIdleTimeout (--read-idle-timeout-seconds) to allow a longer \
             silence, or set it to 0 to disable this bound"
        );
        assert!(message.contains("benchmark.endpoint.readIdleTimeout"));
        assert!(message.contains("--read-idle-timeout-seconds"));
        assert!(message.contains("set it to 0 to disable"));
        // Seconds, never the raw nanosecond count.
        assert!(!message.contains("300000000000"), "{message}");
        assert!(!message.contains("ns)"), "{message}");
    }

    #[test]
    fn multiplexed_head_diagnostic_does_not_claim_wire_silence() {
        let error = multiplexed_head_timeout(300_000_000_000);
        assert!(is_read_idle_timeout(&error));
        assert!(error.message.contains("after 300 s"));
        assert!(error.message.contains("HTTP/2 response-head wait"));
        assert!(
            error
                .message
                .contains("fixed elapsed-time bound includes upload")
        );
        assert!(!error.message.contains("no bytes moved"));
        assert!(error.message.contains("--read-idle-timeout-seconds"));
        assert!(error.message.contains("set it to 0 to disable"));
    }

    #[test]
    fn read_idle_diagnostic_keeps_a_fractional_authored_bound_visible() {
        // A user who authored `0.5` must read `0.5 s`, not a rounded `0 s`.
        for (idle_ns, seconds) in [
            (300_000_000_000, "300"),
            (1_000_000_000, "1"),
            (500_000_000, "0.5"),
            (1_000_000, "0.001"),
            (10, "0.00000001"),
        ] {
            assert_eq!(idle_seconds(idle_ns), seconds, "idle_ns={idle_ns}");
            assert!(
                read_idle_timeout(idle_ns)
                    .message
                    .contains(&format!("after {seconds} s ")),
                "idle_ns={idle_ns}"
            );
        }
    }

    #[test]
    fn body_phase_failures_are_payload_failures() {
        let io = std::io::Error::new(std::io::ErrorKind::ConnectionReset, "reset");
        assert_eq!(
            io.failure_class(ExchangePhase::Body),
            Some(FailureClass::Payload)
        );
    }

    #[test]
    fn head_phase_io_failures_follow_the_oracle() {
        for (kind, class) in [
            (std::io::ErrorKind::ConnectionReset, FailureClass::Os),
            (std::io::ErrorKind::BrokenPipe, FailureClass::Os),
            (
                std::io::ErrorKind::UnexpectedEof,
                FailureClass::ServerDisconnected,
            ),
        ] {
            let io = std::io::Error::new(kind, "x");
            assert_eq!(io.failure_class(ExchangePhase::Head), Some(class));
        }
    }

    #[test]
    fn response_error_message_carries_the_parser_reason_without_python_objects() {
        let parser = "Invalid character in chunk size:\n\n  b'XXX'\n    ^";
        let message = client_response_error_message(parser);
        // Oracle: `message=\"Invalid character in chunk size:\\n\\n  b'XXX'\\n    ^\"`
        assert_eq!(
            message,
            "ClientResponseError(message=\"Invalid character in chunk size:\\n\\n  b'XXX'\\n    ^\")"
        );
        assert!(!message.contains("RequestInfo"));
    }

    #[test]
    fn expired_total_deadline_preserves_the_producers_cancellation_provenance() {
        for original in [ErrorDetails::timeout(), ErrorDetails::expired_timeout()] {
            let mut descriptive = original.clone();
            descriptive.message = "request timeout after 5ns".into();
            let normalized = expired_total_deadline(descriptive);
            // The one intended change is the structural provenance; every
            // other field survives the text normalization.
            let mut expected = original.clone();
            expected.timeout_deadline = Some(TimeoutDeadline::Total);
            assert_eq!(normalized, expected);
        }
    }

    #[test]
    fn chain_head_keeps_a_chain_already_headed_by_the_report_type() {
        let error = ensure_chain_head(ErrorDetails::other("x").caused_by("inner::Error", "boom"));
        assert_eq!(
            error.cause_chain,
            Some(vec!["TransportError".to_owned(), "inner::Error".to_owned()])
        );
    }

    #[test]
    fn chain_head_is_added_when_absent_empty_or_mismatched() {
        let timeout = |chain: Option<Vec<String>>| ErrorDetails {
            kind: crate::model::exchange::measure::ErrorKind::Timeout,
            code: None,
            message: "m".into(),
            cause: None,
            cause_chain: chain,
            response_observation: None,
            timeout_deadline: None,
            report_type_override: None,
        };
        let head = "TimeoutError".to_owned();
        assert_eq!(
            ensure_chain_head(timeout(None)).cause_chain,
            Some(vec![head.clone()])
        );
        assert_eq!(
            ensure_chain_head(timeout(Some(vec![]))).cause_chain,
            Some(vec![head.clone()])
        );
        assert_eq!(
            ensure_chain_head(timeout(Some(vec![head.clone()]))).cause_chain,
            Some(vec![head.clone()])
        );
        // A chain whose first name is not the exported type keeps every native
        // name behind the head.
        assert_eq!(
            ensure_chain_head(timeout(Some(vec![
                "hyper::Error".into(),
                "io::Error".into()
            ])))
            .cause_chain,
            Some(vec![head, "hyper::Error".into(), "io::Error".into()])
        );
    }
}
