// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared SSE conformance corpus: drive both public readers (`read_sse` and
//! `read_sse_with_bounded_frames`) with every wire case in
//! `conformance.json` and assert the recorded fields, data
//! payload, and error outcome. The corpus is generated from the pinned Python
//! oracle; this test is the Rust-side gate that keeps the two engines from
//! silently re-diverging.
//!
//! A case may carry a `native` block: a declared, cited, accepted divergence
//! where this engine deliberately differs from the pinned oracle (none
//! today). For those cases this gate
//! asserts `native.expect` in place of the oracle-measured `expect`, which
//! still records the pinned behavior.

use std::rc::Rc;
use std::task::{Context, Poll};

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::exchange::measure::SseFieldName;
use aiperf_core::model::exchange::measure::SseMessage;
use aiperf_core::transport_http_wire::sse::{
    SseMessageHandler, read_sse, read_sse_with_bounded_frames,
};
use bytes::Bytes;
use futures::stream;
use serde_json::Value;

/// The corpus wire chunk is a byte string: each character's code point is one
/// wire byte, so a chunk boundary may split a UTF-8 code point.
fn wire_bytes(chunk: &str) -> Bytes {
    let bytes: Vec<u8> = chunk
        .chars()
        .map(|c| u8::try_from(u32::from(c)).expect("corpus chunk is a byte string"))
        .collect();
    Bytes::from(bytes)
}

/// The corpus spells field names the way the oracle reports them; the
/// empty-name (`:` comment) field is "comment" there.
fn field_name(name: &SseFieldName) -> &str {
    match name {
        SseFieldName::Data => "data",
        SseFieldName::Event => "event",
        SseFieldName::Id => "id",
        SseFieldName::Retry => "retry",
        SseFieldName::Comment => "comment",
        SseFieldName::Other(name) => name,
    }
}

struct Collect(Vec<SseMessage>);

impl SseMessageHandler for Collect {
    fn poll_ready(&mut self, _context: &mut Context<'_>) -> Poll<Result<(), ErrorDetails>> {
        Poll::Ready(Ok(()))
    }

    fn start_send(&mut self, message: SseMessage) -> Result<(), ErrorDetails> {
        self.0.push(message);
        Ok(())
    }
}

/// Generous frame cap for the bounded reader: corpus frames are tiny, so the
/// bound never fires and the bounded path must reproduce every expectation.
const CORPUS_FRAME_CAP: usize = 1 << 20;

/// Run one case through both public readers; each must meet the expectation.
fn run_case(
    runtime: &tokio::runtime::Runtime,
    local: &tokio::task::LocalSet,
    wire: &[Value],
) -> [(Vec<SseMessage>, Option<ErrorDetails>); 2] {
    let chunks: Vec<Bytes> = wire
        .iter()
        .map(|chunk| wire_bytes(chunk.as_str().expect("wire chunk is a string")))
        .collect();

    let stream = stream::iter(chunks.iter().cloned().map(Ok));
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let mut messages = Vec::new();
    let plain = local.block_on(
        runtime,
        read_sse(
            stream,
            clock,
            aiperf_core::model::exchange::measure::SseErrorPolicy::StructuredEnvelopes,
            |m| messages.push(m),
        ),
    );

    let stream = stream::iter(chunks.into_iter().map(Ok));
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let mut handler = Collect(Vec::new());
    let bounded = local.block_on(runtime, async {
        read_sse_with_bounded_frames(
            stream,
            clock,
            aiperf_core::model::exchange::measure::SseErrorPolicy::StructuredEnvelopes,
            CORPUS_FRAME_CAP,
            &mut handler,
        )
        .await
    });

    [(messages, plain.err()), (handler.0, bounded.err())]
}

/// The fallback repr embeds the arrival clock; both sides compare with
/// `perf_ns=<digits>` normalized to `perf_ns=N` (the corpus is generated
/// with the same replacement).
fn normalize_perf_ns(message: &str) -> String {
    let mut out = String::with_capacity(message.len());
    let mut rest = message;
    while let Some(index) = rest.find("perf_ns=") {
        out.push_str(&rest[..index]);
        let tail = &rest[index + "perf_ns=".len()..];
        let bytes = tail.as_bytes();
        let mut len = usize::from(bytes.first() == Some(&b'-'));
        while len < bytes.len() && bytes[len].is_ascii_digit() {
            len += 1;
        }
        if len == 0 || (len == 1 && bytes[0] == b'-') {
            // Not a `perf_ns=<digits>` form (e.g. the corpus's already-
            // normalized `perf_ns=N`): pass it through untouched.
            out.push_str("perf_ns=");
            rest = tail;
            continue;
        }
        out.push_str("perf_ns=N");
        rest = &tail[len..];
    }
    out.push_str(rest);
    out
}

/// Assert a v2 corpus error expectation: `{"type", "code", "message"}` —
/// the oracle's exception class name, pseudo-status (null for the uncaught
/// TypeError recursion escape), and the complete message text, with the
/// fallback repr's arrival clock normalized on both sides.
fn assert_error(name: &str, expected: &Value, error: Option<ErrorDetails>) {
    let Some(error) = error else {
        panic!("{name}: expected an SSE error, but the stream completed");
    };
    let expected_type = expected["type"].as_str().expect("error.type is a string");
    assert_eq!(
        error.kind.report_type_name(),
        expected_type,
        "{name}: exported error type"
    );
    match &expected["code"] {
        Value::Null => assert_eq!(error.code, None, "{name}: code must be null"),
        code => {
            let code = code.as_u64().expect("error.code is a u64");
            assert_eq!(
                error.code,
                Some(u16::try_from(code).expect("error.code fits u16")),
                "{name}: error code"
            );
        }
    }
    let expected_message = expected["message"]
        .as_str()
        .expect("error.message is a string");
    // This corpus pins str(exc), not exported ErrorDetails.from_exception.
    // Apply the export contract to that independently measured exception text.
    let expected_message = aiperf_core::model::exchange::redact::redact_error_detail(
        &normalize_perf_ns(expected_message),
    );
    let expected_repr = format!(
        "{expected_type}({})",
        aiperf_core::cpython_compat::repr::python_repr_str(&expected_message)
    );
    let expected_repr = aiperf_core::model::exchange::redact::redact_error_detail(&expected_repr);
    let expected_repr = if expected_repr.chars().count() > 4096 {
        format!("{}…", expected_repr.chars().take(4096).collect::<String>())
    } else {
        expected_repr
    };
    assert_eq!(
        normalize_perf_ns(&error.message),
        expected_repr,
        "{name}: error message"
    );
}

fn assert_case(
    name: &str,
    reader: &str,
    expected: &Value,
    outcome: (Vec<SseMessage>, Option<ErrorDetails>),
) {
    let (messages, error) = outcome;
    match &expected["error"] {
        Value::Null => assert!(
            error.is_none(),
            "{name} ({reader}): unexpected error from the reader: {error:?}"
        ),
        expected_error => assert_error(name, expected_error, error),
    }

    let expected_messages = expected["messages"]
        .as_array()
        .expect("expect.messages is an array");
    assert_eq!(
        messages.len(),
        expected_messages.len(),
        "{name} ({reader}): delivered message count"
    );
    for (message, expected_message) in messages.iter().zip(expected_messages) {
        let expected_fields = expected_message["fields"]
            .as_array()
            .expect("expect.messages[].fields is an array");
        assert_eq!(
            message.packets.len(),
            expected_fields.len(),
            "{name} ({reader}): field count"
        );
        for (packet, expected_field) in message.packets.iter().zip(expected_fields) {
            let pair = expected_field.as_array().expect("field is [name, value]");
            assert_eq!(
                field_name(&packet.name),
                pair[0].as_str().expect("field name is a string"),
                "{name} ({reader}): field name"
            );
            assert_eq!(
                packet.value.as_deref(),
                pair[1].as_str(),
                "{name} ({reader}): field value"
            );
        }
        assert_eq!(
            message.data().as_deref(),
            expected_message["data"].as_str(),
            "{name} ({reader}): data payload"
        );
    }
}

#[test]
fn sse_conformance_corpus() {
    let corpus: Value = serde_json::from_str(include_str!(
        "../../../../../contracts/sse/v1/conformance.json"
    ))
    .expect("corpus is valid JSON");
    assert_eq!(corpus["version"], 2, "unsupported corpus version");
    let cases = corpus["cases"]
        .as_array()
        .expect("corpus cases is an array");
    assert!(cases.len() >= 50, "corpus should cover the SSE surface");

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current-thread runtime");
    let local = tokio::task::LocalSet::new();

    for case in cases {
        let name = case["name"].as_str().expect("case name is a string");
        let [plain, bounded] = run_case(
            &runtime,
            &local,
            case["wire"]
                .as_array()
                .expect("case wire is an array of chunks"),
        );
        // A declared `native` divergence swaps the assertion target to the
        // native engine's pinned behavior; the oracle-measured `expect` stays
        // in the corpus as the record of pinned-oracle behavior.
        let expected = match case.get("native") {
            Some(native) => {
                assert!(
                    native["reference"]
                        .as_str()
                        .is_some_and(|reference| !reference.is_empty()),
                    "{name}: a declared divergence must carry a reference citation"
                );
                &native["expect"]
            }
            None => &case["expect"],
        };
        assert_case(name, "read_sse", expected, plain);
        assert_case(name, "read_sse_with_bounded_frames", expected, bounded);
    }
}
