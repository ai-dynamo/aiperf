// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Final JSON-body projection for `AIPERF_ENDPOINT_REQUEST_ID_FIELD`.

use bytes::Bytes;
use serde_json::Value;

const ORJSON_LOAD_DEPTH_LIMIT: usize = 1024;
const ORJSON_DUMP_DEPTH_LIMIT: usize = 254;
const DEEP_JSON_STACK_BYTES: usize = 16 * 1024 * 1024;

/// Result of applying the opt-in request-ID projection.
#[derive(Debug)]
pub(crate) struct RequestIdProjection {
    pub body: Bytes,
    /// Whether a JSON object was decoded and re-serialized. Only this case may
    /// invalidate facts that composition derived from the original body.
    pub projected: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RequestIdProjectionError {
    /// `orjson.dumps` raises at this boundary after a successful deep load.
    SerializationDepth,
    /// The bounded deep-parser worker could not be started or completed.
    DeepWorker,
}

impl std::fmt::Display for RequestIdProjectionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SerializationDepth => formatter.write_str(
                "AIPERF_ENDPOINT_REQUEST_ID_FIELD projection failed: Recursion limit reached (Python AIPerf's 254-level JSON serialization budget)",
            ),
            Self::DeepWorker => {
                formatter.write_str("request-ID deep JSON projection worker failed")
            }
        }
    }
}

impl std::error::Error for RequestIdProjectionError {}

/// Copy a body into a fresh JSON object carrying `request_id`, preserving the
/// original allocation whenever the oracle would forward it unchanged.
///
/// Deep JSON follows the oracle's separate load and dump budgets. A pre-scan
/// rejects loads past 1024 levels as passthrough input; 128..=1024 levels are
/// parsed, serialized, and dropped on a bounded large-stack worker so recursive
/// serde and `Value` destruction never consume the dispatch worker's stack.
pub(crate) fn with_request_id(
    body: Bytes,
    field: &str,
    request_id: &str,
) -> Result<RequestIdProjection, RequestIdProjectionError> {
    if request_id.is_empty() {
        return Ok(unchanged(body));
    }
    let depth = json_depth(&body);
    if depth > ORJSON_LOAD_DEPTH_LIMIT {
        return Ok(unchanged(body));
    }
    if depth < 128 {
        return project(body, field, request_id, depth);
    }
    let field = field.to_owned();
    let request_id = request_id.to_owned();
    std::thread::Builder::new()
        .stack_size(DEEP_JSON_STACK_BYTES)
        .spawn(move || project(body, &field, &request_id, depth))
        .map_err(|_| RequestIdProjectionError::DeepWorker)?
        .join()
        .map_err(|_| RequestIdProjectionError::DeepWorker)?
}

fn unchanged(body: Bytes) -> RequestIdProjection {
    RequestIdProjection {
        body,
        projected: false,
    }
}

fn project(
    body: Bytes,
    field: &str,
    request_id: &str,
    depth: usize,
) -> Result<RequestIdProjection, RequestIdProjectionError> {
    let normalized = normalize_integer_negative_zero(&body);
    let mut deserializer = serde_json::Deserializer::from_slice(&normalized);
    if depth >= 128 {
        deserializer.disable_recursion_limit();
    }
    let Ok(mut value) = <Value as serde::Deserialize>::deserialize(&mut deserializer) else {
        return Ok(unchanged(body));
    };
    if deserializer.end().is_err() {
        return Ok(unchanged(body));
    }
    let Value::Object(object) = &mut value else {
        return Ok(unchanged(body));
    };
    object.insert(field.to_owned(), Value::String(request_id.to_owned()));
    if json_value_depth(&value) > ORJSON_DUMP_DEPTH_LIMIT {
        return Err(RequestIdProjectionError::SerializationDepth);
    }
    match serde_json::to_vec(&value) {
        Ok(encoded) => Ok(RequestIdProjection {
            body: Bytes::from(normalize_positive_exponents(&encoded)),
            projected: true,
        }),
        // A Value decoded above contains only finite numbers and serializable
        // strings. Retain the original rather than failing the request if that
        // serializer invariant ever changes.
        Err(_) => Ok(unchanged(body)),
    }
}

/// Maximum JSON container nesting, scanned iteratively with string contents and
/// escapes skipped. A scalar or malformed text measures zero; decoding remains
/// the syntax authority.
fn json_depth(encoded: &[u8]) -> usize {
    let mut depth = 0_usize;
    let mut max_depth = 0_usize;
    let mut in_string = false;
    let mut escaped = false;
    for &byte in encoded {
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'{' | b'[' => {
                depth += 1;
                max_depth = max_depth.max(depth);
            }
            b'}' | b']' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    max_depth
}

/// Measure dump-relevant container nesting without recursive traversal. Every
/// object counts, arrays count only when non-empty, and scalars never count.
/// Empty arrays therefore remain valid at level 255 while empty objects and
/// non-empty arrays at that level exceed the budget.
fn json_value_depth(value: &Value) -> usize {
    let mut max_depth = 0_usize;
    let mut stack = vec![(value, 0_usize)];
    while let Some((value, depth)) = stack.pop() {
        let child_depth = depth + 1;
        match value {
            Value::Array(items) if !items.is_empty() => {
                max_depth = max_depth.max(child_depth);
                for item in items {
                    stack.push((item, child_depth));
                }
            }
            Value::Object(map) => {
                max_depth = max_depth.max(child_depth);
                for item in map.values() {
                    stack.push((item, child_depth));
                }
            }
            _ => {}
        }
    }
    max_depth
}

/// Python's integer parser canonicalizes a token that is exactly `-0` to the
/// integer zero, while `-0.0` remains a negative floating zero. Normalize that
/// one token before serde chooses its numeric representation.
fn normalize_integer_negative_zero(encoded: &[u8]) -> Vec<u8> {
    map_json_numbers(encoded, |token, output| {
        if token == b"-0" {
            output.push(b'0');
        } else {
            output.extend_from_slice(token);
        }
    })
}

/// Defensively retain `orjson`'s `+` on nonnegative exponents. Current
/// shortest-round-trip writers already include it; this pass guards that spelling
/// explicitly without interpreting string contents as numbers.
fn normalize_positive_exponents(encoded: &[u8]) -> Vec<u8> {
    map_json_numbers(encoded, |token, output| {
        for (index, byte) in token.iter().copied().enumerate() {
            output.push(byte);
            if matches!(byte, b'e' | b'E') && !matches!(token.get(index + 1), Some(b'+' | b'-')) {
                output.push(b'+');
            }
        }
    })
}

/// Transform number tokens without ever interpreting string contents or JSON
/// literals as numbers. Both normalizers run on otherwise byte-preserved JSON.
fn map_json_numbers(encoded: &[u8], mut map: impl FnMut(&[u8], &mut Vec<u8>)) -> Vec<u8> {
    let mut output = Vec::with_capacity(encoded.len() + 4);
    let mut index = 0;
    while index < encoded.len() {
        match encoded[index] {
            b'"' => {
                output.push(encoded[index]);
                index += 1;
                while index < encoded.len() {
                    let byte = encoded[index];
                    output.push(byte);
                    index += 1;
                    match byte {
                        b'\\' if index < encoded.len() => {
                            output.push(encoded[index]);
                            index += 1;
                        }
                        b'"' => break,
                        _ => {}
                    }
                }
            }
            b'-' | b'0'..=b'9' => {
                let start = index;
                index += 1;
                while index < encoded.len()
                    && matches!(
                        encoded[index],
                        b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9'
                    )
                {
                    index += 1;
                }
                map(&encoded[start..index], &mut output);
            }
            byte => {
                output.push(byte);
                index += 1;
            }
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    const REQUEST_ID: &str = "3f1c9a52-0d7e-4b8e-9a51-6c2f4e8d1b70";

    #[test]
    fn oracle_goldens_cover_order_numbers_unicode_and_passthrough() {
        // Captured remotely with the oracle-locked orjson 3.11.9 using
        // with_request_id from ai-dynamo/aiperf@405a74cc.
        let cases: &[(&[u8], &[u8])] = &[
            (
                br#"{"model":"m","prompt":"hi"}"#,
                br#"{"model":"m","prompt":"hi","rid":"3f1c9a52-0d7e-4b8e-9a51-6c2f4e8d1b70"}"#,
            ),
            (
                br#"{ "z" : 1, "a" : [true, null], "text" : "x" }"#,
                br#"{"z":1,"a":[true,null],"text":"x","rid":"3f1c9a52-0d7e-4b8e-9a51-6c2f4e8d1b70"}"#,
            ),
            (
                br#"{"rid":"from-dataset","model":"m"}"#,
                br#"{"rid":"3f1c9a52-0d7e-4b8e-9a51-6c2f4e8d1b70","model":"m"}"#,
            ),
            (
                br#"{"a":1,"b":2,"a":3}"#,
                br#"{"a":3,"b":2,"rid":"3f1c9a52-0d7e-4b8e-9a51-6c2f4e8d1b70"}"#,
            ),
            (
                "{\"café\":\"☃\",\"control\":\"a\\u000bb\\n\",\"quote\":\"\\\"\\\\\",\"solidus\":\"</script>\"}".as_bytes(),
                "{\"café\":\"☃\",\"control\":\"a\\u000bb\\n\",\"quote\":\"\\\"\\\\\",\"solidus\":\"</script>\",\"rid\":\"3f1c9a52-0d7e-4b8e-9a51-6c2f4e8d1b70\"}".as_bytes(),
            ),
            (
                br#"{"string":"1e20 and -0","negzero":-0,"negfloatzero":-0.0}"#,
                br#"{"string":"1e20 and -0","negzero":0,"negfloatzero":-0.0,"rid":"3f1c9a52-0d7e-4b8e-9a51-6c2f4e8d1b70"}"#,
            ),
            (
                br#"{"zero":0,"negzero":-0,"floatzero":0.0,"negfloatzero":-0.0,"one":1.0,"e20":1e20,"e21":1e21,"em7":1e-7,"em6":1e-6,"precision":1.2345678901234567,"safe":9007199254740993}"#,
                br#"{"zero":0,"negzero":0,"floatzero":0.0,"negfloatzero":-0.0,"one":1.0,"e20":1e+20,"e21":1e+21,"em7":1e-7,"em6":1e-6,"precision":1.2345678901234567,"safe":9007199254740993,"rid":"3f1c9a52-0d7e-4b8e-9a51-6c2f4e8d1b70"}"#,
            ),
            (
                br#"{"n":-9223372036854775808}"#,
                br#"{"n":-9223372036854775808,"rid":"3f1c9a52-0d7e-4b8e-9a51-6c2f4e8d1b70"}"#,
            ),
            (
                br#"{"n":-9223372036854775809}"#,
                br#"{"n":-9.223372036854776e+18,"rid":"3f1c9a52-0d7e-4b8e-9a51-6c2f4e8d1b70"}"#,
            ),
            (
                br#"{"n":18446744073709551615}"#,
                br#"{"n":18446744073709551615,"rid":"3f1c9a52-0d7e-4b8e-9a51-6c2f4e8d1b70"}"#,
            ),
            (
                br#"{"n":18446744073709551616}"#,
                br#"{"n":1.8446744073709552e+19,"rid":"3f1c9a52-0d7e-4b8e-9a51-6c2f4e8d1b70"}"#,
            ),
            (
                br#"{"max":1e308,"subnormal":5e-324}"#,
                br#"{"max":1e+308,"subnormal":5e-324,"rid":"3f1c9a52-0d7e-4b8e-9a51-6c2f4e8d1b70"}"#,
            ),
            (br#"{"n":1e309}"#, br#"{"n":1e309}"#),
            (
                br#"{"nan":NaN,"inf":Infinity,"ninf":-Infinity}"#,
                br#"{"nan":NaN,"inf":Infinity,"ninf":-Infinity}"#,
            ),
            (br#"[1,2]"#, br#"[1,2]"#),
            (b"not json", b"not json"),
        ];
        for (input, expected) in cases {
            let projection = with_request_id(Bytes::copy_from_slice(input), "rid", REQUEST_ID)
                .expect("golden projection stays within the oracle budgets");
            assert!(projection.projected || *input == *expected);
            assert_eq!(
                projection.body.as_ref(),
                *expected,
                "input: {}",
                String::from_utf8_lossy(input)
            );
        }
    }

    #[test]
    fn unchanged_and_empty_id_paths_retain_the_original_allocation() {
        for input in [b"not json".as_slice(), br#"[1,2]"#, br#"{"n":1e309}"#] {
            let shared = Bytes::copy_from_slice(input);
            let projection = with_request_id(shared.clone(), "rid", REQUEST_ID)
                .expect("passthrough does not need a deep worker");
            assert!(!projection.projected);
            assert_eq!(projection.body.as_ptr(), shared.as_ptr());
        }
        let shared = Bytes::from_static(br#"{"model":"m"}"#);
        let projection =
            with_request_id(shared.clone(), "rid", "").expect("an empty ID is always passthrough");
        assert!(!projection.projected);
        assert_eq!(projection.body.as_ptr(), shared.as_ptr());
    }

    #[test]
    fn shared_prepared_bytes_survive_replays_with_distinct_ids() {
        let shared = Bytes::from_static(br#"{"model":"m","prompt":"hi"}"#);
        let first = with_request_id(shared.clone(), "rid", "first")
            .expect("first replay projects")
            .body;
        let second = with_request_id(shared.clone(), "rid", "second")
            .expect("second replay projects")
            .body;
        assert_eq!(
            shared,
            Bytes::from_static(br#"{"model":"m","prompt":"hi"}"#)
        );
        assert_eq!(
            first,
            Bytes::from_static(br#"{"model":"m","prompt":"hi","rid":"first"}"#)
        );
        assert_eq!(
            second,
            Bytes::from_static(br#"{"model":"m","prompt":"hi","rid":"second"}"#)
        );
    }

    #[test]
    fn oracle_depth_budgets_cover_deep_success_and_rejection_boundaries() {
        fn nested_object(depth: usize) -> Vec<u8> {
            assert!(depth >= 2);
            let arrays = depth - 2;
            let mut body = b"{\"outer\":".to_vec();
            body.extend(std::iter::repeat_n(b'[', arrays));
            body.extend_from_slice(b"{\"n\":1}");
            body.extend(std::iter::repeat_n(b']', arrays));
            body.push(b'}');
            body
        }

        for depth in [128, 200, ORJSON_DUMP_DEPTH_LIMIT] {
            let projection = with_request_id(Bytes::from(nested_object(depth)), "rid", REQUEST_ID)
                .expect("oracle loads and dumps this depth");
            assert!(projection.projected, "depth {depth} must not pass through");
            assert!(
                projection
                    .body
                    .ends_with(format!(",\"rid\":\"{REQUEST_ID}\"}}").as_bytes()),
                "depth {depth} carries the root request ID"
            );
        }

        for depth in [ORJSON_DUMP_DEPTH_LIMIT + 1, ORJSON_LOAD_DEPTH_LIMIT] {
            let error = with_request_id(Bytes::from(nested_object(depth)), "rid", REQUEST_ID)
                .expect_err("orjson dumps fails after these successful loads");
            assert_eq!(error, RequestIdProjectionError::SerializationDepth);
        }

        fn nested_empty(depth: usize, array: bool) -> Vec<u8> {
            assert!(depth >= 3);
            let arrays = depth - 2;
            let mut body = b"{\"outer\":".to_vec();
            body.extend(std::iter::repeat_n(b'[', arrays));
            body.extend_from_slice(if array { b"[]" } else { b"{}" });
            body.extend(std::iter::repeat_n(b']', arrays));
            body.push(b'}');
            body
        }

        let projection = with_request_id(
            Bytes::from(nested_empty(ORJSON_DUMP_DEPTH_LIMIT + 1, true)),
            "rid",
            REQUEST_ID,
        )
        .expect("an empty list at level 255 has no dump-depth check");
        assert!(projection.projected);
        for array in [false, true] {
            let error = with_request_id(
                Bytes::from(nested_empty(ORJSON_DUMP_DEPTH_LIMIT + 2, array)),
                "rid",
                REQUEST_ID,
            )
            .expect_err("a non-empty list parent or object exceeds the dump budget");
            assert_eq!(error, RequestIdProjectionError::SerializationDepth);
        }
        let error = with_request_id(
            Bytes::from(nested_empty(ORJSON_DUMP_DEPTH_LIMIT + 1, false)),
            "rid",
            REQUEST_ID,
        )
        .expect_err("an empty object at level 255 exceeds the dump budget");
        assert_eq!(error, RequestIdProjectionError::SerializationDepth);

        let empty_load_too_deep = nested_empty(ORJSON_LOAD_DEPTH_LIMIT + 1, true);
        let projection = with_request_id(
            Bytes::copy_from_slice(&empty_load_too_deep),
            "rid",
            REQUEST_ID,
        )
        .expect("empty containers still count for the load limit");
        assert!(!projection.projected);
        assert_eq!(projection.body.as_ref(), empty_load_too_deep.as_slice());

        let too_deep = nested_object(ORJSON_LOAD_DEPTH_LIMIT + 1);
        let projection = with_request_id(Bytes::copy_from_slice(&too_deep), "rid", REQUEST_ID)
            .expect("an oracle load failure is passthrough");
        assert!(!projection.projected);
        assert_eq!(projection.body.as_ref(), too_deep.as_slice());
    }
}
