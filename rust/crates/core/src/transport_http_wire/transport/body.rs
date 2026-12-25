// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pluggable request-body encoding, including multipart file descriptors.
//!
//! Endpoint formatters keep binary data JSON-safe as
//! `{b64_data, filename, content_type}` until this final wire boundary.

use std::fmt::Write as _;
use std::hash::{Hash, Hasher};

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use serde_json::Value;

use crate::cpython_compat::repr::{number_str, value_is_falsy, value_repr};
use crate::model::exchange::measure::ErrorDetails;

/// An encoded request body and the exact wire content type it requires.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedRequestBody {
    /// Complete request bytes.
    pub bytes: Bytes,
    /// Content-Type header, including a multipart boundary when applicable.
    pub content_type: String,
}

/// Extensible conversion from a decoded payload into transport-ready bytes.
pub trait RequestBodyEncoder {
    /// Encode one request payload.
    fn encode(&self, payload: &Value) -> Result<EncodedRequestBody, ErrorDetails>;
}

/// Compact application/json request encoder.
#[derive(Debug, Clone, Copy, Default)]
pub struct JsonBodyEncoder;

impl RequestBodyEncoder for JsonBodyEncoder {
    fn encode(&self, payload: &Value) -> Result<EncodedRequestBody, ErrorDetails> {
        serde_json::to_vec(payload)
            .map(Bytes::from)
            .map(|bytes| EncodedRequestBody {
                bytes,
                content_type: "application/json".into(),
            })
            .map_err(|error| {
                ErrorDetails::other(format!("serialize JSON body: {error}"))
                    .caused_by("serde_json::Error", &error)
            })
    }
}

/// RFC 7578 multipart/form-data encoder for endpoint file descriptors.
#[derive(Debug, Clone, Copy, Default)]
pub struct MultipartBodyEncoder;

impl RequestBodyEncoder for MultipartBodyEncoder {
    fn encode(&self, payload: &Value) -> Result<EncodedRequestBody, ErrorDetails> {
        let object = payload.as_object().ok_or_else(|| {
            ErrorDetails::other("multipart request payload must be a JSON object")
        })?;
        let boundary = boundary_for(payload)?;
        let mut body = Vec::new();
        for (name, value) in object {
            if value.is_null() {
                continue;
            }
            // An empty array emits no parts, and the oracle never touches
            // the field's name in that case — skip it ahead of name
            // validation.
            if let Value::Array(items) = value
                && items.is_empty()
            {
                continue;
            }
            // Name classification, layered as the oracle does: control
            // characters (C0 except tab, plus DEL) are rejected up front for
            // every part kind (the oracle's `_safe_header` ValueError);
            // QCONTENT-clean names render through `quoted_string`; a
            // non-ASCII name takes the RFC 5987 `name*=utf-8''…` fallback —
            // which the oracle EMITS for a file part (its `filename="…"`
            // parameter satisfies the write path's `assert "name=" in …`)
            // but never for a text part (the bare fallback trips that assert
            // and the request crashes with a bare AssertionError, so natively
            // a non-ASCII name on a text field fails closed).
            validate_header_value(name, "field name")?;
            let quoted_name = quoted_string(name);
            if let Some(file) = file_descriptor(name, value)? {
                validate_header_value(&file.filename, "filename")?;
                validate_header_value(&file.content_type, "content type")?;
                let name_param = match &quoted_name {
                    Ok(quoted) => format!("name=\"{quoted}\""),
                    Err(_) => format!("name*=utf-8''{}", quote_filename(name)),
                };
                // aiohttp's part header order: Content-Type first (set when
                // the payload is created), then Content-Disposition
                // (appended by set_content_disposition).
                body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
                body.extend_from_slice(
                    format!(
                        "Content-Type: {}\r\nContent-Disposition: form-data; {}; filename=\"{}\"\r\n\r\n",
                        file.content_type,
                        name_param,
                        quote_filename(&file.filename),
                    )
                    .as_bytes(),
                );
                body.extend_from_slice(&file.bytes);
                body.extend_from_slice(b"\r\n");
                continue;
            }
            // A text field's name must render as a quoted-string: the
            // oracle's write path crashes on the bare `name*=` fallback, so
            // no complete request is ever emitted for one — natively fail
            // closed before encoding (when a good field precedes the bad
            // one, the oracle's streaming write emits that part first, a
            // crash artifact; the atomic rejection fails the same request).
            let quoted_name = quoted_name?;
            // A top-level array emits one text part per element under the
            // verbatim key, in order (the oracle's repeated-fields rule);
            // an empty array emits nothing. A file descriptor is
            // recognized only at the top level — inside a list it renders as
            // a text part holding its Python repr, like any other object.
            let items: &[Value] = match value {
                Value::Array(items) => items,
                other => std::slice::from_ref(other),
            };
            for item in items {
                body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
                body.extend_from_slice(
                    format!(
                        "Content-Type: text/plain; charset=utf-8\r\nContent-Disposition: form-data; name=\"{quoted_name}\"\r\n\r\n"
                    )
                    .as_bytes(),
                );
                body.extend_from_slice(form_value(item).as_bytes());
                body.extend_from_slice(b"\r\n");
            }
        }
        body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
        Ok(EncodedRequestBody {
            bytes: Bytes::from(body),
            content_type: format!("multipart/form-data; boundary={boundary}"),
        })
    }
}

struct FilePart {
    bytes: Vec<u8>,
    filename: String,
    content_type: String,
}

/// Recognize a top-level `{b64_data, filename, content_type}` file
/// descriptor. A missing or empty `filename` defaults to the field key, and
/// an empty `content_type` to `application/octet-stream` — the oracle's
/// `value.get("filename") or key` / `or "application/octet-stream"` (falsy)
/// rules.
fn file_descriptor(key: &str, value: &Value) -> Result<Option<FilePart>, ErrorDetails> {
    let Some(object) = value.as_object() else {
        return Ok(None);
    };
    let Some(encoded) = object.get("b64_data").and_then(Value::as_str) else {
        return Ok(None);
    };
    let bytes = STANDARD.decode(encoded).map_err(|error| {
        ErrorDetails::other(format!("multipart b64_data is not valid base64: {error}"))
            .caused_by("base64::DecodeError", &error)
    })?;
    Ok(Some(FilePart {
        bytes,
        filename: descriptor_string(object, "filename", key, key)?,
        content_type: descriptor_string(object, "content_type", "application/octet-stream", key)?,
    }))
}

/// The oracle's `value.get(field) or <default>` plus `add_field`'s
/// isinstance check: a string is used (an empty one
/// is falsy and defaults), a falsy non-string (null/false/0/[]/{})
/// defaults, and a truthy non-string raises the oracle's TypeError ("must
/// be an instance of str") — natively a clean error.
fn descriptor_string(
    object: &serde_json::Map<String, Value>,
    field: &str,
    default: &str,
    key: &str,
) -> Result<String, ErrorDetails> {
    match object.get(field) {
        Some(Value::String(value)) if !value.is_empty() => Ok(value.clone()),
        None => Ok(default.to_owned()),
        Some(value) if value_is_falsy(value) => Ok(default.to_owned()),
        Some(other) => Err(ErrorDetails::other(format!(
            "multipart field {key:?}: {field} must be a string, got {}",
            json_type_name(other)
        ))),
    }
}

fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// The oracle's per-item stringification (`_build_form_data`): a bool is
/// `str(item).lower()`; everything else is Python `str(item)` — strings
/// verbatim, integers in decimal, floats in CPython spelling, a null item as
/// `None`, and a nested array/object as its Python repr.
fn form_value(value: &Value) -> String {
    match value {
        Value::Bool(boolean) => if *boolean { "true" } else { "false" }.to_owned(),
        Value::Null => "None".to_owned(),
        Value::String(text) => text.clone(),
        Value::Number(number) => number_str(number),
        Value::Array(_) | Value::Object(_) => value_repr(value),
    }
}

/// aiohttp's `quoted_string` for the `name` disposition parameter: every
/// character must be in QCONTENT (printable ASCII or tab; characters outside
/// QDTEXT — space, tab, `"`, and `\` — are backslash-escaped). The oracle's
/// failure modes outside QCONTENT split by part kind:
/// control characters (C0 except tab, plus DEL) are rejected for
/// every field via `_safe_header`'s ValueError at `add_field`; a non-ASCII
/// name takes the RFC 5987 `name*=utf-8''…` fallback, which the oracle's
/// multipart write path tolerates ONLY for file parts — their
/// `filename="…"` parameter contains the `name=` substring its
/// `assert "name=" in …` requires — while a text part's bare `name*=`
/// disposition trips the assert and the request crashes with a bare
/// `AssertionError` (verified with a live client: no complete request
/// reaches the server). The caller maps that split: file parts use the
/// fallback, text parts fail closed with a clean error.
fn quoted_string(value: &str) -> Result<String, ErrorDetails> {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\t' | ' ' | '"' | '\\' => {
                out.push('\\');
                out.push(ch);
            }
            // QDTEXT: printable ASCII except space, `"`, and `\` (handled
            // above).
            '!'..='~' => out.push(ch),
            _ => {
                return Err(ErrorDetails::other(format!(
                    "multipart field name must be 7-bit RFC 5322 quoted-string content, got {value:?}"
                )));
            }
        }
    }
    Ok(out)
}

/// Python's `urllib.parse.quote(val, safe="")` for the `filename`
/// disposition parameter: every byte outside the always-safe set
/// (`A-Z a-z 0-9 _ . - ~`) is percent-encoded as its UTF-8 bytes with
/// uppercase hex (a space becomes `%20`, `é` becomes `%C3%A9`).
fn quote_filename(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.as_bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'.' | b'-' | b'~' => {
                out.push(*byte as char);
            }
            byte => {
                let _ = write!(out, "%{byte:02X}");
            }
        }
    }
    out
}

fn boundary_for(payload: &Value) -> Result<String, ErrorDetails> {
    let serialized = serde_json::to_vec(payload).map_err(|error| {
        ErrorDetails::other(format!("serialize multipart boundary seed: {error}"))
            .caused_by("serde_json::Error", &error)
    })?;
    let mut first = std::collections::hash_map::DefaultHasher::new();
    serialized.hash(&mut first);
    let mut second = std::collections::hash_map::DefaultHasher::new();
    0xa1_5e_2f_u64.hash(&mut second);
    serialized.hash(&mut second);
    Ok(format!(
        "aiperf-{:016x}{:016x}",
        first.finish(),
        second.finish()
    ))
}

/// The oracle's `_safe_header` rejection for the filename and content-type
/// parameters: every C0 control except tab, plus DEL, is refused (header
/// injection); the native error mirrors the oracle's `ValueError`.
/// Field names reject those characters through
/// [`quoted_string`]'s QCONTENT check instead.
fn validate_header_value(value: &str, label: &str) -> Result<(), ErrorDetails> {
    if value
        .chars()
        .any(|ch| (ch as u32) < 0x20 && ch != '\t' || ch == '\x7f')
    {
        Err(ErrorDetails::other(format!(
            "multipart {label} must not contain control characters"
        )))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn json_encoder_is_compact_and_typed() {
        let encoded = JsonBodyEncoder.encode(&json!({"a":1})).unwrap();
        assert_eq!(encoded.bytes, br#"{"a":1}"#[..]);
        assert_eq!(encoded.content_type, "application/json");
    }

    /// Encode and return (body text, boundary) so expected bytes can be
    /// written with the deterministic boundary inlined.
    fn encode_text(payload: Value) -> (String, String) {
        let encoded = MultipartBodyEncoder.encode(&payload).unwrap();
        let boundary = encoded
            .content_type
            .strip_prefix("multipart/form-data; boundary=")
            .expect("multipart content type")
            .to_owned();
        assert!(boundary.starts_with("aiperf-"));
        (
            String::from_utf8(encoded.bytes.to_vec()).expect("body is UTF-8"),
            boundary,
        )
    }

    /// The exact oracle bytes for each case below were measured by running a
    /// verbatim copy of the oracle's `_build_form_data` at `80662af4`
    /// (requires upstream fix `fd38d245`; absent at `30e1005d6`) under aiohttp
    /// 3.14.4; only the
    /// boundary differs (the oracle's is a random uuid4, natively
    /// deterministic per payload).
    #[test]
    fn multipart_repeated_list_fields_match_the_oracle() {
        let (body, boundary) = encode_text(json!({
            "timestamp_granularities[]": ["word", "segment"],
            "model": "whisper-1"
        }));
        let expected = format!(
            "--{boundary}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Disposition: form-data; name=\"timestamp_granularities[]\"\r\n\r\nword\r\n\
             --{boundary}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Disposition: form-data; name=\"timestamp_granularities[]\"\r\n\r\nsegment\r\n\
             --{boundary}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n\
             --{boundary}--\r\n"
        );
        assert_eq!(body, expected);
    }

    #[test]
    fn multipart_empty_list_emits_no_parts() {
        let (body, boundary) = encode_text(json!({"a": [], "b": "x"}));
        let expected = format!(
            "--{boundary}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Disposition: form-data; name=\"b\"\r\n\r\nx\r\n--{boundary}--\r\n"
        );
        assert_eq!(body, expected);
    }

    #[test]
    fn multipart_mixed_and_nested_items_render_python_spellings() {
        // Oracle: bool → str(item).lower(); everything else → str(item) —
        // None for null, repr for nested containers.
        let (body, boundary) = encode_text(json!({"k": [true, false, 2, 1.5, null, "s"]}));
        let expected = format!(
            "--{boundary}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Disposition: form-data; name=\"k\"\r\n\r\ntrue\r\n\
             --{boundary}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Disposition: form-data; name=\"k\"\r\n\r\nfalse\r\n\
             --{boundary}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Disposition: form-data; name=\"k\"\r\n\r\n2\r\n\
             --{boundary}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Disposition: form-data; name=\"k\"\r\n\r\n1.5\r\n\
             --{boundary}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Disposition: form-data; name=\"k\"\r\n\r\nNone\r\n\
             --{boundary}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Disposition: form-data; name=\"k\"\r\n\r\ns\r\n\
             --{boundary}--\r\n"
        );
        assert_eq!(body, expected);

        let (body, boundary) = encode_text(json!({"k": [["a", true], {"x": 1, "y": null}]}));
        let expected = format!(
            "--{boundary}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Disposition: form-data; name=\"k\"\r\n\r\n['a', True]\r\n\
             --{boundary}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Disposition: form-data; name=\"k\"\r\n\r\n{{'x': 1, 'y': None}}\r\n\
             --{boundary}--\r\n"
        );
        assert_eq!(body, expected);

        // A top-level non-file object is a single repr'd text part.
        let (body, boundary) = encode_text(json!({"k": {"x": 1, "y": [true]}}));
        let expected = format!(
            "--{boundary}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Disposition: form-data; name=\"k\"\r\n\r\n{{'x': 1, 'y': [True]}}\r\n\
             --{boundary}--\r\n"
        );
        assert_eq!(body, expected);
    }

    #[test]
    fn multipart_floats_render_cpython_spelling() {
        let (body, boundary) = encode_text(json!({"k": [1e16, 1e-7, -0.0, 1.0]}));
        let expected = format!(
            "--{boundary}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Disposition: form-data; name=\"k\"\r\n\r\n1e+16\r\n\
             --{boundary}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Disposition: form-data; name=\"k\"\r\n\r\n1e-07\r\n\
             --{boundary}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Disposition: form-data; name=\"k\"\r\n\r\n-0.0\r\n\
             --{boundary}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Disposition: form-data; name=\"k\"\r\n\r\n1.0\r\n\
             --{boundary}--\r\n"
        );
        assert_eq!(body, expected);
    }

    #[test]
    fn multipart_file_descriptor_inside_a_list_is_a_repr_text_part() {
        // The oracle recognizes a file descriptor only at the top level:
        // inside a list it renders as the dict's Python repr.
        let (body, boundary) =
            encode_text(json!({"k": [{"b64_data": "UE5H", "filename": "x.png"}]}));
        let expected = format!(
            "--{boundary}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Disposition: form-data; name=\"k\"\r\n\r\n{{'b64_data': 'UE5H', 'filename': 'x.png'}}\r\n\
             --{boundary}--\r\n"
        );
        assert_eq!(body, expected);
    }

    #[test]
    fn multipart_file_parts_match_aiohttp_header_order_and_encoding() {
        // Content-Type before Content-Disposition (aiohttp's order), a
        // missing or empty filename defaults to the field key, and the
        // filename is percent-encoded with quote(val, safe="").
        let encoded = MultipartBodyEncoder
            .encode(&json!({
                "audio": {"b64_data": STANDARD.encode(b"RIFF....")},
                "image": {"b64_data": "iVBORw0KGgo=", "filename": "my file.wav", "content_type": "image/png"}
            }))
            .unwrap();
        // The body carries raw file bytes (not UTF-8), so compare as bytes.
        let body = &encoded.bytes[..];
        let boundary = encoded
            .content_type
            .strip_prefix("multipart/form-data; boundary=")
            .unwrap();
        let expected = format!(
            "--{boundary}\r\nContent-Type: application/octet-stream\r\nContent-Disposition: form-data; name=\"audio\"; filename=\"audio\"\r\n\r\nRIFF....\r\n\
             --{boundary}\r\nContent-Type: image/png\r\nContent-Disposition: form-data; name=\"image\"; filename=\"my%20file.wav\"\r\n\r\n"
        );
        assert!(
            body.starts_with(expected.as_bytes()),
            "body: {}",
            String::from_utf8_lossy(body)
        );
        let png: &[u8] = b"\x89PNG\r\n\x1a\n";
        assert!(body.windows(png.len()).any(|w| w == png));
        // Non-ASCII filenames percent-encode as UTF-8 bytes, uppercase hex.
        let (body, _) =
            encode_text(json!({"f": {"b64_data": STANDARD.encode(b"X"), "filename": "clé.wav"}}));
        assert!(body.contains("filename=\"cl%C3%A9.wav\""), "body: {body:?}");
    }

    #[test]
    fn multipart_empty_audio_part_keeps_the_oracle_filename_and_content_type() {
        // The audio-transcription oracle emits `audio.` / `audio/` for an empty
        // format and a zero-length part for an empty payload (the field values
        // are oracle-captured in the endpoints contract fixture). Both strings
        // are non-empty, so this encoder's oracle-measured rules use them
        // verbatim rather than defaulting them; the empty `b64_data` decodes to
        // zero bytes. The header order and quoted-string rendering are the
        // measured path, not a shape invented here.
        let encoded = MultipartBodyEncoder
            .encode(&json!({
                "file": {"b64_data": "", "filename": "audio.", "content_type": "audio/"}
            }))
            .unwrap();
        let body = String::from_utf8(encoded.bytes.to_vec()).unwrap();
        let boundary = encoded
            .content_type
            .strip_prefix("multipart/form-data; boundary=")
            .unwrap();
        let expected = format!(
            "--{boundary}\r\nContent-Type: audio/\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.\"\r\n\r\n\r\n\
             --{boundary}--\r\n"
        );
        assert_eq!(body, expected);
    }

    #[test]
    fn multipart_name_escaping_matches_aiohttp_quoted_string() {
        // QCONTENT-but-not-QDTEXT characters (space, tab, quote, backslash)
        // take a backslash; slash and colon pass through.
        let (body, _) = encode_text(json!({"a b": "x"}));
        assert!(body.contains("name=\"a\\ b\""), "body: {body:?}");
        let (body, _) = encode_text(json!({"a\tb": "x"}));
        assert!(body.contains("name=\"a\\\tb\""), "body: {body:?}");
        let (body, _) = encode_text(json!({"a\"b": "x"}));
        assert!(body.contains("name=\"a\\\"b\""), "body: {body:?}");
        let (body, _) = encode_text(json!({"a\\b": "x"}));
        assert!(body.contains("name=\"a\\\\b\""), "body: {body:?}");
        let (body, _) = encode_text(json!({"a/b:c": "x"}));
        assert!(body.contains("name=\"a/b:c\""), "body: {body:?}");
    }

    #[test]
    fn multipart_rejects_non_ascii_names_and_bad_input_closed() {
        // A non-ASCII name on a TEXT field crashes the oracle's request
        // write with a bare AssertionError (aiohttp's
        // `assert "name=" in ...` trips on the bare `name*=` fallback), so
        // no complete request is emitted (a good field placed before it is
        // streamed out first — a crash artifact, not a request shape);
        // natively it fails closed with a clean error before encoding.
        assert!(MultipartBodyEncoder.encode(&json!({"clé": "x"})).is_err());
        assert!(
            MultipartBodyEncoder
                .encode(&json!({"image": {"b64_data": "!!!"}}))
                .is_err()
        );
        assert!(
            MultipartBodyEncoder
                .encode(&json!({"bad\r\nname": "x"}))
                .is_err()
        );
    }

    /// A non-ASCII name on a FILE field takes the oracle's
    /// emitted RFC 5987 fallback — `name*=utf-8''<percent-encoded>` — which
    /// survives the oracle's write-path assert because the part's
    /// `filename="…"` parameter contains the `name=` substring (verified
    /// against a live aiohttp client: the request completes).
    #[test]
    fn multipart_file_field_non_ascii_name_uses_the_rfc5987_fallback() {
        let (body, boundary) = encode_text(json!({"clé": {"b64_data": STANDARD.encode(b"X")}}));
        let expected = format!(
            "--{boundary}\r\nContent-Type: application/octet-stream\r\nContent-Disposition: form-data; name*=utf-8''cl%C3%A9; filename=\"cl%C3%A9\"\r\n\r\nX\r\n\
             --{boundary}--\r\n"
        );
        assert_eq!(body, expected);
    }

    /// An empty list emits no parts and never touches the field
    /// name — even a name the oracle would reject is invisible under [].
    #[test]
    fn multipart_empty_list_skips_name_validation() {
        let (body, boundary) = encode_text(json!({"clé": [], "model": "m"}));
        let expected = format!(
            "--{boundary}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nm\r\n--{boundary}--\r\n"
        );
        assert_eq!(body, expected);
    }

    #[test]
    fn multipart_descriptor_fields_follow_the_oracles_falsy_and_type_rules() {
        // The oracle's `value.get(field) or <default>` +
        // add_field's isinstance check — a string is used (empty defaults),
        // a falsy non-string defaults, and a truthy non-string raises
        // TypeError (natively a clean error).
        let descriptor = json!({"b64_data": STANDARD.encode(b"X")});
        for value in [json!(null), json!(false), json!(0), json!([]), json!({})] {
            let mut with = descriptor.clone();
            with["filename"] = value.clone();
            let part = file_descriptor("audio", &with).unwrap().unwrap();
            assert_eq!(part.filename, "audio", "falsy {value} must default");
        }
        for value in [json!(true), json!(1), json!([1]), json!({"x": 1})] {
            let mut with = descriptor.clone();
            with["filename"] = value.clone();
            assert!(
                file_descriptor("audio", &with).is_err(),
                "truthy non-string {value} must error"
            );
        }
        let mut with = descriptor.clone();
        with["filename"] = json!("");
        assert_eq!(
            file_descriptor("audio", &with).unwrap().unwrap().filename,
            "audio",
            "an empty filename defaults to the key"
        );
        let mut with = descriptor;
        with["filename"] = json!("x.wav");
        assert_eq!(
            file_descriptor("audio", &with).unwrap().unwrap().filename,
            "x.wav"
        );
    }

    #[test]
    fn multipart_rejects_control_chars_in_filename_and_content_type() {
        // The oracle's _safe_header class — C0 except tab, plus
        // DEL — rejected on filename and content_type, not only CR/LF.
        assert!(
            MultipartBodyEncoder
                .encode(&json!({"f": {"b64_data": STANDARD.encode(b"X"), "filename": "a\u{1}b"}}))
                .is_err()
        );
        assert!(
            MultipartBodyEncoder
                .encode(
                    &json!({"f": {"b64_data": STANDARD.encode(b"X"), "content_type": "audio/wav\u{7f}"}})
                )
                .is_err()
        );
        // A tab is not in the oracle's forbidden class: it is allowed and
        // percent-encoded in the filename.
        let encoded = MultipartBodyEncoder
            .encode(&json!({"f": {"b64_data": STANDARD.encode(b"X"), "filename": "a\tb.wav"}}))
            .unwrap();
        let body = String::from_utf8(encoded.bytes.to_vec()).unwrap();
        assert!(body.contains("filename=\"a%09b.wav\""), "body: {body:?}");
    }
}
