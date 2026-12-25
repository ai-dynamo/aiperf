// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Zero-parse request-body and dynamic-splice materialization.
//!
//! Static messages are pre-serialized at composition time. The hot path clones
//! their ref-counted [`Bytes`] handles and concatenates them into a request body;
//! it never decodes and re-encodes those messages. Raw request bodies are returned
//! byte-identically when no override is present. With overrides, only the small
//! override tail is serialized and inserted immediately before the raw object's
//! closing brace, so authored bytes and key order remain untouched.

use bytes::{BufMut, Bytes, BytesMut};

use crate::model::exchange::endpoint::Handle;
use crate::segment_store::error::{SegmentError, SegmentResult as Result};
use crate::segment_store::segment::{ContentKind, SegmentStore};

const MESSAGE_HEAD: &[u8] = b"{\"messages\":[";

/// Per-dispatch top-level request fields spliced after the static message array.
///
/// Boundary-owned: defined in `crate::model::exchange::endpoint` because endpoint
/// formatters author the override tail across the plugin boundary.
pub(crate) use crate::model::exchange::endpoint::Overrides;

/// Build a body from static handles through the [`SegmentStore`] trait method.
pub fn build_body_from_handles<S: SegmentStore + ?Sized>(
    store: &S,
    handles: &[Handle],
    overrides: &Overrides,
) -> Result<Bytes> {
    if let [handle] = handles
        && store.required_node(*handle)?.kind() == ContentKind::Raw
    {
        return splice_raw_object(&store.shared(store.view(*handle)?)?, overrides);
    }

    let messages = handles
        .iter()
        .map(|handle| message_wire(store, *handle))
        .collect::<Result<Vec<_>>>()?;
    build_message_body_from_wires(&messages, overrides)
}

/// Resolve a stored segment to its raw message wire bytes.
///
/// Returns an error when the handle is unknown or its payload is not a
/// `Message` variant.
pub fn message_wire<S: SegmentStore + ?Sized>(store: &S, handle: Handle) -> Result<Bytes> {
    let node = store.required_node(handle)?;
    if node.kind() != ContentKind::Message {
        return Err(SegmentError::PayloadKind {
            handle,
            expected: "message",
            actual: node.kind_name(),
        });
    }
    store.shared(store.view(handle)?)
}

/// Build a request body from already-serialized message objects.
///
/// This is the graph sink fast path: materialization clones static/dynamic
/// message slices, then the sink adds its model/stream/token overrides without
/// decoding any message.
pub fn build_message_body_from_wires(messages: &[Bytes], overrides: &Overrides) -> Result<Bytes> {
    let override_inner = overrides
        .inner_bytes()
        .map_err(|e| SegmentError::InvalidWire(e.to_string()))?;
    Ok(build_message_body_from_wire_parts(
        messages,
        &override_inner,
    ))
}

/// Assemble a request body from message wires plus a **pre-serialized** override
/// tail — the override object's inner bytes with the enclosing braces stripped
/// (see [`Overrides::inner_bytes`]). Byte-identical to
/// [`build_message_body_from_wires`] for the same inputs.
///
/// This is the hottest allocation on the graph dispatch path, so the override
/// tail is serialized once by the caller (per distinct value) and reused here
/// rather than re-serialized per request. There is **no validation on this
/// path**: static message wires are produced by the dataset composer
/// serializing parsed messages, and dynamic splices are replies serialized from
/// a typed value, so every wire reaching here is a well-formed JSON object by
/// construction. Re-scanning each slice per dispatch would be pure overhead.
pub fn build_message_body_from_wire_parts(messages: &[Bytes], override_inner: &[u8]) -> Bytes {
    let message_bytes = messages.iter().map(Bytes::len).sum::<usize>();
    let commas = messages.len().saturating_sub(1);
    let tail = if override_inner.is_empty() { 2 } else { 3 };
    let mut body = BytesMut::with_capacity(
        MESSAGE_HEAD.len() + message_bytes + commas + tail + override_inner.len(),
    );
    body.put_slice(MESSAGE_HEAD);
    for (index, message) in messages.iter().enumerate() {
        if index > 0 {
            body.put_u8(b',');
        }
        body.put_slice(message);
    }
    body.put_u8(b']');
    if !override_inner.is_empty() {
        body.put_u8(b',');
        body.put_slice(override_inner);
    }
    body.put_u8(b'}');
    body.freeze()
}

pub(crate) fn splice_raw_object(wire: &Bytes, overrides: &Overrides) -> Result<Bytes> {
    validate_object_slice(wire).map_err(SegmentError::InvalidWire)?;
    if overrides.is_empty() {
        return Ok(wire.clone());
    }
    let override_inner = overrides
        .inner_bytes()
        .map_err(|e| SegmentError::InvalidWire(e.to_string()))?;
    let (Some(first), Some(last)) = (
        wire.iter().position(|byte| !byte.is_ascii_whitespace()),
        wire.iter().rposition(|byte| !byte.is_ascii_whitespace()),
    ) else {
        return Err(SegmentError::InvalidWire("empty object wire".into()));
    };
    let has_existing_fields = wire[first + 1..last]
        .iter()
        .any(|byte| !byte.is_ascii_whitespace());
    let mut body = BytesMut::with_capacity(wire.len() + override_inner.len() + 1);
    body.put_slice(&wire[..last]);
    if has_existing_fields {
        body.put_u8(b',');
    }
    body.put_slice(&override_inner);
    body.put_slice(&wire[last..]);
    Ok(body.freeze())
}

pub(crate) fn validate_object_slice(wire: &[u8]) -> std::result::Result<(), String> {
    let Some(first) = wire.iter().find(|byte| !byte.is_ascii_whitespace()) else {
        return Err("empty byte slice".into());
    };
    let Some(last) = wire.iter().rfind(|byte| !byte.is_ascii_whitespace()) else {
        return Err("empty byte slice".into());
    };
    if *first != b'{' || *last != b'}' {
        return Err("expected a top-level JSON object".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::segment_store::layered::LayeredSegmentBuilder;
    use serde_json::Value;

    use crate::segment_store::program::body::ContiguousBody;
    use crate::segment_store::program::{
        BodySink, ByteView, ProgramBuilder, PromptCounts, PromptItem, SpliceKey, SpliceSource,
    };

    struct Splices(Vec<Bytes>);

    impl SpliceSource for Splices {
        fn wires(&self, key: SpliceKey) -> &[Bytes] {
            if key == SpliceKey(0) { &self.0 } else { &[] }
        }
        fn counts(&self, _: SpliceKey) -> PromptCounts {
            PromptCounts::default()
        }
        fn hole_values(&self, _: SpliceKey) -> &[Bytes] {
            &[]
        }
    }

    #[test]
    fn static_body_is_exact_concat_with_override_tail() {
        let mut pool = LayeredSegmentBuilder::new();
        let system = pool
            .intern_message(
                "system",
                Bytes::from_static(br#"{"role":"system","content":"S"}"#),
                vec![1_u32].into_boxed_slice(),
            )
            .unwrap();
        let user = pool
            .intern_message(
                "user",
                Bytes::from_static(br#"{"content":"hi","role":"user","x":1}"#),
                vec![2_u32].into_boxed_slice(),
            )
            .unwrap();
        let mut overrides = Overrides::new();
        overrides.set_model("m");
        overrides.set_stream(true);

        let pool = pool.freeze().unwrap();
        let body = pool.build_body(&[system, user], &overrides).unwrap();
        assert_eq!(
            body,
            Bytes::from_static(
                br#"{"messages":[{"role":"system","content":"S"},{"content":"hi","role":"user","x":1}],"model":"m","stream":true}"#
            )
        );
    }

    #[test]
    fn raw_body_is_byte_identical_without_overrides_and_tail_spliced_with_them() {
        let mut pool = LayeredSegmentBuilder::new();
        let authored = Bytes::from_static(b" \t{\"z\":1, \"messages\":[]}\n");
        let raw = pool.intern_raw(authored.clone()).unwrap();
        let pool = pool.freeze().unwrap();
        assert_eq!(
            pool.build_body(&[raw], &Overrides::new()).unwrap(),
            authored
        );

        let mut overrides = Overrides::new();
        overrides.set_model("new");
        let body = pool.build_body(&[raw], &overrides).unwrap();
        assert_eq!(
            body,
            Bytes::from_static(b" \t{\"z\":1, \"messages\":[],\"model\":\"new\"}\n")
        );
    }

    #[test]
    fn raw_override_uses_last_key_semantics_without_rewriting_authored_bytes() {
        let mut pool = LayeredSegmentBuilder::new();
        let raw = pool
            .intern_raw(Bytes::from_static(br#"{"model":"old","x":1}"#))
            .unwrap();
        let pool = pool.freeze().unwrap();
        let mut overrides = Overrides::new();
        overrides.set_model("new");
        let body = pool.build_body(&[raw], &overrides).unwrap();
        assert_eq!(
            body,
            Bytes::from_static(br#"{"model":"old","x":1,"model":"new"}"#)
        );
        let decoded: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(decoded["model"], "new");
    }

    #[test]
    fn dynamic_splice_interleaves_preencoded_messages() {
        let mut pool = LayeredSegmentBuilder::new();
        let first = pool
            .intern_message(
                "user",
                Bytes::from_static(br#"{"role":"user","content":"one"}"#),
                vec![1_u32].into_boxed_slice(),
            )
            .unwrap();
        let second = pool
            .intern_message(
                "user",
                Bytes::from_static(br#"{"role":"user","content":"two"}"#),
                vec![2_u32].into_boxed_slice(),
            )
            .unwrap();
        let mut builder = ProgramBuilder::default();
        let program = builder
            .node(
                None,
                &[
                    PromptItem::Seg(ByteView::new(&pool, first).unwrap()),
                    PromptItem::Splice(SpliceKey(0)),
                    PromptItem::Seg(ByteView::new(&pool, second).unwrap()),
                ],
                2,
                0,
                &pool,
            )
            .unwrap();
        let arena = builder.finish();
        let splices = Splices(vec![Bytes::from_static(
            br#"{"role":"assistant","content":"answer"}"#,
        )]);
        let exact_len = MESSAGE_HEAD.len()
            + arena.node(program).unwrap().counts.bytes as usize
            + splices.0[0].len()
            + 2
            + 2;
        let mut sink = ContiguousBody::new(&pool, exact_len);
        sink.inline(MESSAGE_HEAD);
        arena
            .cursor()
            .evaluate(&arena, program, &splices, &mut sink)
            .unwrap();
        sink.inline(b"]}");
        let body = sink.finish().unwrap();
        assert_eq!(
            body,
            Bytes::from_static(
                br#"{"messages":[{"role":"user","content":"one"},{"role":"assistant","content":"answer"},{"role":"user","content":"two"}]}"#
            )
        );
    }
}
