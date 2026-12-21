// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request envelopes and prompt programs emitted into the same body sink.

use std::io::{self, Write};

use super::*;
use crate::segment_store::program::body::ContiguousBody;

/// Exact enclosing JSON body length for one bound program invocation.
pub fn program_body_len(
    plan: &BodyPlan,
    store: &dyn SegmentStore,
    prompt: &mut ProgramEmission<'_>,
    bindings: &RequestBindings,
) -> Result<usize> {
    let BodyPlan::Fields(fields) = plan else {
        return Err(SegmentError::ReservedField(
            "a whole-body plan has no reserved prompt field".into(),
        ));
    };
    if fields
        .fields()
        .iter()
        .filter(|(_, value)| matches!(value, FieldValue::Reserved))
        .count()
        != 1
    {
        return Err(SegmentError::ReservedField(
            "a program envelope must have exactly one reserved prompt field".into(),
        ));
    }
    program_envelope_len(fields.fields(), store, prompt.array_len()?, bindings)
}

/// Emit a compiled envelope and its prompt without any intermediate wire list.
/// Dispatch mutations must already be folded into the named-field plan.
pub fn emit_program_to_sink(
    plan: &BodyPlan,
    store: &dyn SegmentStore,
    prompt: &mut ProgramEmission<'_>,
    bindings: &RequestBindings,
    sink: &mut dyn BodySink,
) -> Result<()> {
    sink.body_len(program_body_len(plan, store, prompt, bindings)?);
    let BodyPlan::Fields(fields) = plan else {
        return Err(SegmentError::InvalidWire(
            "program body plan is not a field envelope".into(),
        ));
    };
    sink.inline(b"{");
    for (index, (name, value)) in fields.fields().iter().enumerate() {
        if index != 0 {
            sink.inline(b",");
        }
        write_json(sink, name)?;
        sink.inline(b":");
        match value {
            FieldValue::Literal(value) => {
                let wire = value.wire().ok_or_else(|| {
                    SegmentError::InvalidWire(
                        "program envelope literal has no compiled wire".into(),
                    )
                })?;
                sink.owned(wire);
            }
            FieldValue::Wire(wire) => sink.owned(wire),
            FieldValue::Segment(handle) => {
                let node = store.required_node(*handle)?;
                if !matches!(
                    node.kind(),
                    ContentKind::Message | ContentKind::Raw | ContentKind::TokenIds
                ) {
                    return Err(SegmentError::PayloadKind {
                        handle: *handle,
                        expected: "message-raw-or-token-ids",
                        actual: node.kind_name(),
                    });
                }
                sink.view(ByteView::new(store, *handle)?);
            }
            FieldValue::Segments(handles) => {
                sink.inline(b"[");
                for (index, handle) in handles.iter().enumerate() {
                    if index != 0 {
                        sink.inline(b",");
                    }
                    let node = store.required_node(*handle)?;
                    if node.kind() != ContentKind::Message {
                        return Err(SegmentError::PayloadKind {
                            handle: *handle,
                            expected: "message",
                            actual: node.kind_name(),
                        });
                    }
                    let view = ByteView::new(store, *handle)?;
                    validate_object_slice(view.bytes(store)?).map_err(|error| {
                        SegmentError::InvalidWire(format!("message at index {index}: {error}"))
                    })?;
                    sink.view(view);
                }
                sink.inline(b"]");
            }
            FieldValue::Wires(wires) => {
                sink.inline(b"[");
                for (index, wire) in wires.iter().enumerate() {
                    if index != 0 {
                        sink.inline(b",");
                    }
                    validate_object_slice(wire).map_err(|error| {
                        SegmentError::InvalidWire(format!("message at index {index}: {error}"))
                    })?;
                    sink.owned(wire);
                }
                sink.inline(b"]");
            }
            FieldValue::OutputTokenLimit => write_json(sink, &output_token_limit(bindings)?)?,
            FieldValue::Reserved => {
                sink.inline(b"[");
                prompt.emit(&mut ArraySink { sink, groups: 0 })?;
                sink.inline(b"]");
            }
        }
    }
    sink.inline(b"}");
    Ok(())
}

/// Materialize a complete bound request with one exact-capacity body allocation.
pub fn emit_program_contiguous(
    plan: &BodyPlan,
    store: &dyn SegmentStore,
    prompt: &mut ProgramEmission<'_>,
    bindings: &RequestBindings,
) -> Result<Bytes> {
    let len = program_body_len(plan, store, prompt, bindings)?;
    let mut sink = ContiguousBody::new(store, len);
    emit_program_to_sink(plan, store, prompt, bindings, &mut sink)?;
    sink.finish()
}

struct ArraySink<'a> {
    sink: &'a mut dyn BodySink,
    groups: usize,
}

impl BodySink for ArraySink<'_> {
    fn message(&mut self) {
        if self.groups != 0 {
            self.sink.inline(b",");
        }
        self.groups += 1;
    }
    fn view(&mut self, view: ByteView) {
        self.sink.view(view);
    }
    fn owned(&mut self, bytes: &Bytes) {
        self.sink.owned(bytes);
    }
    fn inline(&mut self, bytes: &[u8]) {
        self.sink.inline(bytes);
    }
}

fn write_json(sink: &mut dyn BodySink, value: &(impl serde::Serialize + ?Sized)) -> Result<()> {
    serde_json::to_writer(SinkWriter(sink), value)
        .map_err(|error| SegmentError::InvalidWire(error.to_string()))
}

struct SinkWriter<'a>(&'a mut dyn BodySink);
impl Write for SinkWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.inline(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
