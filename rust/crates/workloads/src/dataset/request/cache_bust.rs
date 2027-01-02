// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Source-shaped marker insertion over one resolved, effective request history.

use aiperf_core::endpoints::models::{Media, Turn as EndpointTurn};
use aiperf_core::model::exchange::cache_bust::CacheBustMarker;
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::segment_store::body_plan::{BodyPlan, FieldValue};
use aiperf_core::segment_store::segment::SegmentStore;
use serde_json::{Value, json};

use crate::dataset::error::{DatasetError, Result};

/// Append the trajectory digest to every authored media UUID in the effective
/// request history. Raw payloads are not message turns and never reach here.
pub fn suffix_media_uuids(turns: &mut [EndpointTurn], digest: &str) -> Result<()> {
    if digest.is_empty() {
        return Ok(());
    }
    let suffix = format!("-{digest}");
    for turn in turns {
        let mut raw_changed = false;
        if let Some(messages) = &mut turn.raw_messages {
            for message in messages {
                raw_changed |= suffix_message_uuids(message, &suffix);
            }
        }
        for media in &mut turn.images {
            for uuid in &mut media.uuids {
                if !uuid.ends_with(&suffix) {
                    uuid.push_str(&suffix);
                }
            }
        }
        if raw_changed {
            turn.lowered = None;
        } else if let Some(wires) = &mut turn.lowered {
            for wire in wires.iter_mut() {
                let mut value: Value = serde_json::from_slice(wire)?;
                if suffix_message_uuids(&mut value, &suffix) {
                    *wire = serde_json::to_vec(&value)?.into();
                }
            }
        }
    }
    Ok(())
}

fn suffix_message_uuids(value: &mut Value, suffix: &str) -> bool {
    match value {
        Value::Object(message) => match message.get_mut("content") {
            Some(Value::Array(parts)) => suffix_content_part_uuids(parts, suffix),
            _ => false,
        },
        Value::Array(messages) => {
            let mut changed = false;
            for message in messages {
                changed |= suffix_message_uuids(message, suffix);
            }
            changed
        }
        _ => false,
    }
}

fn suffix_content_part_uuids(parts: &mut [Value], suffix: &str) -> bool {
    let mut changed = false;
    for part in parts {
        let Some(uuid_value) = part.get_mut("uuid") else {
            continue;
        };
        let Some(uuid) = uuid_value.as_str() else {
            continue;
        };
        if uuid.is_empty() || uuid.ends_with(suffix) {
            continue;
        }
        let mut suffixed = String::with_capacity(uuid.len() + suffix.len());
        suffixed.push_str(uuid);
        suffixed.push_str(suffix);
        *uuid_value = Value::String(suffixed);
        changed = true;
    }
    changed
}

/// Suffix media UUIDs inside an already compiled request body while retaining
/// its marker and all unrelated fields. Raw whole-body payloads stay unchanged.
pub fn suffix_body_plan_media_uuids(
    plan: &mut BodyPlan,
    store: &dyn SegmentStore,
    digest: &str,
) -> Result<()> {
    if digest.is_empty() {
        return Ok(());
    }
    let suffix = format!("-{digest}");
    match plan {
        BodyPlan::Fields(program) => {
            for (name, value) in program.fields_mut() {
                if name.as_ref() != "messages" {
                    continue;
                }
                match value {
                    FieldValue::Literal(literal) => {
                        let mut content = literal.value().clone();
                        if suffix_message_uuids(&mut content, &suffix) {
                            *literal =
                                aiperf_core::model::exchange::transport::LiteralValue::new(content);
                        }
                    }
                    FieldValue::Segment(handle) => {
                        let bytes = store.shared(store.view(*handle)?)?;
                        let mut content: Value = serde_json::from_slice(&bytes)?;
                        if suffix_message_uuids(&mut content, &suffix) {
                            *value = FieldValue::Wire(serde_json::to_vec(&content)?.into());
                        }
                    }
                    FieldValue::Segments(handles) => {
                        let mut wires = smallvec::SmallVec::new();
                        for handle in handles {
                            let bytes = store.shared(store.view(*handle)?)?;
                            let mut content: Value = serde_json::from_slice(&bytes)?;
                            if suffix_message_uuids(&mut content, &suffix) {
                                wires.push(serde_json::to_vec(&content)?.into());
                            } else {
                                wires.push(bytes);
                            }
                        }
                        *value = FieldValue::Wires(wires);
                    }
                    FieldValue::Wires(wires) => {
                        for wire in wires {
                            let mut content: Value = serde_json::from_slice(wire)?;
                            if suffix_message_uuids(&mut content, &suffix) {
                                *wire = serde_json::to_vec(&content)?.into();
                            }
                        }
                    }
                    FieldValue::Wire(wire) => {
                        let mut content: Value = serde_json::from_slice(wire)?;
                        if suffix_message_uuids(&mut content, &suffix) {
                            *wire = serde_json::to_vec(&content)?.into();
                        }
                    }
                    FieldValue::Reserved | FieldValue::OutputTokenLimit => {}
                }
            }
        }
        BodyPlan::Prebuilt(bytes) => {
            let mut content: Value = serde_json::from_slice(bytes)?;
            if let Some(messages) = content.get_mut("messages")
                && suffix_message_uuids(messages, &suffix)
            {
                *bytes = serde_json::to_vec(&content)?.into();
            }
        }
        BodyPlan::Raw(_) => {}
    }
    Ok(())
}

/// Suffix media UUIDs in a serialized chat body, returning whether any value changed.
pub fn suffix_json_body_media_uuids(value: &mut Value, digest: &str) -> bool {
    if digest.is_empty() {
        return false;
    }
    let suffix = format!("-{digest}");
    value
        .get_mut("messages")
        .is_some_and(|messages| suffix_message_uuids(messages, &suffix))
}

pub(super) fn apply(
    turns: &mut [EndpointTurn],
    system: &mut Option<String>,
    marker: &CacheBustMarker,
    phase: CreditPhase,
) -> Result<()> {
    let Some(text) = marker.text_for_phase(phase).filter(|text| !text.is_empty()) else {
        return Ok(());
    };
    let prefix = !matches!(
        marker.target,
        CacheBustTarget::SystemSuffix | CacheBustTarget::FirstTurnSuffix
    );
    if !marker.target.marks_first_user_turn() {
        // Resolve the system field the way the endpoint does, so the marker
        // lands on the bytes that actually ship. A prefix marker must land on
        // the leading system bytes, which is the conversation-level
        // `system_message` when present (Anthropic renders it as block 0 ahead
        // of `raw_system`; Chat merges it into the front of a leading system
        // message). A suffix marker must land on the trailing system bytes,
        // which is the last `raw_system` block when present and otherwise
        // `system_message`.
        let has_raw_system = turns.iter().any(|turn| turn.raw_system.is_some());
        if let Some(system) = system
            && (prefix || !has_raw_system)
        {
            insert_text(system, text, prefix);
            return Ok(());
        }
        if let Some(turn) = turns
            .iter_mut()
            .rev()
            .find(|turn| turn.raw_system.is_some())
        {
            if let Some(blocks) = &mut turn.raw_system {
                insert_part(blocks, text, prefix);
            }
            return Ok(());
        }
        for turn in turns.iter_mut() {
            if turn
                .raw_messages
                .as_ref()
                .and_then(|messages| messages.first())
                .and_then(|message| message.get("role"))
                .and_then(Value::as_str)
                == Some("system")
            {
                if let Some(message) = turn
                    .raw_messages
                    .as_mut()
                    .and_then(|messages| messages.first_mut())
                {
                    insert_message(message, text, prefix);
                }
                turn.lowered = None;
                return Ok(());
            }
            if !turn.lowered_from_text
                && let Some(wires) = &mut turn.lowered
                && lowered_has_role(wires, "system", true)?
            {
                insert_lowered(wires, text, prefix, false, "system", true)?;
                return Ok(());
            }
        }
    }
    let mut empty = None;
    let mut selected = None;
    for (index, turn) in turns.iter().enumerate() {
        if let Some(messages) = turn
            .raw_messages
            .as_ref()
            .filter(|messages| !messages.is_empty())
        {
            if messages
                .iter()
                .any(|message| message.get("role").and_then(Value::as_str) == Some("user"))
            {
                selected = Some(index);
                break;
            }
        } else if !turn.texts.is_empty()
            || match &turn.lowered {
                Some(wires) => {
                    (turn.lowered_from_text && !wires.is_empty())
                        || lowered_has_role(wires, "user", false)?
                }
                None => false,
            }
        {
            selected = Some(index);
            break;
        } else if empty.is_none() && turn.lowered.as_ref().is_none_or(|wires| wires.is_empty()) {
            empty = Some(index);
        }
    }
    let Some(turn) = selected.or(empty).and_then(|index| turns.get_mut(index)) else {
        return Ok(());
    };
    if turn.raw_messages.is_none()
        && turn.texts.is_empty()
        && let Some(wires) = &mut turn.lowered
    {
        insert_lowered(wires, text, prefix, turn.lowered_from_text, "user", false)?;
        return Ok(());
    }
    if let Some(messages) = turn
        .raw_messages
        .as_mut()
        .filter(|messages| !messages.is_empty())
    {
        if let Some(message) = messages
            .iter_mut()
            .find(|message| message.get("role").and_then(Value::as_str) == Some("user"))
        {
            insert_message(message, text, prefix);
        }
    } else {
        turn.raw_messages = None;
        if turn.texts.is_empty() {
            turn.texts.push(Media::new(vec![text.to_owned()]));
        } else if turn.texts[0].contents.is_empty() {
            turn.texts[0].contents.push(text.to_owned());
        } else {
            insert_text(&mut turn.texts[0].contents[0], text, prefix);
        }
    }
    turn.lowered = None;
    Ok(())
}

fn lowered_has_role(wires: &[bytes::Bytes], role: &str, leading: bool) -> Result<bool> {
    for wire in wires.iter().take(if leading { 1 } else { wires.len() }) {
        let value: Value = serde_json::from_slice(wire)?;
        if has_role(&value, role, leading) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn has_role(value: &Value, role: &str, leading: bool) -> bool {
    match value {
        Value::Object(message) => message.get("role").and_then(Value::as_str) == Some(role),
        Value::Array(messages) => messages
            .iter()
            .take(if leading { 1 } else { messages.len() })
            .any(|message| has_role(message, role, leading)),
        _ => false,
    }
}

fn insert_lowered(
    wires: &mut [bytes::Bytes],
    marker: &str,
    prefix: bool,
    structured: bool,
    role: &str,
    leading: bool,
) -> Result<()> {
    let len = if leading {
        wires.len().min(1)
    } else {
        wires.len()
    };
    for wire in wires.iter_mut().take(len) {
        let mut message: Value = serde_json::from_slice(wire)?;
        let patched = if structured {
            insert_structured_wire(&mut message, marker, prefix)
        } else {
            insert_raw_wire(&mut message, marker, prefix, role, leading)
        };
        if patched {
            *wire = serde_json::to_vec(&message)?.into();
            return Ok(());
        }
    }
    Err(DatasetError::Validation(
        "lowered text has no marker carrier".into(),
    ))
}

fn insert_raw_wire(
    value: &mut Value,
    marker: &str,
    prefix: bool,
    role: &str,
    leading: bool,
) -> bool {
    match value {
        Value::Object(message) if message.get("role").and_then(Value::as_str) == Some(role) => {
            insert_message(value, marker, prefix);
            true
        }
        Value::Array(messages) => {
            let len = if leading {
                messages.len().min(1)
            } else {
                messages.len()
            };
            messages
                .iter_mut()
                .take(len)
                .any(|message| insert_raw_wire(message, marker, prefix, role, leading))
        }
        _ => false,
    }
}

fn insert_structured_wire(value: &mut Value, marker: &str, prefix: bool) -> bool {
    match value {
        Value::String(content) => {
            insert_text(content, marker, prefix);
            true
        }
        Value::Object(message) => {
            if let Some(Value::String(content)) = message.get_mut("content") {
                insert_text(content, marker, prefix);
                return true;
            }
            if let Some(Value::Array(parts)) = message.get_mut("content") {
                if let Some(text) = parts
                    .iter_mut()
                    .find_map(|part| match part.get_mut("text") {
                        Some(Value::String(text)) => Some(text),
                        _ => None,
                    })
                {
                    insert_text(text, marker, prefix);
                } else {
                    let kind = if parts.iter().any(|part| {
                        part.get("type")
                            .and_then(Value::as_str)
                            .is_some_and(|kind| kind.starts_with("input_"))
                    }) {
                        "input_text"
                    } else {
                        "text"
                    };
                    parts.insert(0, json!({"type":kind,"text":marker}));
                }
                return true;
            }
            if let Some(Value::String(text)) = message.get_mut("text") {
                insert_text(text, marker, prefix);
                return true;
            }
            false
        }
        Value::Array(messages) => messages
            .iter_mut()
            .any(|message| insert_structured_wire(message, marker, prefix)),
        _ => false,
    }
}

fn insert_text(content: &mut String, marker: &str, prefix: bool) {
    if (prefix && content.starts_with(marker)) || (!prefix && content.ends_with(marker)) {
        return;
    }
    if prefix {
        content.insert_str(0, marker);
    } else {
        content.push_str(marker);
    }
}

fn insert_part(parts: &mut Vec<Value>, marker: &str, prefix: bool) {
    let part = json!({"type": "text", "text": marker.trim()});
    let edge = if prefix { parts.first() } else { parts.last() };
    if edge == Some(&part) {
        return;
    }
    if prefix {
        parts.insert(0, part);
    } else {
        parts.push(part);
    }
}

/// Insert `marker` into one message's content at `edge`, as a recorded
/// window's intrinsic message patch does: string content gains the text, and a
/// parts array gains a separate ASCII-trimmed text part. Already-marked
/// content and non-text content stay unchanged.
pub fn mark_message(
    message: &mut Value,
    marker: &str,
    edge: crate::dataset::program_bindings::TextEdge,
) {
    insert_message(
        message,
        marker,
        edge == crate::dataset::program_bindings::TextEdge::Prefix,
    );
}

fn insert_message(message: &mut Value, marker: &str, prefix: bool) {
    let Some(message) = message.as_object_mut() else {
        return;
    };
    let content = message
        .entry("content")
        .or_insert_with(|| Value::String(String::new()));
    match content {
        Value::String(content) => insert_text(content, marker, prefix),
        Value::Array(parts) => insert_part(parts, marker, prefix),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn marker(target: CacheBustTarget) -> CacheBustMarker {
        CacheBustMarker {
            target,
            text: aiperf_core::model::exchange::cache_bust::build_cache_bust_marker(
                "cache-probe",
                0,
                0,
                "c0",
                target,
            )
            .unwrap()
            .into(),
        }
    }

    #[test]
    fn media_uuid_suffixing_covers_raw_parts_images_and_lowered_messages_idempotently() {
        let original = json!({"role":"user","content":[
            {"type":"text","text":"look"},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="},"uuid":"1111"},
            {"type":"video_url","video_url":{"url":"data:video/mp4;base64,AA=="},"uuid":""},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,BB=="}}
        ]});
        let mut image = Media::new(vec!["data:image/png;base64,AA==".into()]);
        image.uuids = vec!["2222".into()];
        let mut turns = vec![EndpointTurn {
            raw_messages: Some(vec![original.clone()]),
            images: vec![image],
            ..Default::default()
        }];
        suffix_media_uuids(&mut turns, "abc123def456").unwrap();
        suffix_media_uuids(&mut turns, "abc123def456").unwrap();
        assert_eq!(
            turns[0].raw_messages.as_ref().unwrap()[0]["content"][1]["uuid"],
            "1111-abc123def456"
        );
        assert_eq!(
            turns[0].raw_messages.as_ref().unwrap()[0]["content"][2]["uuid"],
            ""
        );
        assert!(
            turns[0].raw_messages.as_ref().unwrap()[0]["content"][3]
                .get("uuid")
                .is_none()
        );
        assert_eq!(turns[0].images[0].uuids, ["2222-abc123def456"]);
        assert_eq!(original["content"][1]["uuid"], "1111");

        let lowered = serde_json::to_vec(&original).unwrap();
        let mut lowered_turns = vec![EndpointTurn {
            lowered: Some(smallvec::smallvec![lowered.into()]),
            lowered_from_text: false,
            ..Default::default()
        }];
        suffix_media_uuids(&mut lowered_turns, "abc123def456").unwrap();
        suffix_media_uuids(&mut lowered_turns, "abc123def456").unwrap();
        let emitted: Value =
            serde_json::from_slice(&lowered_turns[0].lowered.as_ref().unwrap()[0]).unwrap();
        assert_eq!(emitted["content"][1]["uuid"], "1111-abc123def456");
    }

    #[test]
    fn string_content_is_never_rewritten_even_when_it_looks_like_media_parts() {
        let original = vec![
            json!({"role":"user","content":"{\"uuid\":\"media\"}"}),
            json!({"role":"user","content":"[rid:abc123]\n\n[{\"type\":\"image_url\",\"uuid\":\"prefix-media\"}]"}),
            json!({"role":"user","content":"[{\"type\":\"image_url\",\"uuid\":\"suffix-media\"}]\n\n[rid:abc123]"}),
            json!({"role":"user","content":"[{\"type\":\"image_url\",\"uuid\":\"unmarked-media\"}]"}),
            json!({"role":"user","content":"[rid:abc123]\n\n[\"{\\\"uuid\\\":\\\"media\\\"}\"]"}),
            json!({"role":"user","content":"[warmup]\n\n[{\"type\":\"image_url\",\"uuid\":\"media\"}]"}),
        ];
        let mut turns = vec![EndpointTurn {
            raw_messages: Some(original.clone()),
            ..Default::default()
        }];
        suffix_media_uuids(&mut turns, "abc123").unwrap();
        suffix_media_uuids(&mut turns, "abc123").unwrap();
        assert_eq!(turns[0].raw_messages.as_ref().unwrap(), &original);
    }

    #[test]
    fn typed_and_lowered_media_are_suffixed_without_adding_content() {
        let mut image = Media::new(vec!["data:image/png;base64,AA==".into()]);
        image.uuids = vec!["shared-media".into()];
        let mut turns = vec![EndpointTurn {
            lowered: Some(smallvec::smallvec![
                serde_json::to_vec(&json!({"role":"user","content":[
                    {"type":"text","text":"[rid:abc123]\n\n"},
                    {"type":"image_url","uuid":"shared-media"}
                ]}))
                .unwrap()
                .into()
            ]),
            images: vec![image],
            ..Default::default()
        }];
        suffix_media_uuids(&mut turns, "abc123").unwrap();
        suffix_media_uuids(&mut turns, "abc123").unwrap();
        let lowered = turns[0].lowered.as_ref().unwrap();
        assert_eq!(lowered.len(), 1);
        let emitted: Value = serde_json::from_slice(&lowered[0]).unwrap();
        let parts = emitted["content"].as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["text"], "[rid:abc123]\n\n");
        assert_eq!(parts[1]["uuid"], "shared-media-abc123");
        assert!(turns[0].raw_messages.is_none());
        assert_eq!(turns[0].images[0].uuids, ["shared-media-abc123"]);
    }

    #[test]
    fn structured_strings_and_raw_parts_preserve_distinct_oracle_edges() {
        for target in [
            CacheBustTarget::FirstTurnPrefix,
            CacheBustTarget::FirstTurnSuffix,
        ] {
            let marker = marker(target);
            let prefix = target == CacheBustTarget::FirstTurnPrefix;
            let original =
                json!({"type":"text","text":"hello","cache_control":{"type":"ephemeral"}});
            let mut turns = vec![EndpointTurn {
                raw_messages: Some(vec![json!({"role":"user","content":[original.clone()]})]),
                ..Default::default()
            }];
            apply(&mut turns, &mut None, &marker, CreditPhase::Profiling).unwrap();
            apply(&mut turns, &mut None, &marker, CreditPhase::Profiling).unwrap();
            let parts = turns[0].raw_messages.as_ref().unwrap()[0]["content"]
                .as_array()
                .unwrap();
            assert_eq!(parts.len(), 2);
            assert_eq!(parts[usize::from(prefix)], original);
            assert_eq!(
                parts[usize::from(!prefix)],
                json!({"type":"text","text":marker.text.trim()})
            );
            let mut structured = vec![EndpointTurn {
                texts: vec![Media::new(vec!["hello".into(), "untouched".into()])],
                ..Default::default()
            }];
            apply(&mut structured, &mut None, &marker, CreditPhase::Profiling).unwrap();
            apply(&mut structured, &mut None, &marker, CreditPhase::Profiling).unwrap();
            assert_eq!(
                structured[0].texts[0].contents,
                [
                    if prefix {
                        format!("{}hello", marker.text)
                    } else {
                        format!("hello{}", marker.text)
                    },
                    "untouched".into()
                ]
            );
        }
    }

    #[test]
    fn system_prefix_marks_host_message_ahead_of_raw_blocks() {
        let marker = marker(CacheBustTarget::SystemPrefix);
        let block = json!({"type":"text","text":"new system","cache_control":{"type":"ephemeral"}});
        let mut turns = vec![
            EndpointTurn {
                raw_system: Some(vec![json!({"type":"text","text":"old"})]),
                ..Default::default()
            },
            EndpointTurn {
                raw_system: Some(vec![block.clone()]),
                ..Default::default()
            },
        ];
        let mut host = Some("host".into());
        apply(&mut turns, &mut host, &marker, CreditPhase::Profiling).unwrap();
        // `system_message` is block 0 on the wire, so the prefix marker must
        // land there and leave the authored blocks untouched.
        assert_eq!(
            host.as_deref(),
            Some(format!("{}host", marker.text).as_str())
        );
        assert_eq!(turns[1].raw_system.as_ref().unwrap(), &vec![block.clone()]);
        assert_eq!(turns[0].raw_system.as_ref().unwrap().len(), 1);
        // Without a host message the latest raw_system block is the leading
        // system bytes.
        let mut host = None;
        apply(&mut turns, &mut host, &marker, CreditPhase::Profiling).unwrap();
        assert_eq!(
            turns[1].raw_system.as_ref().unwrap(),
            &vec![json!({"type":"text","text":marker.text.trim()}), block]
        );
        assert_eq!(turns[0].raw_system.as_ref().unwrap().len(), 1);
    }

    #[test]
    fn system_suffix_marks_last_raw_block_and_falls_back_to_host() {
        let marker = marker(CacheBustTarget::SystemSuffix);
        let block = json!({"type":"text","text":"new system","cache_control":{"type":"ephemeral"}});
        let mut turns = vec![
            EndpointTurn {
                raw_system: Some(vec![json!({"type":"text","text":"old"})]),
                ..Default::default()
            },
            EndpointTurn {
                raw_system: Some(vec![block.clone()]),
                ..Default::default()
            },
        ];
        let mut host = Some("host".into());
        apply(&mut turns, &mut host, &marker, CreditPhase::Profiling).unwrap();
        // The trailing system bytes are the last raw_system block, so the
        // suffix marker goes there and the host message is left unchanged.
        assert_eq!(host.as_deref(), Some("host"));
        assert_eq!(
            turns[1].raw_system.as_ref().unwrap(),
            &vec![block, json!({"type":"text","text":marker.text.trim()})]
        );
        assert_eq!(turns[0].raw_system.as_ref().unwrap().len(), 1);
        // With no raw_system the host message is the trailing system bytes.
        let mut no_raw = vec![EndpointTurn::default()];
        let mut host = Some("host".into());
        apply(&mut no_raw, &mut host, &marker, CreditPhase::Profiling).unwrap();
        assert_eq!(
            host.as_deref(),
            Some(format!("host{}", marker.text).as_str())
        );
    }

    #[test]
    fn system_prefix_marks_leading_raw_system_message_without_host_or_raw_blocks() {
        let marker = marker(CacheBustTarget::SystemPrefix);
        let mut turns = vec![EndpointTurn {
            raw_messages: Some(vec![
                json!({"role":"system","content":"raw"}),
                json!({"role":"user","content":"user"}),
            ]),
            ..Default::default()
        }];
        let mut host = None;
        apply(&mut turns, &mut host, &marker, CreditPhase::Profiling).unwrap();
        assert_eq!(
            turns[0].raw_messages.as_ref().unwrap()[0]["content"],
            format!("{}raw", marker.text)
        );
    }

    #[test]
    fn no_system_falls_back_to_first_user_and_empty_synthetic_turn_is_seeded() {
        let marker = marker(CacheBustTarget::SystemSuffix);
        let mut turns = vec![
            EndpointTurn {
                raw_messages: Some(vec![json!({"role":"assistant","content":"seed"})]),
                ..Default::default()
            },
            EndpointTurn {
                raw_messages: Some(vec![json!({"role":"user","content":"chosen"})]),
                ..Default::default()
            },
        ];
        apply(&mut turns, &mut None, &marker, CreditPhase::Profiling).unwrap();
        assert_eq!(
            turns[0].raw_messages.as_ref().unwrap()[0]["content"],
            "seed"
        );
        assert_eq!(
            turns[1].raw_messages.as_ref().unwrap()[0]["content"],
            format!("chosen{}", marker.text)
        );
        let mut turns = vec![EndpointTurn::default()];
        apply(&mut turns, &mut None, &marker, CreditPhase::Profiling).unwrap();
        assert_eq!(turns[0].texts[0].contents, [marker.text.as_ref()]);
    }

    #[test]
    fn lowered_structured_text_keeps_original_prompt_and_neighboring_parts() {
        for target in [
            CacheBustTarget::FirstTurnPrefix,
            CacheBustTarget::FirstTurnSuffix,
        ] {
            let marker = marker(target);
            for content in [
                json!("original prompt"),
                json!([
                    {"type":"text","text":"original prompt","cache_control":{"type":"ephemeral"}},
                    {"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}
                ]),
            ] {
                let original = json!({"role":"user","content":content});
                let mut turns = vec![EndpointTurn {
                    lowered: Some(smallvec::smallvec![
                        serde_json::to_vec(&original).unwrap().into()
                    ]),
                    lowered_from_text: true,
                    ..Default::default()
                }];
                apply(&mut turns, &mut None, &marker, CreditPhase::Profiling).unwrap();
                apply(&mut turns, &mut None, &marker, CreditPhase::Profiling).unwrap();
                let emitted: Value =
                    serde_json::from_slice(&turns[0].lowered.as_ref().unwrap()[0]).unwrap();
                let expected = if target == CacheBustTarget::FirstTurnPrefix {
                    format!("{}original prompt", marker.text)
                } else {
                    format!("original prompt{}", marker.text)
                };
                if original["content"].is_string() {
                    assert_eq!(emitted["content"], expected);
                } else {
                    assert_eq!(emitted["content"][0]["text"], expected);
                    assert_eq!(
                        emitted["content"][0]["cache_control"],
                        original["content"][0]["cache_control"]
                    );
                    assert_eq!(emitted["content"][1], original["content"][1]);
                    assert_eq!(emitted["content"].as_array().unwrap().len(), 2);
                }
                assert!(turns[0].texts.is_empty());
            }
        }
    }

    #[test]
    fn lowered_raw_parts_keep_raw_edges_and_existing_cache_control_bytes() {
        let marker = marker(CacheBustTarget::FirstTurnSuffix);
        let original =
            json!({"type":"text","text":"authored","cache_control":{"type":"ephemeral"}});
        let message = json!({"role":"user","content":[original.clone()]});
        let mut turns = vec![EndpointTurn {
            lowered: Some(smallvec::smallvec![
                serde_json::to_vec(&message).unwrap().into()
            ]),
            lowered_from_text: false,
            ..Default::default()
        }];
        apply(&mut turns, &mut None, &marker, CreditPhase::Profiling).unwrap();
        apply(&mut turns, &mut None, &marker, CreditPhase::Profiling).unwrap();
        let wire: Value = serde_json::from_slice(&turns[0].lowered.as_ref().unwrap()[0]).unwrap();
        assert_eq!(
            wire["content"],
            json!([original, {"type":"text","text":marker.text.trim()}])
        );
    }

    #[test]
    fn lowered_leading_system_keeps_raw_parts_and_leaves_user_untouched() {
        let marker = marker(CacheBustTarget::SystemPrefix);
        let original = json!({"type":"text","text":"system","cache_control":{"type":"ephemeral"}});
        let messages = json!([
            {"role":"system","content":[original.clone()]},
            {"role":"user","content":"prompt"}
        ]);
        let mut turns = vec![EndpointTurn {
            lowered: Some(smallvec::smallvec![
                serde_json::to_vec(&messages).unwrap().into()
            ]),
            ..Default::default()
        }];
        apply(&mut turns, &mut None, &marker, CreditPhase::Profiling).unwrap();
        apply(&mut turns, &mut None, &marker, CreditPhase::Profiling).unwrap();
        let wire: Value = serde_json::from_slice(&turns[0].lowered.as_ref().unwrap()[0]).unwrap();
        assert_eq!(
            wire[0]["content"],
            json!([{"type":"text","text":marker.text.trim()}, original])
        );
        assert_eq!(wire[1], messages[1]);
    }

    #[test]
    fn captured_lowered_assistants_do_not_hide_the_first_authored_user() {
        let marker = marker(CacheBustTarget::FirstTurnPrefix);
        for captured in [
            json!({"role":"assistant","content":"captured"}),
            json!({"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"tool","arguments":"{}"}}]}),
        ] {
            let captured_wire: bytes::Bytes = serde_json::to_vec(&captured).unwrap().into();
            let mut turns = vec![
                EndpointTurn {
                    raw_messages: Some(vec![json!({"role":"assistant","content":"opening"})]),
                    ..Default::default()
                },
                EndpointTurn {
                    lowered: Some(smallvec::smallvec![captured_wire.clone()]),
                    ..Default::default()
                },
                EndpointTurn {
                    raw_messages: Some(vec![json!({"role":"user","content":"chosen"})]),
                    ..Default::default()
                },
            ];
            apply(&mut turns, &mut None, &marker, CreditPhase::Profiling).unwrap();
            assert_eq!(turns[1].lowered.as_ref().unwrap()[0], captured_wire);
            assert_eq!(
                turns[2].raw_messages.as_ref().unwrap()[0]["content"],
                format!("{}chosen", marker.text)
            );
        }
    }

    #[test]
    fn warmup_scope_is_exact_and_insertion_does_not_touch_media() {
        let marker = marker(CacheBustTarget::WarmupIsolationFirstTurn);
        let mut turns = vec![EndpointTurn {
            texts: vec![Media::new(vec!["prompt".into()])],
            images: vec![Media::new(vec!["data:image/png;base64,AA==".into()])],
            ..Default::default()
        }];
        let original = turns.clone();
        apply(&mut turns, &mut None, &marker, CreditPhase::Profiling).unwrap();
        assert_eq!(turns, original);
        apply(&mut turns, &mut None, &marker, CreditPhase::Warmup).unwrap();
        assert_eq!(turns[0].texts[0].contents[0], "[warmup]\n\nprompt");
        assert_eq!(turns[0].images, original[0].images);
    }

    /// A message patch inserts a separate trimmed text part into a parts
    /// array at its edge, and a string at its edge, without rewriting the
    /// authored parts; an already-marked edge stays unchanged.
    #[test]
    fn mark_message_inserts_at_the_patch_edge() {
        use crate::dataset::program_bindings::TextEdge;
        let mut parts = json!({"role":"user","content":[{"type":"text","text":"hello"}]});
        mark_message(&mut parts, "\n\n[rid:abc]", TextEdge::Suffix);
        assert_eq!(
            parts["content"],
            json!([{"type":"text","text":"hello"},{"type":"text","text":"[rid:abc]"}])
        );
        mark_message(&mut parts, "\n\n[rid:abc]", TextEdge::Suffix);
        assert_eq!(parts["content"].as_array().unwrap().len(), 2);
        let mut text = json!({"role":"user","content":"hello"});
        mark_message(&mut text, "[rid:abc]\n\n", TextEdge::Prefix);
        assert_eq!(text["content"], "[rid:abc]\n\nhello");
    }
}
