// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Plain logical prompt projection, independent of current-only media selection.

use aiperf_core::endpoints::models::Media;
use bytes::Bytes;
use serde_json::Value;

/// Join string content and typed text parts in message order as one unnamed item.
/// No text fragments means absence. Authored empty fragments and whitespace remain text.
pub fn from_messages(messages: &[Value]) -> Option<Media> {
    let mut fragments = Vec::new();
    for message in messages {
        append_fragments(message, &mut fragments);
    }
    (!fragments.is_empty()).then(|| Media::new(vec![fragments.join(" ")]))
}

/// Decode retained presentation wires only when the selected formatter needs text.
/// The original wires remain untouched for exact message rendering.
pub fn from_wires(wires: &[Bytes]) -> Result<Option<Media>, serde_json::Error> {
    let messages = wires
        .iter()
        .map(|wire| serde_json::from_slice(wire))
        .collect::<Result<Vec<Value>, _>>()?;
    Ok(from_messages(&messages))
}

fn append_fragments<'a>(message: &'a Value, fragments: &mut Vec<&'a str>) {
    match message.get("content") {
        Some(Value::String(text)) => fragments.push(text),
        Some(Value::Array(parts)) => {
            for part in parts {
                if part.get("type").and_then(Value::as_str) == Some("text")
                    && let Some(text) = part.get("text").and_then(Value::as_str)
                {
                    fragments.push(text);
                }
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn logical_text_preserves_order_empty_fragments_and_whitespace() {
        let messages = [
            json!({"content": " first "}),
            json!({"content": [
                {"type": "text", "text": ""},
                {"type": "image_url", "text": "not text", "image_url": {"url": "image"}},
                {"type": "text", "text": "second"},
                {"type": "text", "text": 42},
                {"text": "untyped"}
            ], "tool_calls": [{"function": {"arguments": "not text"}}]}),
            json!({"content": "last", "provider_text": "not text"}),
            json!({"content": null}),
        ];
        assert_eq!(
            from_messages(&messages),
            Some(Media::new(vec![" first   second last".into()]))
        );
        let wires = messages
            .iter()
            .map(|message| Bytes::from(serde_json::to_vec(message).unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(from_wires(&wires).unwrap(), from_messages(&messages));
    }

    #[test]
    fn logical_text_is_absent_without_fragments() {
        for messages in [
            vec![],
            vec![json!({"content": null})],
            vec![json!({"content": [{"type":"audio", "text":"ignored"}]})],
            vec![json!({"content": [{"type":"text", "text":42}]})],
        ] {
            assert_eq!(from_messages(&messages), None);
            let wires = messages
                .iter()
                .map(|message| Bytes::from(serde_json::to_vec(message).unwrap()))
                .collect::<Vec<_>>();
            assert_eq!(from_wires(&wires).unwrap(), None);
        }
    }

    #[test]
    fn logical_text_preserves_authored_empty_fragments_and_whitespace() {
        for (message, expected) in [
            (json!({"content":""}), ""),
            (json!({"content":[{"type":"text", "text":""}]}), ""),
            (json!({"content":" \t "}), " \t "),
            (
                json!({"content":[{"type":"text", "text":""}, {"type":"text", "text":""}]}),
                " ",
            ),
        ] {
            let messages = [message];
            let expected = Some(Media::new(vec![expected.into()]));
            assert_eq!(from_messages(&messages), expected);
            let wires = [Bytes::from(serde_json::to_vec(&messages[0]).unwrap())];
            assert_eq!(from_wires(&wires).unwrap(), expected);
        }
    }
}
