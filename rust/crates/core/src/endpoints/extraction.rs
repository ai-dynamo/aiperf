// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Single-pass payload input extraction for tokenization and media accounting.

use serde_json::{Map, Value, json};

use crate::endpoints::models::{ExtractedPayload, Turn};
use crate::endpoints::registry::RetainedInputAudio;

/// Whether no turn can contribute an image, audio or video part to the compiled
/// message array.
///
/// A message-program body is a fixed envelope around exactly the array this
/// module extracts from, so a `true` answer proves the array is text-only: the
/// image count is an exact zero and no retained audio exists. Every opaque
/// carrier that can smuggle media into that array — preformatted messages, a
/// prebuilt raw body, vendor-shaped system blocks, per-turn extras, or wires
/// already lowered at load time — keeps the request on the full
/// materialize-and-extract path instead.
pub(crate) fn media_free_turns(turns: &[Turn]) -> bool {
    turns.iter().all(|turn| {
        // Destructured exhaustively rather than field-by-field so that adding a
        // media-carrying field to `Turn` is a compile error here until it is
        // classified. A hand-written allow-list would silently take the fast
        // path for a new carrier and drop its media from the evidence.
        let Turn {
            model: _,
            role: _,
            max_tokens: _,
            raw_token_ids: _,
            raw_token_ids_wire: _,
            raw_messages,
            raw_tools: _,
            raw_system,
            texts: _,
            images,
            audios,
            videos,
            extra_body,
            raw_payload,
            lowered,
            lowered_from_text: _,
            split_piece: _,
            generate: _,
        } = turn;
        images.is_empty()
            && audios.is_empty()
            && videos.is_empty()
            && raw_messages.is_none()
            && raw_system.is_none()
            && raw_payload.is_none()
            && extra_body.is_none()
            && lowered.is_none()
    })
}

/// Content-part type names emitted by an endpoint, grouped by media kind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartTypes {
    text: &'static [&'static str],
    image: &'static [&'static str],
    audio: &'static [&'static str],
    video: &'static [&'static str],
}

impl PartTypes {
    /// Chat Completions content part names.
    pub fn chat() -> Self {
        Self {
            text: &["text"],
            image: &["image_url"],
            audio: &["input_audio"],
            video: &["video_url"],
        }
    }

    /// Responses API content part names.
    pub fn responses() -> Self {
        Self {
            // `output_text` appears on replayed assistant history items;
            // omitting it undercounts ISL for multi-turn Responses payloads.
            text: &["input_text", "output_text"],
            image: &["input_image"],
            audio: &["input_audio"],
            video: &[],
        }
    }

    /// Anthropic Messages content part names.
    pub fn messages() -> Self {
        Self {
            text: &["text"],
            image: &["image"],
            audio: &[],
            video: &[],
        }
    }

    /// The part vocabulary implied by a dialect's message-program policy.
    ///
    /// Message-program compilation answers its image question from the compiled
    /// message array instead of a re-parsed body, so it must use the same part
    /// names the dialect's own extraction uses. Deriving that vocabulary from
    /// the policy instead of a separately overridable method makes a mismatch
    /// unrepresentable: an implementer cannot select Responses semantics and
    /// still count parts with the Chat vocabulary.
    pub(crate) fn for_policy(policy: crate::endpoints::registry::MessageProgramPolicy) -> Self {
        use crate::endpoints::registry::MessageProgramPolicy;
        match policy {
            MessageProgramPolicy::Chat => Self::chat(),
            MessageProgramPolicy::Responses => Self::responses(),
            MessageProgramPolicy::Messages => Self::messages(),
        }
    }

    fn kind_for(&self, ty: &str) -> Option<MediaKind> {
        if self.text.contains(&ty) {
            Some(MediaKind::Text)
        } else if self.image.contains(&ty) {
            Some(MediaKind::Image)
        } else if self.audio.contains(&ty) {
            Some(MediaKind::Audio)
        } else if self.video.contains(&ty) {
            Some(MediaKind::Video)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum MediaKind {
    Text,
    Image,
    Audio,
    Video,
}

/// Observe only the formatter-selected reserved wires, after endpoint filtering.
/// No source item or unrelated body field participates in this cold projection.
pub(crate) fn retained_input_audio(
    wires: &[bytes::Bytes],
    policy: crate::endpoints::registry::MessageProgramPolicy,
) -> RetainedInputAudio {
    use crate::endpoints::registry::MessageProgramPolicy;
    if policy == MessageProgramPolicy::Messages {
        return RetainedInputAudio::Unknown;
    }
    let mut items = Vec::with_capacity(wires.len());
    for wire in wires {
        let Ok(item) = serde_json::from_slice::<Value>(wire) else {
            return RetainedInputAudio::Unknown;
        };
        items.push(item);
    }
    retained_input_audio_items(&items, policy)
}

/// Both media answers for one compiled message array, from one parse per item.
///
/// The array elements are the body's item array, so a caller that already holds
/// them must not materialize the body and parse it back to ask the same two
/// questions. `field` names the array the caller compiled: only the two fields
/// [`extract_inputs`] walks can answer for it, and only when the body carries no
/// other one.
///
/// The image vocabulary is derived from `policy` rather than supplied by the
/// caller, so the compiled walk and the retained-audio walk can never disagree
/// about which part names belong to this dialect.
pub(crate) fn message_array_media(
    items: &[Value],
    field: &str,
    policy: Option<crate::endpoints::registry::MessageProgramPolicy>,
) -> (Option<u32>, RetainedInputAudio) {
    let Some(policy) = policy else {
        return (None, RetainedInputAudio::Unknown);
    };
    let images = message_array_image_count(items, field, policy);
    let audio = retained_input_audio_items(items, policy);
    (images, audio)
}

/// The image count [`extract_inputs`] reports for `field`, or `None` when it
/// would not own one.
///
/// Direct `image_count` increments come from [`walk_content_part`] over an item
/// array; Messages adds exact lowercase image blocks nested in tool results.
/// Neither depends on the tool-schema or flat-fallback walks. `owns_image_count`
/// is exactly whether [`walk_items_arrays`] found an item array, which is the
/// emptiness and role/type predicate repeated here.
fn message_array_image_count(
    items: &[Value],
    field: &str,
    policy: crate::endpoints::registry::MessageProgramPolicy,
) -> Option<u32> {
    if !matches!(field, "messages" | "input") {
        return None;
    }
    if items.is_empty()
        || !items.iter().any(|item| {
            item.as_object()
                .is_some_and(|obj| obj.contains_key("role") || obj.contains_key("type"))
        })
    {
        return None;
    }
    let part_types = PartTypes::for_policy(policy);
    let mut images = 0_u32;
    for item in items {
        let Some(item) = item.as_object() else {
            continue;
        };
        visit_item_content(item, |part| {
            let ItemContent::Part(part) = part else {
                return;
            };
            let Some(ty) = part.get("type").and_then(Value::as_str) else {
                return;
            };
            if matches!(part_types.kind_for(ty), Some(MediaKind::Image)) {
                images += 1;
            } else if policy == crate::endpoints::registry::MessageProgramPolicy::Messages
                && (ty.eq_ignore_ascii_case("tool_result")
                    || ty.eq_ignore_ascii_case("tool-result"))
                && let Some(blocks) = part.get("content").and_then(Value::as_array)
            {
                images = blocks
                    .iter()
                    .filter_map(Value::as_object)
                    .filter(|block| block.get("type").and_then(Value::as_str) == Some("image"))
                    .fold(images, |images, _| images + 1);
            }
        });
    }
    Some(images)
}

fn retained_input_audio_items(
    items: &[Value],
    policy: crate::endpoints::registry::MessageProgramPolicy,
) -> RetainedInputAudio {
    use crate::endpoints::registry::MessageProgramPolicy;
    if policy == MessageProgramPolicy::Messages {
        return RetainedInputAudio::Unknown;
    }
    let types = PartTypes::for_policy(policy);
    let raw_chat = PartTypes::chat();
    let mut observed = RetainedInputAudio::Absent;
    let mut is_single_user_input = items.len() == 1;
    for wire in items {
        let Value::Object(item) = wire else {
            return RetainedInputAudio::Unknown;
        };
        // Unknown retained root shapes may carry media outside message content.
        // Filtered roots are already absent from `wires`; never filter here.
        if !matches!(item.get("type"), None | Some(Value::String(_)))
            || item
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|kind| kind != "message")
            || !item.get("role").is_some_and(Value::is_string)
        {
            return RetainedInputAudio::Unknown;
        }
        is_single_user_input &= item.get("role").and_then(Value::as_str) == Some("user");
        visit_item_content(item, |part| match part {
            ItemContent::Text(_) => {}
            ItemContent::Unknown => observed = RetainedInputAudio::Unknown,
            ItemContent::Part(part) => {
                let kind = part.get("type").and_then(Value::as_str).and_then(|ty| {
                    types.kind_for(ty).or_else(|| {
                        // Raw Responses messages retain Chat spellings verbatim.
                        // This union is cold-only: ISL extraction is unchanged.
                        (policy == MessageProgramPolicy::Responses)
                            .then(|| raw_chat.kind_for(ty))
                            .flatten()
                    })
                });
                match kind {
                    Some(MediaKind::Text | MediaKind::Image) => {}
                    Some(MediaKind::Audio) => {
                        let Some(encoded) = part
                            .get("input_audio")
                            .and_then(|audio| audio.get("data"))
                            .and_then(Value::as_str)
                        else {
                            observed = RetainedInputAudio::Unknown;
                            return;
                        };
                        observed = match &observed {
                            RetainedInputAudio::Absent => {
                                RetainedInputAudio::Single(encoded.to_owned())
                            }
                            RetainedInputAudio::Single(_) | RetainedInputAudio::Multiple => {
                                RetainedInputAudio::Multiple
                            }
                            RetainedInputAudio::Unknown => RetainedInputAudio::Unknown,
                        };
                    }
                    _ => observed = RetainedInputAudio::Unknown,
                }
            }
        });
        if observed == RetainedInputAudio::Unknown {
            return observed;
        }
    }
    // A later HTTP continuation can discard history, including measured audio.
    // Only initial single-user Responses input has bounded cold eligibility;
    // do not predict server store state or mirror the continuation rewrite here.
    if policy == MessageProgramPolicy::Responses
        && !is_single_user_input
        && matches!(observed, RetainedInputAudio::Single(_))
    {
        RetainedInputAudio::Unknown
    } else {
        observed
    }
}

/// Extract payload inputs using chat content-part type names.
pub fn extract_payload(payload: &Value) -> ExtractedPayload {
    extract_inputs(payload, &PartTypes::chat())
}

/// Extract a payload's token texts without rebuilding its chat-template view.
///
/// [`extract_payload`] also rebuilds every string-role message as `{role, content}`
/// with non-empty `tool_calls` and any present `tool_call_id` for a chat template
/// to render. A caller that only counts tokens never reads that view, and a
/// recorded Mooncake trajectory re-extracts its whole prefix once per assistant
/// boundary, so the discarded rebuild ran once per record over the entire prefix.
/// Every other field, including `texts`, `tool_texts`, and the media counts, is identical
/// to what [`extract_payload`] returns for the same body.
pub fn extract_payload_texts(payload: &Value) -> ExtractedPayload {
    extract_inputs_with(payload, &PartTypes::chat(), false)
}

pub(crate) fn extract_inputs(payload: &Value, part_types: &PartTypes) -> ExtractedPayload {
    extract_inputs_with(payload, part_types, true)
}

/// Extract exactly one dialect-owned input field without allowing another
/// generic item array or flat fallback to take precedence.
pub(crate) fn extract_payload_field(payload: &Value, field: &str) -> ExtractedPayload {
    let Some(object) = payload.as_object() else {
        return ExtractedPayload::default();
    };
    let mut result = extracted_payload_defaults(object);
    match field {
        "messages" => {
            walk_items_arrays(object, &mut result, &PartTypes::chat(), true, &["messages"]);
            walk_tools_schema(object, &mut result);
        }
        "prompt" => {
            append_string_or_list(object, "prompt", &mut result);
        }
        _ => {}
    }
    result
}

fn extract_inputs_with(
    payload: &Value,
    part_types: &PartTypes,
    collect_messages: bool,
) -> ExtractedPayload {
    let Some(obj) = payload.as_object() else {
        return ExtractedPayload::default();
    };
    let mut result = extracted_payload_defaults(obj);
    let found_items_shape = walk_items_arrays(
        obj,
        &mut result,
        part_types,
        collect_messages,
        &["messages", "input"],
    );
    walk_tools_schema(obj, &mut result);
    if !found_items_shape {
        walk_flat_fallbacks(obj, &mut result);
    }
    result
}

fn extracted_payload_defaults(payload: &Map<String, Value>) -> ExtractedPayload {
    let n = payload
        .get("n")
        .and_then(Value::as_u64)
        .filter(|n| *n > 1)
        .unwrap_or(1);
    let num_prompts = payload
        .get("prompt")
        .and_then(Value::as_array)
        .filter(|prompt| {
            !prompt.is_empty()
                && prompt
                    .iter()
                    .all(|item| item.is_string() || item.is_array())
        })
        .map_or(1, |prompt| u64::try_from(prompt.len()).unwrap_or(u64::MAX));
    // Beyond the representable range, retain conservative multi-choice
    // attribution rather than wrapping back to an apparently single choice.
    ExtractedPayload {
        num_choices: n.saturating_mul(num_prompts),
        ..ExtractedPayload::default()
    }
}

fn walk_items_arrays(
    payload: &Map<String, Value>,
    result: &mut ExtractedPayload,
    part_types: &PartTypes,
    collect_messages: bool,
    items_fields: &[&str],
) -> bool {
    let mut found = false;
    let mut chat_messages = Vec::new();
    for items_field in items_fields {
        let Some(items) = payload.get(*items_field).and_then(Value::as_array) else {
            continue;
        };
        if items.is_empty()
            || !items.iter().any(|item| {
                item.as_object()
                    .is_some_and(|obj| obj.contains_key("role") || obj.contains_key("type"))
            })
        {
            continue;
        }
        found = true;
        for item in items {
            if let Some(item) = item.as_object() {
                walk_item(
                    item,
                    result,
                    part_types,
                    collect_messages.then_some(&mut chat_messages),
                );
            }
        }
    }
    if found {
        if collect_messages {
            result.messages = Some(chat_messages);
        }
        // Every `image_count` increment comes from the item arrays walked here:
        // direct parts are counted by this walk, and the Messages extractor adds
        // image blocks nested in `tool_result` parts of the same `messages` array.
        // Whatever the dialect's extraction counts -- including zero -- is exact.
        result.owns_image_count = true;
    }
    found
}

fn walk_item(
    item: &Map<String, Value>,
    result: &mut ExtractedPayload,
    part_types: &PartTypes,
    chat_messages: Option<&mut Vec<Value>>,
) {
    let msg_text = walk_item_content(item, result, part_types);
    // A string `role` means this item rides in the `messages`/`input` array the
    // chat template renders. That routing decides where tool-call text is
    // counted so it is not double-counted (see `walk_item_tool_calls`).
    let in_messages = item.get("role").and_then(Value::as_str).is_some();
    walk_item_tool_calls(item, result, in_messages);
    walk_item_function_call(item, result);
    // The rendered view is for a chat template; a token-count caller never
    // reads it, so it is not built for one.
    let Some(chat_messages) = chat_messages else {
        return;
    };
    if let Some(role) = item.get("role").and_then(Value::as_str) {
        let mut msg = json!({"role": role, "content": msg_text});
        // Pass replayed assistant `tool_calls` through: chat templates render
        // them, so dropping them would undercount the templated ISL for agent
        // replays.
        if let Some(tool_calls) = item
            .get("tool_calls")
            .and_then(Value::as_array)
            .filter(|calls| !calls.is_empty())
            && let Some(obj) = msg.as_object_mut()
        {
            obj.insert("tool_calls".into(), Value::Array(tool_calls.clone()));
        }
        // Preserve the tool-result linkage by key presence, including null and
        // non-string values, matching upstream a4f9fbc3's template view.
        if let Some(tool_call_id) = item.get("tool_call_id")
            && let Some(obj) = msg.as_object_mut()
        {
            obj.insert("tool_call_id".into(), tool_call_id.clone());
        }
        chat_messages.push(msg);
    }
}

enum ItemContent<'a> {
    Text(&'a str),
    Part(&'a Map<String, Value>),
    Unknown,
}

fn visit_item_content<'a>(item: &'a Map<String, Value>, mut visit: impl FnMut(ItemContent<'a>)) {
    match item.get("content") {
        Some(Value::String(content)) => visit(ItemContent::Text(content)),
        Some(Value::Array(parts)) => {
            for part in parts {
                visit(
                    part.as_object()
                        .map_or(ItemContent::Unknown, ItemContent::Part),
                );
            }
        }
        None | Some(Value::Null) => {}
        _ => visit(ItemContent::Unknown),
    }
}

/// Account one item's content, appending its text parts to `result.texts`.
///
/// The rendered message text is accumulated into one `String` rather than a
/// `Vec<String>` of per-part copies: `result.texts` already owns each part, and
/// the caller only ever consumed the concatenation.
fn walk_item_content(
    item: &Map<String, Value>,
    result: &mut ExtractedPayload,
    part_types: &PartTypes,
) -> String {
    let mut msg_text = String::new();
    visit_item_content(item, |part| match part {
        ItemContent::Text(content) => {
            result.texts.push(content.to_owned());
            msg_text.push_str(content);
        }
        ItemContent::Part(part) => walk_content_part(part, result, part_types, &mut msg_text),
        ItemContent::Unknown => {}
    });
    msg_text
}

fn walk_content_part(
    part: &Map<String, Value>,
    result: &mut ExtractedPayload,
    part_types: &PartTypes,
    msg_text: &mut String,
) {
    let Some(ty) = part.get("type").and_then(Value::as_str) else {
        return;
    };
    match part_types.kind_for(ty) {
        Some(MediaKind::Text) => {
            if let Some(text) = part.get("text").and_then(Value::as_str) {
                result.texts.push(text.to_string());
                msg_text.push_str(text);
            }
        }
        Some(MediaKind::Image) => result.image_count += 1,
        Some(MediaKind::Audio) => result.audio_count += 1,
        Some(MediaKind::Video) => result.video_count += 1,
        None => {}
    }
}

/// Account a chat-shape assistant message's replayed `tool_calls`.
///
/// `in_messages` routes the collected `function.name`/`arguments` strings: when
/// the item rides in the rendered `messages` array (string role), the tool_calls
/// are passed through in `messages` and the chat template tokenizes them, so
/// they go to `texts` only — adding them to `tool_texts` would double-count them
/// on the chat-template ISL path. Otherwise (Responses `input` items with no
/// role) they go to both ledgers via `append_tool_texts`.
fn walk_item_tool_calls(
    item: &Map<String, Value>,
    result: &mut ExtractedPayload,
    in_messages: bool,
) {
    let Some(tool_calls) = item.get("tool_calls").and_then(Value::as_array) else {
        return;
    };
    for tc in tool_calls {
        let Some(function) = tc
            .as_object()
            .and_then(|tc| tc.get("function"))
            .and_then(Value::as_object)
        else {
            continue;
        };
        let mut collected = Vec::new();
        collect_str_fields(function, &["name", "arguments"], &mut collected);
        if in_messages {
            result.texts.extend(collected);
        } else {
            append_tool_texts(result, collected);
        }
    }
}

fn walk_item_function_call(item: &Map<String, Value>, result: &mut ExtractedPayload) {
    let mut collected = Vec::new();
    match item.get("type").and_then(Value::as_str) {
        Some("function_call") => collect_str_fields(item, &["name", "arguments"], &mut collected),
        Some("function_call_output") => {
            if let Some(output) = item
                .get("output")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                collected.push(output.to_string());
            }
        }
        _ => {}
    }
    append_tool_texts(result, collected);
}

fn walk_tools_schema(payload: &Map<String, Value>, result: &mut ExtractedPayload) {
    let Some(tools) = payload.get("tools").and_then(Value::as_array) else {
        return;
    };
    for tool in tools {
        let Some(tool) = tool.as_object() else {
            continue;
        };
        if let Some(function) = tool.get("function").and_then(Value::as_object) {
            collect_tool_source(function, result);
        }
        collect_tool_source(tool, result);
    }
}

fn collect_tool_source(source: &Map<String, Value>, result: &mut ExtractedPayload) {
    let mut collected = Vec::new();
    collect_str_fields(source, &["name", "description"], &mut collected);
    if let Some(parameters) = source.get("parameters").and_then(Value::as_object)
        && !exceeds_orjson_dump_depth(parameters)
        && let Ok(serialized) = serde_json::to_string(parameters)
    {
        collected.push(serialized);
    }
    append_tool_texts(result, collected);
}

/// `orjson.dumps` raises when an object (empty or not) or a non-empty array
/// reaches level 255, with the parameter object at level 1. Scalars and empty
/// arrays have no depth check. The oracle suppresses that error for tool
/// schemas, so over-depth parameter objects contribute no text.
fn exceeds_orjson_dump_depth(value: &Map<String, Value>) -> bool {
    let mut stack: Vec<(&Value, usize)> = value.values().map(|value| (value, 2)).collect();
    while let Some((value, depth)) = stack.pop() {
        match value {
            Value::Array(items) if !items.is_empty() => {
                if depth > 254 {
                    return true;
                }
                stack.extend(items.iter().map(|item| (item, depth + 1)));
            }
            Value::Object(map) => {
                if depth > 254 {
                    return true;
                }
                stack.extend(map.values().map(|item| (item, depth + 1)));
            }
            _ => {}
        }
    }
    false
}

fn append_tool_texts(result: &mut ExtractedPayload, collected: Vec<String>) {
    result.texts.reserve(collected.len());
    result.tool_texts.reserve(collected.len());
    for text in collected {
        append_tool_text(result, text);
    }
}

/// Append tool text absent from rendered messages to both input-count ledgers.
pub(crate) fn append_tool_text(result: &mut ExtractedPayload, text: String) {
    result.texts.push(text.clone());
    result.tool_texts.push(text);
}

fn collect_str_fields(source: &Map<String, Value>, keys: &[&str], out: &mut Vec<String>) {
    for key in keys {
        if let Some(value) = source
            .get(*key)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            out.push(value.to_string());
        }
    }
}

fn walk_flat_fallbacks(payload: &Map<String, Value>, result: &mut ExtractedPayload) {
    if append_string_or_list(payload, "prompt", result) {
        return;
    }
    if append_string_or_list(payload, "input", result) {
        return;
    }
    if append_query_passages(payload, result) {
        return;
    }
    if let Some(inputs) = payload.get("inputs").and_then(Value::as_str) {
        result.texts.push(inputs.to_string());
    }
}

fn append_string_or_list(
    payload: &Map<String, Value>,
    key: &str,
    result: &mut ExtractedPayload,
) -> bool {
    let Some(value) = payload.get(key) else {
        return false;
    };
    if let Some(text) = value.as_str() {
        result.texts.push(text.to_string());
        return true;
    }
    let Some(list) = value.as_array() else {
        return false;
    };
    if list.iter().all(Value::is_string) {
        result.texts.extend(
            list.iter()
                .filter_map(Value::as_str)
                .map(ToString::to_string),
        );
        return true;
    }
    if !list.is_empty() && list.iter().all(|item| item.as_i64().is_some()) {
        result.pretokenised_token_count += list.len() as u64;
        return true;
    }
    if !list.is_empty()
        && list.iter().all(|item| {
            item.as_array()
                .is_some_and(|inner| inner.iter().all(|value| value.as_i64().is_some()))
        })
    {
        result.pretokenised_token_count += list
            .iter()
            .filter_map(Value::as_array)
            .map(|inner| inner.len() as u64)
            .sum::<u64>();
        return true;
    }
    false
}

fn append_query_passages(payload: &Map<String, Value>, result: &mut ExtractedPayload) -> bool {
    let Some(query) = payload.get("query").and_then(Value::as_str) else {
        return false;
    };
    let Some(passages) = payload.get("passages").and_then(Value::as_array) else {
        return false;
    };
    result.texts.push(query.to_string());
    for passage in passages {
        if let Some(text) = passage.as_str() {
            result.texts.push(text.to_string());
        } else if let Some(text) = passage
            .as_object()
            .and_then(|obj| obj.get("text"))
            .and_then(Value::as_str)
        {
            result.texts.push(text.to_string());
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn tool_result_preserves_call_id_for_chat_template() {
        for tool_call_id in [
            json!("abc123def"),
            Value::Null,
            json!(false),
            json!(7),
            json!({"nested": [1, 2]}),
        ] {
            let message = json!({
                "role": "tool",
                "content": "Sunny",
                "tool_call_id": tool_call_id,
            });
            let result = extract_payload(&json!({"messages": [message.clone()]}));

            assert_eq!(result.messages, Some(vec![message]));
            assert_eq!(result.texts, ["Sunny"]);
        }
    }

    #[test]
    fn prompt_takes_precedence_over_generic_top_level_token_ids() {
        let result = extract_payload(&json!({"prompt": "hello", "token_ids": [1, 2]}));
        assert_eq!(result.texts, ["hello"]);
        assert_eq!(result.pretokenised_token_count, 0);

        let result = extract_payload(&json!({"token_ids": [1, 2]}));
        assert!(result.texts.is_empty());
        assert_eq!(result.pretokenised_token_count, 0);
    }

    #[test]
    fn num_choices_multiplies_n_by_batched_completions_prompts() {
        for (body, expected) in [
            (json!({"prompt": "one"}), 1),
            (json!({"prompt": ["one", "two"]}), 2),
            (json!({"n": 3, "prompt": ["one", "two"]}), 6),
            (json!({"n": 2, "prompt": [[1, 2], [3], []]}), 6),
            (json!({"n": 2, "prompt": ["one", [1, 2]]}), 4),
            (json!({"n": 2, "prompt": [1, 2, 3]}), 2),
            (json!({"n": 2, "prompt": []}), 2),
            (json!({"n": 2, "prompt": ["one", null]}), 2),
            (
                json!({"n": 2, "messages": [{"role": "user", "content": "x"}]}),
                2,
            ),
        ] {
            assert_eq!(extract_payload(&body).num_choices, expected, "{body}");
            assert_eq!(extract_payload_texts(&body).num_choices, expected, "{body}");
        }
    }

    /// The texts-only extraction answers exactly what the full extraction
    /// answers for every field a token count reads; only the chat-template
    /// view is absent. A recorded Mooncake trajectory re-extracts its whole
    /// prefix once per assistant boundary, so a divergence here would move
    /// every recorded input length.
    #[test]
    fn texts_only_extraction_matches_the_full_extraction() {
        let bodies = [
            json!({"messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "list /etc"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function",
                     "function": {"name": "ls", "arguments": "{\"path\":\"/etc\"}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "hostname hosts"},
                {"role": "assistant", "content": "done"}
            ], "tools": [
                {"type": "function", "function": {
                    "name": "ls", "description": "list a directory",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}
            ]}),
            json!({"messages": [
                {"role": "user", "content": [{"type": "text", "text": "hi"},
                                             {"type": "image_url", "image_url": {"url": "x"}}]},
                {"role": "assistant", "content": "hello"}
            ]}),
            json!({"input": [{"type": "message", "role": "user", "content": "q"}],
                   "prompt": "flat fallback"}),
            json!({"prompt": "only a flat prompt"}),
            json!({"n": 3, "messages": [{"role": "user", "content": "x"}]}),
        ];
        for body in &bodies {
            let full = extract_payload(body);
            let texts = extract_payload_texts(body);
            assert_eq!(texts.texts, full.texts, "texts differ for {body}");
            assert_eq!(
                texts.tool_texts, full.tool_texts,
                "tool texts differ for {body}"
            );
            assert_eq!(texts.num_choices, full.num_choices, "n differs for {body}");
            assert_eq!(
                texts.image_count, full.image_count,
                "images differ for {body}"
            );
            assert_eq!(
                texts.audio_count, full.audio_count,
                "audio differs for {body}"
            );
            assert_eq!(
                texts.video_count, full.video_count,
                "video differs for {body}"
            );
            assert_eq!(
                texts.pretokenised_token_count, full.pretokenised_token_count,
                "pretokenised count differs for {body}"
            );
            assert_eq!(
                texts.owns_image_count, full.owns_image_count,
                "image-count ownership differs for {body}"
            );
            assert!(
                texts.messages.is_none(),
                "the texts-only extraction must not build the chat view: {body}"
            );
        }
    }

    #[test]
    fn tool_result_images_do_not_widen_chat_or_responses_compiled_media() {
        use crate::endpoints::registry::MessageProgramPolicy;

        for (policy, field, direct_type) in [
            (MessageProgramPolicy::Chat, "messages", "image_url"),
            (MessageProgramPolicy::Responses, "input", "input_image"),
        ] {
            let items = vec![json!({
                "role":"user",
                "content":[
                    {"type":"tool_result","content":[{"type":"image"}]},
                    {"type":direct_type},
                ],
            })];
            let (images, _) = message_array_media(&items, field, Some(policy));
            assert_eq!(
                images,
                Some(1),
                "only the direct dialect-owned image may count for {policy:?}"
            );
        }
    }

    #[test]
    fn tool_schema_depth_boundaries_match_orjson() {
        fn nested_parameters(depth: usize) -> Map<String, Value> {
            let mut value = json!({"n": 1});
            for _ in 0..(depth - 2) {
                value = json!([value]);
            }
            Map::from_iter([("outer".to_owned(), value)])
        }

        // Depth 254 places the scalar at 255; scalars do not recurse and are
        // accepted. A non-empty object at 255 exceeds the container budget.
        assert!(!exceeds_orjson_dump_depth(&nested_parameters(254)));
        assert!(exceeds_orjson_dump_depth(&nested_parameters(255)));

        fn nested_empty_parameters(depth: usize, array: bool) -> Map<String, Value> {
            let mut value = if array { json!([]) } else { json!({}) };
            for _ in 0..(depth - 2) {
                value = json!([value]);
            }
            Map::from_iter([("outer".to_owned(), value)])
        }

        assert!(exceeds_orjson_dump_depth(&nested_empty_parameters(
            255, false
        )));
        assert!(!exceeds_orjson_dump_depth(&nested_empty_parameters(
            255, true
        )));
        for array in [false, true] {
            assert!(exceeds_orjson_dump_depth(&nested_empty_parameters(
                256, array
            )));
        }

        fn nested_scalar_array(depth: usize) -> Map<String, Value> {
            let mut value = json!(1);
            for _ in 0..(depth - 1) {
                value = json!([value]);
            }
            Map::from_iter([("outer".to_owned(), value)])
        }

        assert!(!exceeds_orjson_dump_depth(&nested_scalar_array(254)));
        assert!(exceeds_orjson_dump_depth(&nested_scalar_array(255)));
    }
}
