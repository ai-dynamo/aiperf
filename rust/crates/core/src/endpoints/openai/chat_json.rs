// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Incremental projection of complete Chat JSON into the modeled response tree.
//!
//! Unmodeled names use fixed scratch and unmodeled values are syntax-checked,
//! not accumulated. The allocation envelope covers decoded modeled values and
//! live parser state, not the response's wire length or JSON escape overhead.

use serde_json::{Map, Value};

/// A complete response could not be projected safely.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatJsonError {
    /// Invalid JSON grammar, Unicode, or a non-finite modeled number.
    Malformed,
    /// The authored allocation envelope or a fallible allocation was exhausted.
    Allocation,
}

impl std::fmt::Display for ChatJsonError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Malformed => "malformed Chat JSON response",
            Self::Allocation => "Chat JSON semantic allocation envelope exhausted",
        })
    }
}

impl std::error::Error for ChatJsonError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    Skip,
    Root,
    Choices,
    Choice,
    Message,
    Calls,
    Call,
    Function,
    Usage,
    UsageMeta,
    UsageInner,
    Details,
    Metrics,
    SglExt,
    SpecDecode,
    Numbers,
    Scalar,
}

impl Shape {
    fn member(self, key: &str) -> Self {
        match (self, key) {
            (Self::Root, "choices") => Self::Choices,
            (Self::Root, "usage") => Self::Usage,
            (Self::Root, "metrics") => Self::Metrics,
            (Self::Root, "sglext") => Self::SglExt,
            (Self::SglExt, "spec_tokens_details") => Self::SpecDecode,
            (Self::Root | Self::Choice, "prompt_token_ids") | (Self::Choice, "token_ids") => {
                Self::Numbers
            }
            (Self::Metrics | Self::Choice, "speculative_decoding") => Self::SpecDecode,
            (
                Self::SpecDecode,
                "acceptance_histogram"
                | "per_step_accepted"
                | "per_step_drafted"
                | "spec_correct_drafts_histogram",
            ) => Self::Numbers,
            (
                Self::SpecDecode,
                "mean_acceptance_length"
                | "draft_acceptance_rate"
                | "num_accepted_draft_tokens"
                | "num_draft_tokens"
                | "num_spec_steps"
                | "num_spec_tokens"
                | "acceptance_rate"
                | "total_accepted_draft_tokens"
                | "total_draft_tokens"
                | "spec_accept_length"
                | "spec_accept_rate"
                | "spec_num_correct_drafts"
                | "spec_num_proposed_drafts"
                | "spec_verify_ct",
            ) => Self::Scalar,
            (Self::Root, "id" | "request_id") => Self::Scalar,
            (Self::Choice, "message") => Self::Message,
            (Self::Choice, "finish_reason") => Self::Scalar,
            (Self::Message, "tool_calls") => Self::Calls,
            (
                Self::Message,
                "role" | "content" | "reasoning_content" | "reasoning" | "function_call",
            ) => Self::Scalar,
            (Self::Call, "function") => Self::Function,
            (Self::Call, "id" | "type") | (Self::Function, "name" | "arguments") => Self::Scalar,
            (
                Self::Usage | Self::UsageInner,
                "prompt_tokens_details"
                | "input_tokens_details"
                | "completion_tokens_details"
                | "output_tokens_details",
            ) => Self::Details,
            (Self::Usage, "usageMetadata" | "tokens") | (Self::UsageMeta, "tokens") => {
                Self::UsageInner
            }
            (Self::Usage, "meta") => Self::UsageMeta,
            (Self::UsageMeta, "cached_tokens") => Self::Scalar,
            (
                Self::Usage | Self::UsageInner,
                "prompt_tokens"
                | "input_tokens"
                | "promptTokenCount"
                | "inputTokens"
                | "input_token_count"
                | "completion_tokens"
                | "output_tokens"
                | "candidatesTokenCount"
                | "outputTokens"
                | "generated_token_count"
                | "total_tokens"
                | "totalTokenCount"
                | "totalTokens"
                | "cache_read_input_tokens"
                | "prompt_cache_hit_tokens"
                | "cachedContentTokenCount"
                | "cacheReadInputTokens"
                | "cached_tokens"
                | "cache_creation_input_tokens"
                | "cacheWriteInputTokens"
                | "prompt_cache_miss_tokens"
                | "thoughtsTokenCount"
                | "toolUsePromptTokenCount"
                | "prompt_audio_seconds",
            ) => Self::Scalar,
            (
                Self::Details,
                "cached_tokens"
                | "cache_write_tokens"
                | "created_cache_tokens"
                | "reasoning_tokens"
                | "audio_tokens"
                | "accepted_prediction_tokens"
                | "rejected_prediction_tokens",
            ) => Self::Scalar,
            _ => Self::Skip,
        }
    }

    fn item(self, index: usize) -> Self {
        match self {
            Self::Choices if index == 0 => Self::Choice,
            Self::Calls => Self::Call,
            Self::Numbers => Self::Scalar,
            _ => Self::Skip,
        }
    }
}

// Every modeled name fits; longer unknown names never grow a buffer.
const KEY_BYTES: usize = 32;
const VALUE_COST: usize = std::mem::size_of::<Value>();

#[derive(Clone, Copy)]
enum Position {
    ObjectFirst,
    ObjectKey,
    Colon,
    ObjectValue,
    ObjectNext,
    ArrayFirst,
    ArrayValue,
    ArrayNext,
}

struct Frame {
    shape: Shape,
    position: Position,
    key: Option<String>,
    index: usize,
    value: Option<Value>,
}

#[derive(Clone, Copy)]
enum StringState {
    Plain,
    Escape,
    Hex {
        value: u16,
        digits: u8,
        high: Option<u16>,
    },
    LowSlash(u16),
    LowU(u16),
}

struct StringToken {
    is_key: bool,
    retained: Option<String>,
    key: [u8; KEY_BYTES],
    key_len: usize,
    state: StringState,
    utf8: [u8; 4],
    utf8_len: usize,
    utf8_expected: usize,
}

impl StringToken {
    fn new(is_key: bool, retain: bool) -> Self {
        Self {
            is_key,
            retained: retain.then(String::new),
            key: [0; KEY_BYTES],
            key_len: 0,
            state: StringState::Plain,
            utf8: [0; 4],
            utf8_len: 0,
            utf8_expected: 0,
        }
    }
}

#[derive(Clone, Copy)]
enum NumberState {
    Minus,
    Zero,
    Integer,
    Dot,
    Fraction,
    Exponent,
    Sign,
    ExponentDigits,
}

impl NumberState {
    fn accepts_end(self) -> bool {
        matches!(
            self,
            Self::Zero | Self::Integer | Self::Fraction | Self::ExponentDigits
        )
    }

    fn next(self, byte: u8) -> Option<Self> {
        match (self, byte) {
            (Self::Minus, b'0') => Some(Self::Zero),
            (Self::Minus, b'1'..=b'9') => Some(Self::Integer),
            (Self::Integer, b'0'..=b'9') => Some(Self::Integer),
            (Self::Zero | Self::Integer, b'.') => Some(Self::Dot),
            (Self::Dot | Self::Fraction, b'0'..=b'9') => Some(Self::Fraction),
            (Self::Zero | Self::Integer | Self::Fraction, b'e' | b'E') => Some(Self::Exponent),
            (Self::Exponent, b'+' | b'-') => Some(Self::Sign),
            (Self::Exponent | Self::Sign | Self::ExponentDigits, b'0'..=b'9') => {
                Some(Self::ExponentDigits)
            }
            _ => None,
        }
    }
}

enum Token {
    None,
    String(StringToken),
    Number {
        state: NumberState,
        retained: Option<String>,
    },
    Literal {
        expected: &'static [u8],
        offset: usize,
        value: Value,
        retain: bool,
    },
}

/// A worker-local, chunk-fed complete Chat response projector.
///
/// The original bytes belong to an independent raw-evidence tee. This value is
/// only a semantic input to the existing typed and generic endpoint reducers.
/// Malformed/over-budget failures are sticky; no partial projection is returned.
pub struct ChatJsonProjector {
    limit: usize,
    payload_bytes: usize,
    frames: Vec<Frame>,
    token: Token,
    root: Option<Value>,
    started: bool,
    failure: Option<ChatJsonError>,
}

impl ChatJsonProjector {
    /// Use the authored response-allocation envelope, without a wire-length cap.
    pub fn new(limit: usize) -> Self {
        Self {
            limit,
            payload_bytes: 0,
            frames: Vec::new(),
            token: Token::None,
            root: None,
            started: false,
            failure: None,
        }
    }

    /// Conservative semantic-budget charge plus parser and stack storage.
    /// This is not RSS or exact allocator usage; it reuses the existing charge.
    pub fn retained_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            .saturating_add(self.payload_bytes)
            .saturating_add(
                self.frames
                    .capacity()
                    .saturating_mul(std::mem::size_of::<Frame>()),
            )
    }

    fn charge(&mut self, bytes: usize) -> Result<(), ChatJsonError> {
        let next = self
            .payload_bytes
            .checked_add(bytes)
            .ok_or(ChatJsonError::Allocation)?;
        let stack = self
            .frames
            .capacity()
            .checked_mul(std::mem::size_of::<Frame>())
            .ok_or(ChatJsonError::Allocation)?;
        if next
            .checked_add(stack)
            .is_none_or(|total| total > self.limit)
        {
            return Err(ChatJsonError::Allocation);
        }
        self.payload_bytes = next;
        Ok(())
    }

    fn append(&mut self, text: &mut String, bytes: &[u8]) -> Result<(), ChatJsonError> {
        let required = text
            .len()
            .checked_add(bytes.len())
            .ok_or(ChatJsonError::Allocation)?;
        if required > text.capacity() {
            let stack = self
                .frames
                .capacity()
                .checked_mul(std::mem::size_of::<Frame>())
                .ok_or(ChatJsonError::Allocation)?;
            let spare = self
                .limit
                .saturating_sub(self.payload_bytes.saturating_add(stack));
            let maximum = text.capacity().saturating_add(spare);
            if required > maximum {
                return Err(ChatJsonError::Allocation);
            }
            let target = required
                .max(text.capacity().saturating_mul(2).max(8))
                .min(maximum);
            self.charge(target - text.capacity())?;
            text.try_reserve_exact(target - text.len())
                .map_err(|_| ChatJsonError::Allocation)?;
            self.charge(text.capacity().saturating_sub(target))?;
        }
        text.push_str(std::str::from_utf8(bytes).map_err(|_| ChatJsonError::Malformed)?);
        Ok(())
    }

    fn shape(&self) -> Shape {
        let Some(frame) = self.frames.last() else {
            return Shape::Root;
        };
        match frame.position {
            Position::ObjectValue => frame
                .key
                .as_deref()
                .map_or(Shape::Skip, |key| frame.shape.member(key)),
            Position::ArrayFirst | Position::ArrayValue => frame.shape.item(frame.index),
            _ => Shape::Skip,
        }
    }

    fn complete(&mut self, mut value: Option<Value>) -> Result<(), ChatJsonError> {
        // The generic speculative-decoding extractor distinguishes exactly one
        // choice from multiple choices. A single null sentinel preserves that
        // distinction without retaining any later choice's contents or count.
        if value.is_none()
            && self.frames.last().is_some_and(|frame| {
                frame.shape == Shape::Choices
                    && frame.index == 1
                    && frame.value.as_ref().is_some_and(Value::is_array)
            })
        {
            self.charge(VALUE_COST)?;
            value = Some(Value::Null);
        }
        if let Some(frame) = self.frames.last_mut() {
            match frame.position {
                Position::ObjectValue => {
                    if let (Some(Value::Object(map)), Some(key), Some(value)) =
                        (&mut frame.value, frame.key.take(), value)
                    {
                        map.insert(key, value);
                    }
                    frame.key = None;
                    frame.position = Position::ObjectNext;
                }
                Position::ArrayFirst | Position::ArrayValue => {
                    if let (Some(Value::Array(array)), Some(value)) = (&mut frame.value, value) {
                        array
                            .try_reserve_exact(1)
                            .map_err(|_| ChatJsonError::Allocation)?;
                        array.push(value);
                    }
                    frame.index = frame.index.saturating_add(1);
                    frame.position = Position::ArrayNext;
                }
                _ => return Err(ChatJsonError::Malformed),
            }
        } else {
            self.root = value;
        }
        Ok(())
    }

    fn begin_value(&mut self, byte: u8) -> Result<(), ChatJsonError> {
        let shape = self.shape();
        let retain = shape != Shape::Skip;
        self.started = true;
        if retain {
            self.charge(VALUE_COST)?;
        }
        match byte {
            b'{' | b'[' => {
                if self.frames.len() == self.frames.capacity() {
                    let extra = std::mem::size_of::<Frame>();
                    self.charge(extra)?;
                    self.frames
                        .try_reserve_exact(1)
                        .map_err(|_| ChatJsonError::Allocation)?;
                    self.payload_bytes -= extra;
                    self.charge(0)?;
                }
                self.frames.push(Frame {
                    shape,
                    position: if byte == b'{' {
                        Position::ObjectFirst
                    } else {
                        Position::ArrayFirst
                    },
                    key: None,
                    index: 0,
                    value: retain.then(|| {
                        if byte == b'{' {
                            Value::Object(Map::new())
                        } else {
                            Value::Array(Vec::new())
                        }
                    }),
                });
            }
            b'"' => self.token = Token::String(StringToken::new(false, retain)),
            b'-' | b'0'..=b'9' => {
                let state = match byte {
                    b'-' => NumberState::Minus,
                    b'0' => NumberState::Zero,
                    _ => NumberState::Integer,
                };
                let retained = if retain {
                    let mut text = String::new();
                    self.append(&mut text, &[byte])?;
                    Some(text)
                } else {
                    None
                };
                self.token = Token::Number { state, retained };
            }
            b't' | b'f' | b'n' => {
                let (expected, value): (&'static [u8], _) = match byte {
                    b't' => (b"true", Value::Bool(true)),
                    b'f' => (b"false", Value::Bool(false)),
                    _ => (b"null", Value::Null),
                };
                self.token = Token::Literal {
                    expected,
                    offset: 1,
                    value,
                    retain,
                };
            }
            _ => return Err(ChatJsonError::Malformed),
        }
        Ok(())
    }

    fn emit_string(&mut self, token: &mut StringToken, bytes: &[u8]) -> Result<(), ChatJsonError> {
        if token.is_key {
            for &byte in bytes {
                if token.key_len < KEY_BYTES {
                    token.key[token.key_len] = byte;
                }
                token.key_len = token.key_len.saturating_add(1);
            }
        } else if let Some(text) = &mut token.retained {
            self.append(text, bytes)?;
        }
        Ok(())
    }

    fn string_byte(&mut self, token: &mut StringToken, byte: u8) -> Result<bool, ChatJsonError> {
        if token.utf8_expected != 0 {
            if !(0x80..=0xbf).contains(&byte) {
                return Err(ChatJsonError::Malformed);
            }
            token.utf8[token.utf8_len] = byte;
            token.utf8_len += 1;
            if token.utf8_len == token.utf8_expected {
                let raw = token.utf8;
                let bytes = &raw[..token.utf8_len];
                std::str::from_utf8(bytes).map_err(|_| ChatJsonError::Malformed)?;
                token.utf8_expected = 0;
                token.utf8_len = 0;
                self.emit_string(token, bytes)?;
            }
            return Ok(false);
        }
        match token.state {
            StringState::Plain => match byte {
                b'"' => return Ok(true),
                b'\\' => token.state = StringState::Escape,
                0..=0x1f => return Err(ChatJsonError::Malformed),
                0x20..=0x7f => self.emit_string(token, &[byte])?,
                0xc2..=0xf4 => {
                    token.utf8[0] = byte;
                    token.utf8_len = 1;
                    token.utf8_expected = match byte {
                        0xc2..=0xdf => 2,
                        0xe0..=0xef => 3,
                        _ => 4,
                    };
                }
                _ => return Err(ChatJsonError::Malformed),
            },
            StringState::Escape => {
                token.state = StringState::Plain;
                let decoded = match byte {
                    b'"' | b'\\' | b'/' => byte,
                    b'b' => 8,
                    b'f' => 12,
                    b'n' => b'\n',
                    b'r' => b'\r',
                    b't' => b'\t',
                    b'u' => {
                        token.state = StringState::Hex {
                            value: 0,
                            digits: 0,
                            high: None,
                        };
                        return Ok(false);
                    }
                    _ => return Err(ChatJsonError::Malformed),
                };
                self.emit_string(token, &[decoded])?;
            }
            StringState::LowSlash(high) => {
                if byte != b'\\' {
                    return Err(ChatJsonError::Malformed);
                }
                token.state = StringState::LowU(high);
            }
            StringState::LowU(high) => {
                if byte != b'u' {
                    return Err(ChatJsonError::Malformed);
                }
                token.state = StringState::Hex {
                    value: 0,
                    digits: 0,
                    high: Some(high),
                };
            }
            StringState::Hex {
                value,
                digits,
                high,
            } => {
                let digit = (byte as char)
                    .to_digit(16)
                    .ok_or(ChatJsonError::Malformed)? as u16;
                let value = (value << 4) | digit;
                let digits = digits + 1;
                if digits < 4 {
                    token.state = StringState::Hex {
                        value,
                        digits,
                        high,
                    };
                } else if high.is_none() && (0xd800..=0xdbff).contains(&value) {
                    token.state = StringState::LowSlash(value);
                } else {
                    let scalar = if let Some(high) = high {
                        if !(0xdc00..=0xdfff).contains(&value) {
                            return Err(ChatJsonError::Malformed);
                        }
                        0x10000 + (((high as u32 - 0xd800) << 10) | (value as u32 - 0xdc00))
                    } else {
                        value as u32
                    };
                    let scalar = char::from_u32(scalar).ok_or(ChatJsonError::Malformed)?;
                    let mut utf8 = [0; 4];
                    self.emit_string(token, scalar.encode_utf8(&mut utf8).as_bytes())?;
                    token.state = StringState::Plain;
                }
            }
        }
        Ok(false)
    }

    fn finish_key(&mut self, token: StringToken) -> Result<(), ChatJsonError> {
        let frame = self.frames.last().ok_or(ChatJsonError::Malformed)?;
        let key = if token.key_len <= KEY_BYTES {
            let key = std::str::from_utf8(&token.key[..token.key_len])
                .map_err(|_| ChatJsonError::Malformed)?;
            (frame.shape.member(key) != Shape::Skip).then_some(key)
        } else {
            None
        };
        let key = if let Some(key) = key {
            // Replace before reading the next value: duplicate keys are last-wins
            // and do not accumulate an allocation charge for discarded values.
            let old = self
                .frames
                .last_mut()
                .and_then(|frame| frame.value.as_mut())
                .and_then(Value::as_object_mut)
                .and_then(|map| map.remove(key));
            if let Some(old) = old {
                self.payload_bytes = self
                    .payload_bytes
                    .saturating_sub(key.len().saturating_add(value_cost(&old)));
            }
            self.charge(key.len())?;
            let mut owned = String::new();
            owned
                .try_reserve_exact(key.len())
                .map_err(|_| ChatJsonError::Allocation)?;
            owned.push_str(key);
            Some(owned)
        } else {
            None
        };
        let frame = self.frames.last_mut().ok_or(ChatJsonError::Malformed)?;
        frame.key = key;
        frame.position = Position::Colon;
        Ok(())
    }

    fn byte(&mut self, byte: u8) -> Result<(), ChatJsonError> {
        match std::mem::replace(&mut self.token, Token::None) {
            Token::String(mut token) => {
                if self.string_byte(&mut token, byte)? {
                    if token.is_key {
                        self.finish_key(token)?;
                    } else {
                        self.complete(token.retained.map(Value::String))?;
                    }
                } else {
                    self.token = Token::String(token);
                }
                return Ok(());
            }
            Token::Literal {
                expected,
                mut offset,
                value,
                retain,
            } => {
                if expected.get(offset) != Some(&byte) {
                    return Err(ChatJsonError::Malformed);
                }
                offset += 1;
                if offset == expected.len() {
                    self.complete(retain.then_some(value))?;
                } else {
                    self.token = Token::Literal {
                        expected,
                        offset,
                        value,
                        retain,
                    };
                }
                return Ok(());
            }
            Token::Number {
                state,
                mut retained,
            } => {
                if let Some(state) = state.next(byte) {
                    if let Some(text) = &mut retained {
                        self.append(text, &[byte])?;
                    }
                    self.token = Token::Number { state, retained };
                    return Ok(());
                }
                if !state.accepts_end()
                    || !matches!(byte, b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}')
                {
                    return Err(ChatJsonError::Malformed);
                }
                let value = self.number_value(retained)?;
                self.complete(value)?;
            }
            Token::None => {}
        }
        if matches!(byte, b' ' | b'\t' | b'\r' | b'\n') {
            return Ok(());
        }
        let Some(frame) = self.frames.last() else {
            return if self.started {
                Err(ChatJsonError::Malformed)
            } else {
                self.begin_value(byte)
            };
        };
        match frame.position {
            Position::ObjectFirst | Position::ObjectKey => {
                if byte == b'}' && matches!(frame.position, Position::ObjectFirst) {
                    self.end_container(false)
                } else if byte == b'"' {
                    self.token = Token::String(StringToken::new(true, false));
                    Ok(())
                } else {
                    Err(ChatJsonError::Malformed)
                }
            }
            Position::Colon => {
                if byte != b':' {
                    return Err(ChatJsonError::Malformed);
                }
                self.frames
                    .last_mut()
                    .ok_or(ChatJsonError::Malformed)?
                    .position = Position::ObjectValue;
                Ok(())
            }
            Position::ObjectValue | Position::ArrayValue => self.begin_value(byte),
            Position::ArrayFirst => {
                if byte == b']' {
                    self.end_container(true)
                } else {
                    self.begin_value(byte)
                }
            }
            Position::ObjectNext => match byte {
                b'}' => self.end_container(false),
                b',' => {
                    self.frames
                        .last_mut()
                        .ok_or(ChatJsonError::Malformed)?
                        .position = Position::ObjectKey;
                    Ok(())
                }
                _ => Err(ChatJsonError::Malformed),
            },
            Position::ArrayNext => match byte {
                b']' => self.end_container(true),
                b',' => {
                    self.frames
                        .last_mut()
                        .ok_or(ChatJsonError::Malformed)?
                        .position = Position::ArrayValue;
                    Ok(())
                }
                _ => Err(ChatJsonError::Malformed),
            },
        }
    }

    fn end_container(&mut self, array: bool) -> Result<(), ChatJsonError> {
        let frame = self.frames.pop().ok_or(ChatJsonError::Malformed)?;
        let is_array = matches!(frame.position, Position::ArrayFirst | Position::ArrayNext);
        if array != is_array {
            return Err(ChatJsonError::Malformed);
        }
        self.complete(frame.value)
    }

    /// Consume a decoded HTTP-body chunk; Unicode may cross any chunk boundary.
    pub fn push(&mut self, bytes: &[u8]) -> Result<(), ChatJsonError> {
        if let Some(error) = self.failure {
            return Err(error);
        }
        for &byte in bytes {
            if let Err(error) = self.byte(byte) {
                self.failure = Some(error);
                return Err(error);
            }
        }
        Ok(())
    }

    fn number_value(&mut self, retained: Option<String>) -> Result<Option<Value>, ChatJsonError> {
        retained
            .map(|text| {
                self.payload_bytes = self.payload_bytes.saturating_sub(text.capacity());
                serde_json::from_str::<Value>(&text).map_err(|_| ChatJsonError::Malformed)
            })
            .transpose()
    }

    /// Validate EOF and return only the modeled tree, never a raw replacement.
    pub fn finish(mut self) -> Result<Value, ChatJsonError> {
        if let Some(error) = self.failure {
            return Err(error);
        }
        match std::mem::replace(&mut self.token, Token::None) {
            Token::Number { state, retained } => {
                if !state.accepts_end() {
                    return Err(ChatJsonError::Malformed);
                }
                let value = self.number_value(retained)?;
                self.complete(value)?;
            }
            Token::None => {}
            Token::String(_) | Token::Literal { .. } => return Err(ChatJsonError::Malformed),
        }
        if !self.frames.is_empty() {
            return Err(ChatJsonError::Malformed);
        }
        self.root.ok_or(ChatJsonError::Malformed)
    }
}

fn value_cost(value: &Value) -> usize {
    VALUE_COST
        + match value {
            Value::String(text) => text.capacity(),
            Value::Array(values) => values.iter().map(value_cost).sum(),
            Value::Object(values) => values
                .iter()
                .map(|(key, value)| key.len() + value_cost(value))
                .sum(),
            _ => 0,
        }
}

#[cfg(test)]
mod tests {
    use super::{ChatJsonError, ChatJsonProjector};
    use serde_json::{Value, json};

    fn project(bytes: &[u8], chunk: usize, limit: usize) -> Result<Value, ChatJsonError> {
        let mut projector = ChatJsonProjector::new(limit);
        for bytes in bytes.chunks(chunk) {
            projector.push(bytes)?;
        }
        projector.finish()
    }

    #[test]
    fn nested_cache_write_counts_survive_every_chunk_boundary() {
        for details in ["prompt_tokens_details", "input_tokens_details"] {
            for alias in ["cache_write_tokens", "created_cache_tokens"] {
                for count in [0, 7] {
                    let mut body = json!({"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":100,"completion_tokens":3,"total_tokens":103}});
                    body["usage"][details] = json!({});
                    body["usage"][details][alias] = json!(count);
                    let bytes = serde_json::to_vec(&body).unwrap();
                    for chunk in 1..=bytes.len() {
                        let projected = project(&bytes, chunk, 4096).unwrap();
                        assert_eq!(projected, body);
                        let usage = crate::model::exchange::usage::UsageView::from_value(
                            &projected["usage"],
                        )
                        .unwrap();
                        assert_eq!(usage.prompt_cache_write_tokens(), Some(count));
                        assert_eq!(usage.prompt_tokens(), Some(100));
                    }
                }
            }
        }
    }

    #[test]
    fn invalid_nested_cache_writes_remain_present_and_block_fallback() {
        for alias in ["cache_write_tokens", "created_cache_tokens"] {
            for invalid in [
                Value::Null,
                json!(true),
                json!(-1),
                json!(3.0),
                json!("3"),
                json!([]),
                json!({"ignored":7}),
            ] {
                let mut body = json!({"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens_details":{},"input_tokens_details":{"cache_write_tokens":11},"cache_creation_input_tokens":13}});
                body["usage"]["prompt_tokens_details"][alias] = invalid;
                let projected = project(&serde_json::to_vec(&body).unwrap(), 1, 4096).unwrap();
                assert!(
                    projected["usage"]["prompt_tokens_details"]
                        .get(alias)
                        .is_some()
                );
                let usage =
                    crate::model::exchange::usage::UsageView::from_value(&projected["usage"])
                        .unwrap();
                assert_eq!(usage.prompt_cache_write_tokens(), None);
            }
        }
    }

    #[test]
    fn retained_bytes_reports_existing_semantic_and_stack_charge_without_consuming_parser() {
        let mut projector = ChatJsonProjector::new(4096);
        let empty = projector.retained_bytes();
        projector
            .push(br#"{"choices":[{"message":{"content":"modeled"#)
            .unwrap();
        let partial = projector.retained_bytes();
        assert!(partial >= empty + "modeled".len());
        assert_eq!(projector.retained_bytes(), partial);
        projector.push(br#""}}]}"#).unwrap();
        let complete = projector.retained_bytes();
        assert!(complete >= empty + "modeled".len());
        assert!(complete <= empty + 4096);
        assert_eq!(
            projector.finish().unwrap(),
            json!({"choices":[{"message":{"content":"modeled"}}]})
        );
    }

    #[test]
    fn every_chunk_boundary_preserves_unicode_escapes_usage_and_first_choice() {
        let bytes = br#"{"id":"r","choices":[{"index":1,"message":{"content":"a\u0026\ud83d\ude80","tool_calls":[{"id":"c","type":"function","function":{"name":"echo","arguments":"{}"}}]},"finish_reason":null},{"message":{"content":"ignored"}}],"usage":{"prompt_tokens":4,"completion_tokens":6,"total_tokens":10}}"#;
        let mut expected: Value = serde_json::from_slice(bytes).unwrap();
        expected["choices"][1] = Value::Null;
        expected["choices"][0]
            .as_object_mut()
            .unwrap()
            .remove("index");
        for chunk in 1..=bytes.len() {
            assert_eq!(project(bytes, chunk, 16384).unwrap(), expected);
        }
        let utf8 = json!({"choices":[{"message":{"content":"日本語🚀"}}]}).to_string();
        for chunk in 1..=utf8.len() {
            assert_eq!(
                project(utf8.as_bytes(), chunk, 4096).unwrap(),
                serde_json::from_str::<Value>(&utf8).unwrap()
            );
        }
    }

    #[test]
    fn generic_token_ids_and_speculative_statistics_remain_modeled() {
        let body = json!({
            "prompt_token_ids":[1,2],
            "choices":[{"message":{"content":"ok"},"token_ids":[3,4],
                "speculative_decoding":{"mean_acceptance_length":1.5,"num_spec_steps":2,
                    "acceptance_histogram":[1,1],"num_accepted_draft_tokens":1,
                    "num_draft_tokens":2,"draft_acceptance_rate":0.5}}],
            "metrics":{"speculative_decoding":{"total_accepted_draft_tokens":1,
                "total_draft_tokens":2,"acceptance_rate":0.5,"num_spec_steps":2,
                "acceptance_histogram":[1,1]}}
        });
        let projected = project(body.to_string().as_bytes(), 1, 16384).unwrap();
        assert_eq!(projected, body);
        assert_eq!(
            crate::endpoints::spec_decode::extract_spec_decode_stats(&projected),
            crate::endpoints::spec_decode::extract_spec_decode_stats(&body)
        );
        let mut multi = body;
        multi.as_object_mut().unwrap().remove("metrics");
        multi["choices"]
            .as_array_mut()
            .unwrap()
            .push(json!({"message":{"content":"ignored"}}));
        let projected = project(multi.to_string().as_bytes(), 1, 16384).unwrap();
        assert_eq!(projected["choices"][1], Value::Null);
        assert_eq!(
            crate::endpoints::spec_decode::extract_spec_decode_stats(&projected),
            None
        );

        let sglang = json!({
            "choices": [],
            "sglext": {"spec_tokens_details": {
                "spec_accept_length": 2.55,
                "spec_accept_rate": 0.5,
                "spec_num_correct_drafts": 30,
                "spec_num_proposed_drafts": 60,
                "spec_verify_ct": 20,
                "spec_correct_drafts_histogram": [8, 0, 6, 6]
            }}
        });
        let projected = project(sglang.to_string().as_bytes(), 1, 16384).unwrap();
        assert_eq!(projected, sglang);
        assert_eq!(
            crate::endpoints::spec_decode::extract_spec_decode_stats(&projected),
            crate::endpoints::spec_decode::extract_spec_decode_stats(&sglang)
        );
    }

    #[test]
    fn unknown_names_strings_and_nested_values_do_not_charge_wire_bytes() {
        let body = format!(
            "{{\"{}\":{{\"nested\":[null,true,false,12.3e-2,\"{}\"]}},\"choices\":[{{\"message\":{{\"content\":\"ok\"}}}}]}}",
            "long".repeat(10000),
            "metadata".repeat(10000)
        );
        assert_eq!(
            project(body.as_bytes(), 7, 4096).unwrap(),
            json!({"choices":[{"message":{"content":"ok"}}]})
        );
    }

    #[test]
    fn modeled_strings_charge_decoded_bytes_and_duplicate_keys_are_last_wins() {
        let body = format!(
            "{{\"choices\":[{{\"message\":{{\"content\":\"{}\"}}}}]}}",
            "\\u0061".repeat(512)
        );
        assert_eq!(
            project(body.as_bytes(), 1, 4096).unwrap()["choices"][0]["message"]["content"],
            "a".repeat(512)
        );
        let duplicates = br#"{"choices":[{"message":{"content":"old","c\u006fntent":"new"}}],"usage":{"total_tokens":1},"usage":{"total_tokens":2}}"#;
        assert_eq!(
            project(duplicates, 1, 4096).unwrap(),
            json!({"choices":[{"message":{"content":"new"}}],"usage":{"total_tokens":2}})
        );
        let huge = json!({"choices":[{"message":{"content":"x".repeat(8192)}}]}).to_string();
        assert_eq!(
            project(huge.as_bytes(), 17, 4096),
            Err(ChatJsonError::Allocation)
        );
    }

    #[test]
    fn skipped_fields_still_require_valid_json_and_unicode() {
        for bytes in [
            &b"{\"ignored\":01}"[..],
            &b"{\"ignored\":1.}"[..],
            &b"{\"ignored\":1e+}"[..],
            &b"{\"ignored\":[true,]}"[..],
            &b"{\"ignored\":{\"k\":false,}}"[..],
            &b"{\"ignored\":\"\\ud800\"}"[..],
            &b"{\"ignored\":\"\\udc00\"}"[..],
            &b"{\"ignored\":\"\xc0\x80\"}"[..],
            &b"{\"ignored\":\"\xed\xa0\x80\"}"[..],
            &b"{\"ignored\":\"\\q\"}"[..],
            &b"{\"ignored\":\"\x01\"}"[..],
            &b"{}{}"[..],
            &b"{\"ignored\":tru}"[..],
            &b"[1 2]"[..],
            &b"\"unterminated"[..],
            &b"tru"[..],
            &b""[..],
        ] {
            for chunk in 1..=bytes.len().max(1) {
                assert_eq!(
                    project(bytes, chunk, 4096),
                    Err(ChatJsonError::Malformed),
                    "{bytes:?}, chunk={chunk}"
                );
            }
        }
    }
}
