// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded byte-span JSON overlays. Untouched authored bytes are never
//! serialized through a decoded value. Consumers retain their own admission,
//! credential and finite-number policy; errors never include source content.

use std::collections::{BTreeMap, HashSet};
use std::io::{self, Write};

// This module's items are `pub` because other crates consume them:
// `aiperf-results`' `redact_stream` reaches `raw_json::stream`, and `aiperf`,
// `aiperf-eval` and `aiperf-workloads` reach the visitor, limits, error,
// token-kind and bounded-read vocabulary (`visit`, `Visitor`, `KeyToken`,
// `Span`, `DuplicatePolicy`, `RawJsonLimits`, `RawJsonError`, `JsonTokenKind`,
// `bounded_json`). Do not tighten these to `pub(crate)` while any consumer is
// outside this crate.
pub mod stream;

/// The primitive token kind observed by the shared iterative JSON grammar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JsonTokenKind {
    /// A decoded string, including object key occurrences.
    String,
    /// An original JSON number lexeme, not a finite-number assertion.
    Number,
    /// A JSON boolean literal.
    Boolean,
    /// A JSON null literal.
    Null,
}

/// Duplicate-key policy is explicit at each consumer boundary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DuplicatePolicy {
    /// Executable projections reject repeated decoded object keys.
    Refuse,
    /// Display redaction inspects every occurrence, including shadowed members.
    RedactAllOccurrences,
}

pub type Span = (usize, usize);

pub struct KeyToken {
    pub span: Span,
    pub decoded: String,
    pub value: Span,
}

/// Structural selection already decided by an owning authoring policy.
/// Array indices address source positions, never compacted output positions.
#[derive(Clone, Debug)]
pub enum RawJsonSelection {
    /// Preserve the complete selected value's authored bytes.
    Keep,
    /// Rebuild a partial object in policy order, using each decoded key's last occurrence.
    Object(Vec<(String, RawJsonSelection)>),
    /// Rebuild a partial array from the selected source positions, in output order.
    Array(Vec<(usize, RawJsonSelection)>),
}

/// Internal edits are bound to one inspected text, not re-resolved by key name.
#[derive(Clone)]
pub struct Substitution {
    pub span: Span,
    pub encoded: String,
}

pub trait Visitor {
    fn enter_value(&mut self, _path: &[String], _is_string: bool) -> Result<(), RawJsonError> {
        Ok(())
    }

    fn value(
        &mut self,
        _path: &[String],
        _span: Span,
        _string: Option<&str>,
    ) -> Result<(), RawJsonError> {
        Ok(())
    }

    fn object_keys(&mut self, _span: Span, _keys: &[KeyToken]) -> Result<(), RawJsonError> {
        Ok(())
    }

    fn array_values(&mut self, _span: Span, _values: &[Span]) -> Result<(), RawJsonError> {
        Ok(())
    }
}

/// Project admitted raw text using explicit structural selection, not decoded
/// value equality. Only partial-container punctuation is regenerated; selected
/// value tokens and winning key tokens keep their original lexemes.
pub fn project_selected(
    raw: &str,
    selection: &RawJsonSelection,
    limits: RawJsonLimits,
) -> Result<Box<serde_json::value::RawValue>, RawJsonError> {
    inspect_finite(raw, limits)?;
    if matches!(selection, RawJsonSelection::Keep) {
        return serde_json::value::RawValue::from_string(raw.to_owned())
            .map_err(|_| RawJsonError::InvalidData);
    }
    enum Container {
        Object(Vec<KeyToken>),
        Array(Vec<Span>),
    }
    struct Structure(BTreeMap<usize, Container>);
    impl Visitor for Structure {
        fn object_keys(&mut self, span: Span, keys: &[KeyToken]) -> Result<(), RawJsonError> {
            self.0.insert(
                span.0,
                Container::Object(
                    keys.iter()
                        .map(|key| KeyToken {
                            span: key.span,
                            decoded: key.decoded.clone(),
                            value: key.value,
                        })
                        .collect(),
                ),
            );
            Ok(())
        }
        fn array_values(&mut self, span: Span, values: &[Span]) -> Result<(), RawJsonError> {
            self.0.insert(span.0, Container::Array(values.to_vec()));
            Ok(())
        }
    }
    fn append(out: &mut String, text: &str, limit: usize) -> Result<(), RawJsonError> {
        if text.len() > limit.saturating_sub(out.len()) {
            return Err(RawJsonError::Limit);
        }
        out.push_str(text);
        Ok(())
    }
    fn render(
        raw: &str,
        span: Span,
        selected: &RawJsonSelection,
        tree: &Structure,
        out: &mut String,
        limits: RawJsonLimits,
        depth: usize,
    ) -> Result<(), RawJsonError> {
        if depth > limits.max_depth {
            return Err(RawJsonError::Limit);
        }
        match selected {
            RawJsonSelection::Keep => append(out, &raw[span.0..span.1], limits.max_bytes),
            RawJsonSelection::Object(selected) => {
                let Some(Container::Object(keys)) = tree.0.get(&span.0) else {
                    return Err(RawJsonError::SlotMismatch);
                };
                append(out, "{", limits.max_bytes)?;
                let mut seen = HashSet::new();
                for (index, (name, child)) in selected.iter().enumerate() {
                    if !seen.insert(name) {
                        return Err(RawJsonError::SlotMismatch);
                    }
                    let key = keys
                        .iter()
                        .rev()
                        .find(|key| &key.decoded == name)
                        .ok_or(RawJsonError::SlotMismatch)?;
                    if index > 0 {
                        append(out, ",", limits.max_bytes)?;
                    }
                    append(out, &raw[key.span.0..key.span.1], limits.max_bytes)?;
                    append(out, ":", limits.max_bytes)?;
                    render(raw, key.value, child, tree, out, limits, depth + 1)?;
                }
                append(out, "}", limits.max_bytes)
            }
            RawJsonSelection::Array(selected) => {
                let Some(Container::Array(values)) = tree.0.get(&span.0) else {
                    return Err(RawJsonError::SlotMismatch);
                };
                append(out, "[", limits.max_bytes)?;
                let mut previous = None;
                for (index, (source, child)) in selected.iter().enumerate() {
                    if previous.is_some_and(|prior| prior >= *source) {
                        return Err(RawJsonError::SlotMismatch);
                    }
                    previous = Some(*source);
                    if index > 0 {
                        append(out, ",", limits.max_bytes)?;
                    }
                    render(
                        raw,
                        *values.get(*source).ok_or(RawJsonError::SlotMismatch)?,
                        child,
                        tree,
                        out,
                        limits,
                        depth + 1,
                    )?;
                }
                append(out, "]", limits.max_bytes)
            }
        }
    }
    let mut structure = Structure(BTreeMap::new());
    visit(
        raw,
        limits,
        DuplicatePolicy::RedactAllOccurrences,
        &mut structure,
    )?;
    let start = raw.len() - raw.trim_start_matches([' ', '\t', '\r', '\n']).len();
    let end = raw.trim_end_matches([' ', '\t', '\r', '\n']).len();
    let mut out = String::new();
    render(
        raw,
        (start, end),
        selection,
        &structure,
        &mut out,
        limits,
        0,
    )?;
    serde_json::value::RawValue::from_string(out).map_err(|_| RawJsonError::InvalidData)
}

/// Bound serialization before allocating the complete encoded representation.
pub fn bounded_json<T: serde::Serialize + ?Sized>(
    value: &T,
    pretty: bool,
    max_bytes: usize,
) -> Result<String, RawJsonError> {
    struct Bounded {
        bytes: Vec<u8>,
        max_bytes: usize,
    }
    impl Write for Bounded {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if bytes.len() > self.max_bytes.saturating_sub(self.bytes.len()) {
                return Err(io::ErrorKind::FileTooLarge.into());
            }
            self.bytes.extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut writer = Bounded {
        bytes: Vec::new(),
        max_bytes,
    };
    let result = if pretty {
        serde_json::to_writer_pretty(&mut writer, value)
    } else {
        serde_json::to_writer(&mut writer, value)
    };
    result.map_err(|error| {
        if error.is_io() {
            RawJsonError::Limit
        } else {
            RawJsonError::InvalidData
        }
    })?;
    String::from_utf8(writer.bytes).map_err(|_| RawJsonError::InvalidData)
}

pub fn visit(
    raw: &str,
    limits: RawJsonLimits,
    duplicates: DuplicatePolicy,
    visitor: &mut impl Visitor,
) -> Result<(), RawJsonError> {
    if raw.len() > limits.max_bytes {
        return Err(RawJsonError::Limit);
    }
    let mut locator = Locator {
        text: raw,
        pos: 0,
        depth: 0,
        limits,
        duplicates,
    };
    locator.skip_ws();
    locator.walk_value(&mut Vec::new(), visitor)?;
    locator.skip_ws();
    if locator.pos != raw.len() {
        return Err(RawJsonError::InvalidData);
    }
    Ok(())
}

/// Decoding is an admission/inspection oracle, never a serialization authority.
pub fn inspect_finite(raw: &str, limits: RawJsonLimits) -> Result<serde_json::Value, RawJsonError> {
    struct Inspect;
    impl Visitor for Inspect {}
    // Admission permits visiting duplicates without changing any token. Only
    // the later privacy visitor redacts; the decoded parse is the finite oracle.
    visit(
        raw,
        limits,
        DuplicatePolicy::RedactAllOccurrences,
        &mut Inspect,
    )?;
    let mut decoder = serde_json::Deserializer::from_str(raw);
    // The locator has already enforced the caller's explicit nesting budget.
    decoder.disable_recursion_limit();
    let value =
        serde::Deserialize::deserialize(&mut decoder).map_err(|_| RawJsonError::InvalidData)?;
    decoder.end().map_err(|_| RawJsonError::InvalidData)?;
    Ok(value)
}

/// Validate inline authoring JSON without changing any authored bytes. Duplicate
/// decoded object keys, non-finite numbers, and caller-owned limits fail closed.
/// This is not the duplicate policy of external file or native-run raw sources.
/// The decoded finite-number view is inspection only, never an output authority.
pub fn validate_inline_authoring(raw: &str, limits: RawJsonLimits) -> Result<(), RawJsonError> {
    struct Validate;
    impl Visitor for Validate {}
    visit(raw, limits, DuplicatePolicy::Refuse, &mut Validate)?;
    inspect_finite(raw, limits).map(|_| ())
}

pub fn apply_substitutions(
    raw: &str,
    substitutions: &[Substitution],
    limits: RawJsonLimits,
) -> Result<String, RawJsonError> {
    if raw.len() > limits.max_bytes {
        return Err(RawJsonError::Limit);
    }
    let mut edits: Vec<_> = substitutions.iter().collect();
    edits.sort_by_key(|edit| edit.span.0);
    let mut end = 0;
    for edit in &edits {
        let (start, stop) = edit.span;
        if start < end
            || start >= stop
            || stop > raw.len()
            || !raw.is_char_boundary(start)
            || !raw.is_char_boundary(stop)
        {
            return Err(RawJsonError::InvalidData);
        }
        end = stop;
    }
    let mut out = raw.to_owned();
    for edit in edits.into_iter().rev() {
        let next_len = (out.len() - (edit.span.1 - edit.span.0))
            .checked_add(edit.encoded.len())
            .ok_or(RawJsonError::Limit)?;
        if next_len > limits.max_bytes {
            return Err(RawJsonError::Limit);
        }
        out.replace_range(edit.span.0..edit.span.1, &edit.encoded);
    }
    Ok(out)
}

/// Whole-value replacement is only used by the display carrier, never string-slot moves.
pub fn overlay_values(
    raw: &str,
    replacements: &BTreeMap<Vec<String>, String>,
    limits: RawJsonLimits,
) -> Result<String, RawJsonError> {
    struct Values<'a> {
        wanted: BTreeMap<Vec<String>, &'a str>,
        found: Vec<Substitution>,
    }
    impl Visitor for Values<'_> {
        fn value(
            &mut self,
            path: &[String],
            span: Span,
            _: Option<&str>,
        ) -> Result<(), RawJsonError> {
            if let Some(raw) = self.wanted.remove(path) {
                self.found.push(Substitution {
                    span,
                    encoded: raw.to_owned(),
                });
            }
            Ok(())
        }
    }
    let mut visitor = Values {
        wanted: BTreeMap::new(),
        found: Vec::new(),
    };
    for (path, value) in replacements {
        inspect_finite(value, limits)?;
        visitor.wanted.insert(path.clone(), value);
    }
    visit(raw, limits, DuplicatePolicy::Refuse, &mut visitor)?;
    if !visitor.wanted.is_empty() {
        return Err(RawJsonError::SlotMismatch);
    }
    apply_substitutions(raw, &visitor.found, limits)
}

/// Caller-owned input, output and nesting budgets.
#[derive(Clone, Copy, Debug)]
pub struct RawJsonLimits {
    /// Maximum text size in bytes, including substitutions.
    pub max_bytes: usize,
    /// Caller-owned maximum nested object/array count. The locator checks it
    /// before decoding with serde's default 128-level decoder limit disabled.
    /// Serialization has no separate 128-level cap; callers bound view depth.
    pub max_depth: usize,
}

/// Content-free failure from span location or bounded substitution.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum RawJsonError {
    /// Invalid JSON syntax or encoding.
    #[error("invalid raw JSON")]
    InvalidData,
    /// Input, output or nesting exceeded the caller's budget.
    #[error("raw JSON limit exceeded")]
    Limit,
    /// A declared path is invalid/missing or has the wrong token kind.
    #[error("raw JSON slot mismatch")]
    SlotMismatch,
    /// An object has repeated decoded key names.
    #[error("duplicate raw JSON key")]
    DuplicateKeys,
}

/// Replace exactly the declared string-token spans, preserving all other
/// bytes. Spans are original-text byte coordinates spliced in reverse document
/// order, so earlier coordinates never shift.
pub fn overlay_strings(
    raw: &str,
    replacements: &BTreeMap<String, String>,
    limits: RawJsonLimits,
) -> Result<String, RawJsonError> {
    if raw.len() > limits.max_bytes {
        return Err(RawJsonError::Limit);
    }
    struct Strings<'a> {
        wanted: BTreeMap<Vec<String>, &'a str>,
        found: Vec<Substitution>,
        limits: RawJsonLimits,
    }
    impl Visitor for Strings<'_> {
        fn enter_value(&mut self, path: &[String], is_string: bool) -> Result<(), RawJsonError> {
            if self.wanted.contains_key(path) && !is_string {
                return Err(RawJsonError::SlotMismatch);
            }
            Ok(())
        }

        fn value(
            &mut self,
            path: &[String],
            span: Span,
            string: Option<&str>,
        ) -> Result<(), RawJsonError> {
            if let Some(replacement) = self.wanted.remove(path) {
                if string.is_none() {
                    return Err(RawJsonError::SlotMismatch);
                }
                self.found.push(Substitution {
                    span,
                    encoded: bounded_json(replacement, false, self.limits.max_bytes)?,
                });
            }
            Ok(())
        }
    }
    let mut visitor = Strings {
        wanted: BTreeMap::new(),
        found: Vec::new(),
        limits,
    };
    for (pointer, value) in replacements {
        visitor.wanted.insert(parse_pointer(pointer)?, value);
    }
    visit(raw, limits, DuplicatePolicy::Refuse, &mut visitor)?;
    if !visitor.wanted.is_empty() {
        return Err(RawJsonError::SlotMismatch);
    }
    apply_substitutions(raw, &visitor.found, limits)
}

/// Decode a records-local JSON pointer into segments. The empty pointer
/// addresses the whole member (valid only for a bare string token; the locator
/// enforces that), "/" is one empty segment (an empty object key, RFC 6901),
/// and anything without a leading '/' is invalid.
fn parse_pointer(pointer: &str) -> Result<Vec<String>, RawJsonError> {
    if pointer.is_empty() {
        return Ok(Vec::new());
    }
    let rest = pointer
        .strip_prefix('/')
        .ok_or(RawJsonError::SlotMismatch)?;
    Ok(rest
        .split('/')
        .map(|segment| segment.replace("~1", "/").replace("~0", "~"))
        .collect())
}

/// Bounded span-tracking JSON locator over the original text.
struct Locator<'a> {
    text: &'a str,
    pos: usize,
    depth: usize,
    limits: RawJsonLimits,
    duplicates: DuplicatePolicy,
}

impl Locator<'_> {
    fn peek(&self) -> Option<u8> {
        self.text.as_bytes().get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn expect(&mut self, byte: u8) -> Result<(), RawJsonError> {
        if self.peek() == Some(byte) {
            self.pos += 1;
            Ok(())
        } else {
            Err(RawJsonError::InvalidData)
        }
    }

    fn walk_value(
        &mut self,
        path: &mut Vec<String>,
        visitor: &mut impl Visitor,
    ) -> Result<(), RawJsonError> {
        let start = self.pos;
        visitor.enter_value(path, self.peek() == Some(b'"'))?;
        let mut decoded = None;
        match self.peek().ok_or(RawJsonError::InvalidData)? {
            b'{' => self.walk_object(path, visitor)?,
            b'[' => self.walk_array(path, visitor)?,
            b'"' => decoded = Some(self.string_token()?.1),
            b't' => self.literal("true")?,
            b'f' => self.literal("false")?,
            b'n' => self.literal("null")?,
            _ => {
                self.number_token()?;
            }
        }
        visitor.value(path, (start, self.pos), decoded.as_deref())
    }

    fn walk_object(
        &mut self,
        path: &mut Vec<String>,
        visitor: &mut impl Visitor,
    ) -> Result<(), RawJsonError> {
        self.pos += 1;
        self.depth += 1;
        if self.depth > self.limits.max_depth {
            return Err(RawJsonError::Limit);
        }
        let start = self.pos - 1;
        let mut keys = HashSet::new();
        let mut tokens = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return visitor.object_keys((start, self.pos), &tokens);
        }
        loop {
            self.skip_ws();
            let (span, key) = self.string_token()?;
            // The key set exists only to refuse repeated decoded keys, so it is
            // neither built nor hashed on the policy that inspects every
            // occurrence anyway.
            if self.duplicates == DuplicatePolicy::Refuse && !keys.insert(key.clone()) {
                return Err(RawJsonError::DuplicateKeys);
            }
            self.skip_ws();
            self.expect(b':')?;
            self.skip_ws();
            let value_start = self.pos;
            path.push(key.clone());
            self.walk_value(path, visitor)?;
            path.pop();
            tokens.push(KeyToken {
                span,
                decoded: key,
                value: (value_start, self.pos),
            });
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(RawJsonError::InvalidData),
            }
        }
        self.depth -= 1;
        visitor.object_keys((start, self.pos), &tokens)
    }

    fn walk_array(
        &mut self,
        path: &mut Vec<String>,
        visitor: &mut impl Visitor,
    ) -> Result<(), RawJsonError> {
        self.pos += 1;
        self.depth += 1;
        if self.depth > self.limits.max_depth {
            return Err(RawJsonError::Limit);
        }
        let start = self.pos - 1;
        let mut values = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return visitor.array_values((start, self.pos), &values);
        }
        let mut index = 0usize;
        loop {
            self.skip_ws();
            let value_start = self.pos;
            path.push(index.to_string());
            self.walk_value(path, visitor)?;
            path.pop();
            values.push((value_start, self.pos));
            index += 1;
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(RawJsonError::InvalidData),
            }
        }
        self.depth -= 1;
        visitor.array_values((start, self.pos), &values)
    }

    /// Parse one string token; returns the span INCLUDING the quotes and the
    /// decoded value. Span coordinates are byte offsets into the original
    /// text; multibyte characters advance by their UTF-8 length.
    fn string_token(&mut self) -> Result<(Span, String), RawJsonError> {
        let start = self.pos;
        self.expect(b'"')?;
        let mut decoded = String::new();
        loop {
            match self.peek().ok_or(RawJsonError::InvalidData)? {
                b'"' => {
                    self.pos += 1;
                    return Ok(((start, self.pos), decoded));
                }
                b'\\' => {
                    self.pos += 1;
                    let escape = self.peek().ok_or(RawJsonError::InvalidData)?;
                    self.pos += 1;
                    match escape {
                        b'"' => decoded.push('"'),
                        b'\\' => decoded.push('\\'),
                        b'/' => decoded.push('/'),
                        b'b' => decoded.push('\u{0008}'),
                        b'f' => decoded.push('\u{000C}'),
                        b'n' => decoded.push('\n'),
                        b'r' => decoded.push('\r'),
                        b't' => decoded.push('\t'),
                        b'u' => decoded.push(self.unicode_escape()?),
                        _ => return Err(RawJsonError::InvalidData),
                    }
                }
                // Raw control characters are invalid inside a JSON string.
                0x00..=0x1F => return Err(RawJsonError::InvalidData),
                // ASCII decodes to itself, so the common case pushes a char
                // directly instead of re-entering the UTF-8 decoder per byte.
                byte if byte < 0x80 => {
                    decoded.push(char::from(byte));
                    self.pos += 1;
                }
                _ => {
                    let ch = self.text[self.pos..]
                        .chars()
                        .next()
                        .ok_or(RawJsonError::InvalidData)?;
                    decoded.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
    }

    fn unicode_escape(&mut self) -> Result<char, RawJsonError> {
        let hi = self.hex4()?;
        if (0xD800..0xDC00).contains(&hi) {
            self.expect(b'\\')?;
            self.expect(b'u')?;
            let lo = self.hex4()?;
            if !(0xDC00..0xE000).contains(&lo) {
                return Err(RawJsonError::InvalidData);
            }
            let code = 0x10000u32 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
            char::from_u32(code).ok_or(RawJsonError::InvalidData)
        } else if (0xDC00..0xE000).contains(&hi) {
            Err(RawJsonError::InvalidData)
        } else {
            char::from_u32(hi).ok_or(RawJsonError::InvalidData)
        }
    }

    fn hex4(&mut self) -> Result<u32, RawJsonError> {
        let mut value = 0u32;
        for _ in 0..4 {
            let byte = self.peek().ok_or(RawJsonError::InvalidData)?;
            let digit = (byte as char)
                .to_digit(16)
                .ok_or(RawJsonError::InvalidData)?;
            value = value * 16 + digit;
            self.pos += 1;
        }
        Ok(value)
    }

    fn literal(&mut self, word: &'static str) -> Result<(), RawJsonError> {
        if self.text[self.pos..].starts_with(word) {
            self.pos += word.len();
            Ok(())
        } else {
            Err(RawJsonError::InvalidData)
        }
    }

    fn number_token(&mut self) -> Result<Span, RawJsonError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(RawJsonError::InvalidData),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(RawJsonError::InvalidData);
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(RawJsonError::InvalidData);
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        Ok((start, self.pos))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: RawJsonLimits = RawJsonLimits {
        max_bytes: 4096,
        max_depth: 16,
    };

    #[test]
    fn moved_string_overlay_preserves_unrelated_raw_bytes() {
        let raw = r#"[ { "id":18446744073709551617, "n":1e2, "\u006b":"\u0061\/b", "s":"é😀" } ]"#;
        let replacements = BTreeMap::from([("/0/s".to_owned(), "new\nvalue".to_owned())]);
        let text = overlay_strings(raw, &replacements, LIMITS).unwrap();
        assert_eq!(text, raw.replace(r#""é😀""#, r#""new\nvalue""#));
        assert_eq!(overlay_strings(raw, &BTreeMap::new(), LIMITS).unwrap(), raw);
    }

    #[test]
    fn moved_string_overlay_distinguishes_root_empty_key_and_escaped_pointer() {
        for (raw, pointer, expected) in [
            (r#""old""#, "", r#""new""#),
            (r#"{"":"old"}"#, "/", r#"{"":"new"}"#),
            (
                r#"{"a/b":{"~":"old"}}"#,
                "/a~1b/~0",
                r#"{"a/b":{"~":"new"}}"#,
            ),
        ] {
            assert_eq!(
                overlay_strings(
                    raw,
                    &BTreeMap::from([(pointer.to_owned(), "new".to_owned())]),
                    LIMITS
                )
                .unwrap(),
                expected
            );
        }
        for (raw, pointer) in [
            (r#"{"":"old"}"#, ""),
            (r#""old""#, "/"),
            (r#""old""#, "invalid"),
        ] {
            assert_eq!(
                overlay_strings(
                    raw,
                    &BTreeMap::from([(pointer.to_owned(), "new".to_owned())]),
                    LIMITS
                ),
                Err(RawJsonError::SlotMismatch)
            );
        }
    }

    #[test]
    fn selected_subtree_preserves_lexemes_and_compacts_source_array_indices() {
        let raw =
            r#"[0, {"id":18446744073709551617, "drop":"unselected"}, {"id":18446744073709551616}]"#;
        let selection = RawJsonSelection::Array(vec![(
            1,
            RawJsonSelection::Object(vec![("id".to_owned(), RawJsonSelection::Keep)]),
        )]);
        assert_eq!(
            project_selected(raw, &selection, LIMITS).unwrap().get(),
            r#"[{"id":18446744073709551617}]"#
        );
        assert_eq!(
            project_selected(raw, &RawJsonSelection::Keep, LIMITS)
                .unwrap()
                .get(),
            raw
        );
    }

    #[test]
    fn selected_partial_object_uses_last_duplicate_value_and_policy_key_order() {
        let raw = r#"{"a":{"id":0,"drop":"old"},"z":1e2,"\u0061": { "id":18446744073709551617,"drop":"new" }}"#;
        let selection = RawJsonSelection::Object(vec![
            (
                "a".to_owned(),
                RawJsonSelection::Object(vec![("id".to_owned(), RawJsonSelection::Keep)]),
            ),
            ("z".to_owned(), RawJsonSelection::Keep),
        ]);
        assert_eq!(
            project_selected(raw, &selection, LIMITS).unwrap().get(),
            r#"{"\u0061":{"id":18446744073709551617},"z":1e2}"#
        );
        let whole_child = RawJsonSelection::Object(vec![("a".to_owned(), RawJsonSelection::Keep)]);
        assert_eq!(
            project_selected(raw, &whole_child, LIMITS).unwrap().get(),
            r#"{"\u0061":{ "id":18446744073709551617,"drop":"new" }}"#
        );
    }

    #[test]
    fn selected_subtree_refuses_missing_kind_duplicates_nonfinite_and_budgets() {
        for selection in [
            RawJsonSelection::Array(vec![(1, RawJsonSelection::Keep)]),
            RawJsonSelection::Object(vec![("a".to_owned(), RawJsonSelection::Keep)]),
        ] {
            assert!(project_selected("[]", &selection, LIMITS).is_err());
        }
        let repeated = RawJsonSelection::Object(vec![
            ("a".to_owned(), RawJsonSelection::Keep),
            ("a".to_owned(), RawJsonSelection::Keep),
        ]);
        assert!(project_selected(r#"{"a":1}"#, &repeated, LIMITS).is_err());
        let descending = RawJsonSelection::Array(vec![
            (1, RawJsonSelection::Keep),
            (0, RawJsonSelection::Keep),
        ]);
        assert!(project_selected("[1,2]", &descending, LIMITS).is_err());
        assert_eq!(
            project_selected("1e400", &RawJsonSelection::Keep, LIMITS).unwrap_err(),
            RawJsonError::InvalidData
        );
        assert_eq!(
            project_selected(
                "[[[]]]",
                &RawJsonSelection::Keep,
                RawJsonLimits {
                    max_depth: 2,
                    ..LIMITS
                }
            )
            .unwrap_err(),
            RawJsonError::Limit
        );
        assert_eq!(
            project_selected(
                "[123456789]",
                &RawJsonSelection::Keep,
                RawJsonLimits {
                    max_bytes: 5,
                    ..LIMITS
                }
            )
            .unwrap_err(),
            RawJsonError::Limit
        );
    }

    #[test]
    fn moved_string_overlay_refuses_duplicates_nonstrings_and_missing_slots() {
        for raw in [r#"{"a":"one","\u0061":"two"}"#, r#"{"a":"one","a":"two"}"#] {
            assert_eq!(
                overlay_strings(
                    raw,
                    &BTreeMap::from([("/a".to_owned(), "x".to_owned())]),
                    LIMITS
                ),
                Err(RawJsonError::DuplicateKeys)
            );
        }
        for raw in [
            r#"{"a":1}"#,
            r#"{"a":null}"#,
            r#"{"a":[]}"#,
            r#"{"a":{}}"#,
            r#"{"b":"x"}"#,
        ] {
            assert_eq!(
                overlay_strings(
                    raw,
                    &BTreeMap::from([("/a".to_owned(), "x".to_owned())]),
                    LIMITS
                ),
                Err(RawJsonError::SlotMismatch)
            );
        }
    }

    #[test]
    fn moved_locator_rejects_malformed_escapes_numbers_and_utf8_boundaries() {
        for raw in [
            r#""\uD800""#,
            r#""\uDC00""#,
            r#""\uD800\u0000""#,
            r#""\x""#,
            "\"\n\"",
            "01",
            "1.",
            "1e",
            "[1,]",
            "{}x",
            "[true false]",
        ] {
            assert_eq!(
                overlay_strings(raw, &BTreeMap::new(), LIMITS),
                Err(RawJsonError::InvalidData),
                "{raw:?}"
            );
        }
        let raw = r#""é""#;
        assert_eq!(
            apply_substitutions(
                raw,
                &[Substitution {
                    span: (2, 3),
                    encoded: "x".to_owned()
                }],
                LIMITS
            ),
            Err(RawJsonError::InvalidData)
        );
    }

    #[test]
    fn moved_locator_enforces_input_output_and_depth_budgets() {
        let limits = RawJsonLimits {
            max_bytes: 8,
            max_depth: 2,
        };
        assert_eq!(
            overlay_strings(r#""1234567""#, &BTreeMap::new(), limits),
            Err(RawJsonError::Limit)
        );
        assert_eq!(
            overlay_strings("[[[]]]", &BTreeMap::new(), limits),
            Err(RawJsonError::Limit)
        );
        assert_eq!(
            overlay_strings(
                r#""x""#,
                &BTreeMap::from([("".to_owned(), "long replacement".to_owned())]),
                limits
            ),
            Err(RawJsonError::Limit)
        );
        assert_eq!(
            overlay_strings("[[]]", &BTreeMap::new(), limits).unwrap(),
            "[[]]"
        );
    }

    #[test]
    fn configured_depth_not_serde_decoder_default_controls_admission() {
        let depth = 130;
        let raw = format!("{}0{}", "[".repeat(depth), "]".repeat(depth));
        let limits = RawJsonLimits {
            max_bytes: 4096,
            max_depth: depth,
        };
        // serde's default recursion cap belongs to its decoder, not serializer.
        assert!(serde_json::from_str::<serde_json::Value>(&raw).is_err());
        let decoded = inspect_finite(&raw, limits).unwrap();
        assert_eq!(
            bounded_json(&decoded, false, limits.max_bytes).unwrap(),
            raw
        );
        assert_eq!(
            inspect_finite(
                &raw,
                RawJsonLimits {
                    max_depth: 128,
                    ..limits
                }
            ),
            Err(RawJsonError::Limit)
        );
        assert_eq!(
            inspect_finite("1e400", limits),
            Err(RawJsonError::InvalidData)
        );
        assert_eq!(
            RawJsonError::SlotMismatch.to_string(),
            "raw JSON slot mismatch"
        );
    }

    #[test]
    fn executable_validation_preserves_wide_tokens_and_rejects_nonfinite_duplicates_and_limits() {
        let raw = r#"[18446744073709551616,18446744073709551617,{"é":"\\u0061"}]"#;
        validate_inline_authoring(raw, LIMITS).unwrap();
        let escaped_duplicate = format!(r#"{{"x":1,"{}u0078":2}}"#, char::from(92));
        for duplicate in [r#"{"x":1,"x":2}"#, escaped_duplicate.as_str()] {
            assert_eq!(
                validate_inline_authoring(duplicate, LIMITS),
                Err(RawJsonError::DuplicateKeys)
            );
        }
        assert_eq!(
            validate_inline_authoring("[1e999]", LIMITS),
            Err(RawJsonError::InvalidData)
        );
        assert_eq!(
            validate_inline_authoring(
                raw,
                RawJsonLimits {
                    max_bytes: raw.len() - 1,
                    ..LIMITS
                }
            ),
            Err(RawJsonError::Limit)
        );
        assert_eq!(
            validate_inline_authoring(
                "[[0]]",
                RawJsonLimits {
                    max_depth: 1,
                    ..LIMITS
                }
            ),
            Err(RawJsonError::Limit)
        );
    }

    #[test]
    fn whole_value_overlay_is_explicit_and_rejects_overlap() {
        let raw = r#"{"a":{"b":"x"},"tail":1e2}"#;
        let edits = BTreeMap::from([(vec!["a".to_owned()], "[ 18446744073709551617 ]".to_owned())]);
        assert_eq!(
            overlay_values(raw, &edits, LIMITS).unwrap(),
            r#"{"a":[ 18446744073709551617 ],"tail":1e2}"#
        );
        let overlapping = BTreeMap::from([
            (vec!["a".to_owned()], "[]".to_owned()),
            (vec!["a".to_owned(), "b".to_owned()], "null".to_owned()),
        ]);
        assert_eq!(
            overlay_values(raw, &overlapping, LIMITS),
            Err(RawJsonError::InvalidData)
        );
        assert_eq!(
            inspect_finite("1e400", LIMITS),
            Err(RawJsonError::InvalidData)
        );
        assert_eq!(
            inspect_finite(r#"{"a":1e400,"a":1}"#, LIMITS),
            Err(RawJsonError::InvalidData)
        );
    }
}
