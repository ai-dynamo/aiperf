// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit caller-owned structural token policy. This generic inspection view
//! supplies no artifact schema, credential exemption or execution authority.

use std::fs::File;
use std::io::{self, Read};

use aiperf_core::fsio::raw_json::JsonTokenKind;
use aiperf_core::fsio::raw_json::stream::{Arena, Parser, Slice, Span, StringToken, invalid};

/// A private decoded string or original primitive lexeme, read positionally.
/// It never owns or reopens a pathname and deliberately implements no Debug.
#[derive(Clone, Copy)]
pub struct JsonTokenText<'a> {
    file: &'a File,
    span: Span,
}

impl JsonTokenText<'_> {
    /// Exact UTF-8 comparison without allocating a record or token-sized buffer.
    pub fn matches(&self, expected: &str) -> io::Result<bool> {
        if self.span.length != expected.len() as u64 {
            return Ok(false);
        }
        self.starts_with(expected)
    }

    /// Compare a caller-selected prefix without retaining the private suffix.
    pub fn starts_with(&self, expected: &str) -> io::Result<bool> {
        if self.span.length < expected.len() as u64 {
            return Ok(false);
        }
        let mut reader = self.reader()?;
        let mut offset = 0;
        let mut buffer = [0; 4096];
        while offset < expected.len() {
            let count = buffer.len().min(expected.len() - offset);
            reader.read_exact(&mut buffer[..count])?;
            if expected.as_bytes().get(offset..offset + count) != Some(&buffer[..count]) {
                return Ok(false);
            }
            offset += count;
        }
        Ok(true)
    }

    /// The complete original value; callers own any interpretation/retention.
    pub fn reader(&self) -> io::Result<impl Read + '_> {
        Slice::new(
            self.file,
            self.span.start,
            self.span
                .start
                .checked_add(self.span.length)
                .ok_or_else(invalid)?,
        )
    }
}

/// One occurrence from the shared iterative grammar. Container IDs are original
/// byte offsets, not native identifiers, provenance or admitted resources.
pub struct JsonProjectionToken<'a> {
    /// Dense document ordinal within this qualified projection segment, from one.
    pub document: u64,
    /// Original root value offset within the held input.
    pub root: u64,
    /// Current container depth; root-object members have depth zero.
    pub depth: u64,
    /// The immediate object, absent for array/root scalar occurrences.
    pub object: Option<u64>,
    /// The current container's immediate parent, including array parents.
    pub parent: Option<u64>,
    /// Object field whose value is the current container, when applicable.
    pub container_key: Option<JsonTokenText<'a>>,
    /// Current field for a primitive/string value; absent for key occurrences.
    pub value_key: Option<JsonTokenText<'a>>,
    /// Whether this occurrence is an object key.
    pub is_key: bool,
    /// Grammar kind, not a schema or finite-number claim.
    pub kind: JsonTokenKind,
    /// Decoded string bytes or the original number/boolean/null lexeme.
    pub value: JsonTokenText<'a>,
    ancestors: &'a File,
    arena: &'a File,
}

impl<'a> JsonProjectionToken<'a> {
    /// Match the complete path to this occurrence's container. Object edges
    /// match decoded field names; `None` means an array-element edge. The root
    /// container has the empty path. Ancestors use the original disk stack,
    /// without allocating a depth-sized path or introducing a nesting limit.
    pub fn matches_path(&self, path: &[Option<&str>]) -> io::Result<bool> {
        if path.len() as u64 != self.depth {
            return Ok(false);
        }
        for (index, expected) in path.iter().enumerate() {
            let (is_object, span) = Parser::ancestor_field(self.ancestors, index as u64)?;
            match (is_object, expected) {
                (false, None) => {}
                (true, Some(name))
                    if (JsonTokenText {
                        file: self.arena,
                        span,
                    })
                    .matches(name)? => {}
                _ => return Ok(false),
            }
        }
        Ok(true)
    }

    pub(super) fn new(
        input: &'a File,
        arena: &'a Arena,
        ancestors: &'a File,
        token: &StringToken,
    ) -> Self {
        let text = |span| JsonTokenText {
            file: &arena.file,
            span,
        };
        Self {
            ancestors,
            arena: &arena.file,
            document: token.document,
            root: token.root,
            depth: token.depth,
            object: token.object,
            parent: token.parent,
            container_key: token.container_key.map(text),
            value_key: token.value_key.map(text),
            is_key: token.is_key,
            kind: token.kind,
            value: if token.kind == JsonTokenKind::String {
                text(token.decoded)
            } else {
                JsonTokenText {
                    file: input,
                    span: token.raw,
                }
            },
        }
    }
}

/// An owning policy's decision for one string occurrence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JsonTokenAction {
    /// Apply the complete generic credential matcher.
    Redact,
    /// Retain the original token spelling, including escapes.
    Keep,
    /// Replace a non-key string with a caller-owned structural constant. Dynamic
    /// source suffixes must not be retained in that constant. Key replacement is
    /// rejected so original name reservation/collision handling stays authoritative.
    ReplaceStatic(&'static str),
}

/// Explicit opt-in policy for an owning artifact reader/projector. Inspection
/// precedes preservation decisions over the SAME validated source. Implementers
/// must scope decisions to actual source-established event/field roles; dynamic
/// keys/text still require full masking. No policy is selected by format/name.
///
/// Inputs are private. Errors/diagnostics must never contain source values.
/// Segment hooks may repeat under Detect; document ordinals restart per segment.
/// Implementers own bounded working memory/private spill and deterministic,
/// repeatable decisions, including every duplicate occurrence.
pub trait JsonTokenPolicy {
    /// Start inspecting one qualified JSON/JSONL segment.
    fn begin(&mut self) -> io::Result<()> {
        Ok(())
    }
    /// Observe every key/string and primitive, without changing source bytes.
    fn inspect(&mut self, token: &JsonProjectionToken<'_>) -> io::Result<()>;
    /// Complete inspection before any preservation decision is applied.
    fn finish(&mut self) -> io::Result<()> {
        Ok(())
    }
    /// Select the action for this exact string/key occurrence. This is never
    /// called for numeric/boolean/null values, which the generic projector
    /// already retains as grammar primitives.
    fn action(&mut self, token: &JsonProjectionToken<'_>) -> io::Result<JsonTokenAction>;
}
