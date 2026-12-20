// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Held-slice JSON token inspection without record, string or nesting allocations.
//!
//! The items here are `pub` because `redact_stream` — which lives in
//! `aiperf-results` (`report::io::redact_stream`) — is the consumer of this
//! grammar, in a different crate. `InvalidSyntax`, `Frame` and `Stack` stay
//! private: nothing outside this file names them. Cross-crate consumers require
//! public visibility for the shared grammar items.

use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom, Write};

use super::JsonTokenKind;
use crate::fsio::artifact_file::read_held_at;

#[derive(Debug, thiserror::Error)]
#[error("invalid projected JSON syntax")]
struct InvalidSyntax;

pub fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, InvalidSyntax)
}

pub fn is_invalid_syntax(error: &io::Error) -> bool {
    error
        .get_ref()
        .is_some_and(|cause| cause.is::<InvalidSyntax>())
}

/// A bounded positional reader never advances the original held file's cursor.
pub struct Slice<'a> {
    file: &'a File,
    position: u64,
    end: u64,
}

impl<'a> Slice<'a> {
    pub fn new(file: &'a File, position: u64, end: u64) -> io::Result<Self> {
        if position > end {
            return Err(invalid());
        }
        Ok(Self {
            file,
            position,
            end,
        })
    }
}

impl Read for Slice<'_> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let count = bytes
            .len()
            .min((self.end - self.position).min(usize::MAX as u64) as usize);
        if count == 0 {
            return Ok(0);
        }
        let read = read_held_at(self.file, &mut bytes[..count], self.position)?;
        if read == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        self.position += read as u64;
        Ok(read)
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Span {
    pub start: u64,
    pub length: u64,
}

/// Append-only private storage. Reads are positional, including while appending.
pub struct Arena {
    pub file: File,
    pub end: u64,
    buffer: Vec<u8>,
}

impl Arena {
    pub fn new(mut file: File) -> io::Result<Self> {
        if file.metadata()?.len() != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "spill must be empty",
            ));
        }
        file.seek(SeekFrom::Start(0))?;
        Ok(Self {
            file,
            end: 0,
            buffer: Vec::with_capacity(8192),
        })
    }

    pub fn flush(&mut self) -> io::Result<()> {
        self.file
            .seek(SeekFrom::Start(self.end - self.buffer.len() as u64))?;
        self.file.write_all(&self.buffer)?;
        self.buffer.clear();
        Ok(())
    }

    pub fn append(&mut self, bytes: &[u8]) -> io::Result<()> {
        if self.buffer.len() + bytes.len() > 8192 {
            self.flush()?;
        }
        if bytes.len() > 8192 {
            self.file.seek(SeekFrom::Start(self.end))?;
            self.file.write_all(bytes)?;
        } else {
            self.buffer.extend_from_slice(bytes);
        }
        self.end = self
            .end
            .checked_add(bytes.len() as u64)
            .ok_or_else(invalid)?;
        Ok(())
    }

    pub fn reader(&self, span: Span) -> io::Result<BufReader<Slice<'_>>> {
        Ok(BufReader::new(Slice::new(
            &self.file,
            span.start,
            span.start + span.length,
        )?))
    }

    pub fn equal(&self, left: Span, right: Span) -> io::Result<bool> {
        if left.length != right.length {
            return Ok(false);
        }
        // `Slice` already fills the caller's whole buffer from one positional
        // read, so buffering it again would only add two allocations and a
        // copy layer per comparison.
        let mut a = Slice::new(&self.file, left.start, left.start + left.length)?;
        let mut b = Slice::new(&self.file, right.start, right.start + right.length)?;
        let mut ab = [0; 8192];
        let mut bb = [0; 8192];
        loop {
            let count = a.read(&mut ab)?;
            if count == 0 {
                return Ok(true);
            }
            b.read_exact(&mut bb[..count])?;
            if ab[..count] != bb[..count] {
                return Ok(false);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Frame {
    object: bool,
    state: u8,
    start: u64,
    parent: Option<u64>,
    parent_is_object: bool,
    parent_key: Span,
    key: Span,
}

/// The parser holds just the current frame; ancestors live in a private file.
struct Stack {
    file: File,
    depth: u64,
}

impl Stack {
    const WIDTH: u64 = 51;

    fn push(&mut self, frame: Frame) -> io::Result<()> {
        // One frame is one record: assembling it first turns the seven small
        // writes a container transition would otherwise issue into a single write.
        let mut record = [0u8; Self::WIDTH as usize];
        record[0] = u8::from(frame.object);
        record[1] = frame.state;
        record[2] = u8::from(frame.parent_is_object);
        for (slot, word) in record[3..].as_chunks_mut::<8>().0.iter_mut().zip([
            frame.start,
            frame.parent.unwrap_or(u64::MAX),
            frame.parent_key.start,
            frame.parent_key.length,
            frame.key.start,
            frame.key.length,
        ]) {
            slot.copy_from_slice(&word.to_le_bytes());
        }
        self.file.seek(SeekFrom::Start(
            self.depth.checked_mul(Self::WIDTH).ok_or_else(invalid)?,
        ))?;
        self.file.write_all(&record)?;
        self.depth += 1;
        Ok(())
    }
    pub(crate) fn field(file: &File, index: u64) -> io::Result<(bool, Span)> {
        let start = index.checked_mul(Self::WIDTH).ok_or_else(invalid)?;
        let mut reader = Slice::new(
            file,
            start,
            start.checked_add(Self::WIDTH).ok_or_else(invalid)?,
        )?;
        let mut bytes = [0; Self::WIDTH as usize];
        reader.read_exact(&mut bytes)?;
        let mut offset = [0; 8];
        offset.copy_from_slice(&bytes[35..43]);
        let mut length = [0; 8];
        length.copy_from_slice(&bytes[43..51]);
        Ok((
            bytes[0] != 0,
            Span {
                start: u64::from_le_bytes(offset),
                length: u64::from_le_bytes(length),
            },
        ))
    }

    fn pop(&mut self) -> io::Result<Option<Frame>> {
        if self.depth == 0 {
            return Ok(None);
        }
        self.depth -= 1;
        self.file.seek(SeekFrom::Start(
            self.depth.checked_mul(Self::WIDTH).ok_or_else(invalid)?,
        ))?;
        // The mirror of `push`: one record per frame, so a pop is one read.
        let mut record = [0u8; Self::WIDTH as usize];
        self.file.read_exact(&mut record)?;
        let mut words = [0u64; 6];
        for (word, slot) in words.iter_mut().zip(record[3..].as_chunks::<8>().0) {
            *word = u64::from_le_bytes(*slot);
        }
        Ok(Some(Frame {
            object: record[0] != 0,
            state: record[1],
            parent_is_object: record[2] != 0,
            start: words[0],
            parent: (words[1] != u64::MAX).then_some(words[1]),
            parent_key: Span {
                start: words[2],
                length: words[3],
            },
            key: Span {
                start: words[4],
                length: words[5],
            },
        }))
    }
}

/// Plain string bytes are copied to the arena in runs of at most this many
/// bytes, so the append bookkeeping is paid once per run instead of per byte.
const PLAIN_RUN: usize = 64;

/// Copy a pending run of plain string bytes to the arena and clear it.
fn flush_plain(arena: &mut Arena, run: &[u8; PLAIN_RUN], run_len: &mut usize) -> io::Result<()> {
    if *run_len != 0 {
        arena.append(&run[..*run_len])?;
        *run_len = 0;
    }
    Ok(())
}

pub struct StringToken {
    pub raw: Span,
    pub decoded: Span,
    pub object: Option<u64>,
    pub is_key: bool,
    pub kind: JsonTokenKind,
    pub document: u64,
    pub root: u64,
    pub depth: u64,
    pub parent: Option<u64>,
    pub container_key: Option<Span>,
    pub value_key: Option<Span>,
}

pub struct Parser<'a> {
    input: BufReader<Slice<'a>>,
    position: u64,
    look: Option<u8>,
    stack: Stack,
    frame: Option<Frame>,
    roots: u64,
    root: u64,
    lines: bool,
    separated: bool,
    line_start: u64,
}

impl<'a> Parser<'a> {
    pub fn new(
        input: &'a File,
        offset: u64,
        length: u64,
        stack: File,
        lines: bool,
    ) -> io::Result<Self> {
        let end = offset.checked_add(length).ok_or_else(invalid)?;
        if stack.metadata()?.len() != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "spill must be empty",
            ));
        }
        Ok(Self {
            input: BufReader::new(Slice::new(input, offset, end)?),
            position: offset,
            look: None,
            stack: Stack {
                file: stack,
                depth: 0,
            },
            frame: None,
            roots: 0,
            root: offset,
            lines,
            separated: false,
            line_start: offset,
        })
    }
    pub fn ancestors(&self) -> &File {
        &self.stack.file
    }

    pub fn ancestor_field(file: &File, index: u64) -> io::Result<(bool, Span)> {
        Stack::field(file, index)
    }

    fn peek(&mut self) -> io::Result<Option<u8>> {
        if self.look.is_none() {
            let mut byte = [0];
            if self.input.read(&mut byte)? != 0 {
                self.look = Some(byte[0]);
            }
        }
        Ok(self.look)
    }
    fn take(&mut self) -> io::Result<u8> {
        let byte = self.peek()?.ok_or_else(invalid)?;
        self.look = None;
        self.position += 1;
        Ok(byte)
    }
    fn whitespace(&mut self) -> io::Result<()> {
        while let Some(byte @ (b' ' | b'\t' | b'\r' | b'\n')) = self.peek()? {
            if byte == b'\n' {
                if self.lines && (self.frame.is_some() || self.roots == 0 || self.separated) {
                    return Err(invalid());
                }
                self.separated = true;
                self.line_start = self.position + 1;
            }
            self.take()?;
        }
        Ok(())
    }
    fn hex(&mut self) -> io::Result<u16> {
        let mut value = 0;
        for _ in 0..4 {
            let digit = match self.take()? {
                b @ b'0'..=b'9' => b - b'0',
                b @ b'a'..=b'f' => b - b'a' + 10,
                b @ b'A'..=b'F' => b - b'A' + 10,
                _ => return Err(invalid()),
            };
            value = value * 16 + u16::from(digit);
        }
        Ok(value)
    }
    fn string(&mut self, arena: &mut Arena, is_key: bool) -> io::Result<StringToken> {
        let start = self.position;
        let decoded_start = arena.end;
        if self.take()? != b'"' {
            return Err(invalid());
        }
        // Printable ASCII decodes to itself, so it is collected into a small run
        // and appended in one call; escapes and multi-byte code points flush the
        // run first, which keeps the arena byte order identical.
        let mut run = [0u8; PLAIN_RUN];
        let mut run_len = 0usize;
        loop {
            let byte = self.take()?;
            if (0x20..=0x7f).contains(&byte) && byte != b'"' && byte != b'\\' {
                if run_len == PLAIN_RUN {
                    flush_plain(arena, &run, &mut run_len)?;
                }
                run[run_len] = byte;
                run_len += 1;
                continue;
            }
            flush_plain(arena, &run, &mut run_len)?;
            match byte {
                b'"' => break,
                0..=0x1f => return Err(invalid()),
                b'\\' => match self.take()? {
                    b'"' => arena.append(b"\"")?,
                    b'\\' => arena.append(b"\\")?,
                    b'/' => arena.append(b"/")?,
                    b'b' => arena.append(&[8])?,
                    b'f' => arena.append(&[12])?,
                    b'n' => arena.append(b"\n")?,
                    b'r' => arena.append(b"\r")?,
                    b't' => arena.append(b"\t")?,
                    b'u' => {
                        let first = self.hex()?;
                        let code = if (0xd800..=0xdbff).contains(&first) {
                            if self.take()? != b'\\' || self.take()? != b'u' {
                                return Err(invalid());
                            }
                            let second = self.hex()?;
                            if !(0xdc00..=0xdfff).contains(&second) {
                                return Err(invalid());
                            }
                            0x10000 + ((u32::from(first) - 0xd800) << 10) + u32::from(second)
                                - 0xdc00
                        } else {
                            u32::from(first)
                        };
                        let character = char::from_u32(code).ok_or_else(invalid)?;
                        let mut bytes = [0; 4];
                        arena.append(character.encode_utf8(&mut bytes).as_bytes())?;
                    }
                    _ => return Err(invalid()),
                },
                _ => {
                    let count = match byte {
                        0xc2..=0xdf => 2,
                        0xe0..=0xef => 3,
                        0xf0..=0xf4 => 4,
                        _ => return Err(invalid()),
                    };
                    let mut bytes = [0; 4];
                    bytes[0] = byte;
                    for item in &mut bytes[1..count] {
                        *item = self.take()?;
                    }
                    std::str::from_utf8(&bytes[..count]).map_err(|_| invalid())?;
                    arena.append(&bytes[..count])?;
                }
            }
        }
        arena.flush()?;
        Ok(self.token(
            start,
            Span {
                start: decoded_start,
                length: arena.end - decoded_start,
            },
            is_key,
            JsonTokenKind::String,
        ))
    }

    fn token(&self, start: u64, decoded: Span, is_key: bool, kind: JsonTokenKind) -> StringToken {
        let object = self.frame.filter(|frame| frame.object);
        StringToken {
            raw: Span {
                start,
                length: self.position - start,
            },
            decoded,
            object: object.map(|frame| frame.start),
            is_key,
            kind,
            document: self.roots,
            root: self.root,
            depth: self.stack.depth,
            parent: self.frame.and_then(|frame| frame.parent),
            container_key: self
                .frame
                .filter(|frame| frame.parent.is_some() && frame.parent_is_object)
                .map(|frame| frame.parent_key),
            value_key: object.filter(|_| !is_key).map(|frame| frame.key),
        }
    }
    fn number(&mut self) -> io::Result<()> {
        if self.peek()? == Some(b'-') {
            self.take()?;
        }
        match self.take()? {
            b'0' => {}
            b'1'..=b'9' => {
                while matches!(self.peek()?, Some(b'0'..=b'9')) {
                    self.take()?;
                }
            }
            _ => return Err(invalid()),
        }
        if self.peek()? == Some(b'.') {
            self.take()?;
            if !matches!(self.peek()?, Some(b'0'..=b'9')) {
                return Err(invalid());
            }
            while matches!(self.peek()?, Some(b'0'..=b'9')) {
                self.take()?;
            }
        }
        if matches!(self.peek()?, Some(b'e' | b'E')) {
            self.take()?;
            if matches!(self.peek()?, Some(b'+' | b'-')) {
                self.take()?;
            }
            if !matches!(self.peek()?, Some(b'0'..=b'9')) {
                return Err(invalid());
            }
            while matches!(self.peek()?, Some(b'0'..=b'9')) {
                self.take()?;
            }
        }
        Ok(())
    }
    pub fn documents(&self) -> u64 {
        self.roots
    }

    /// Return each string occurrence; validate all intervening grammar iteratively.
    pub fn next(&mut self, arena: &mut Arena) -> io::Result<Option<StringToken>> {
        self.next_inner(arena, false)
    }

    /// The same grammar also exposes primitive occurrences for an explicitly
    /// selected projection policy. No second parser or container allocation.
    pub fn next_token(&mut self, arena: &mut Arena) -> io::Result<Option<StringToken>> {
        self.next_inner(arena, true)
    }

    fn next_inner(
        &mut self,
        arena: &mut Arena,
        primitives: bool,
    ) -> io::Result<Option<StringToken>> {
        loop {
            self.whitespace()?;
            if let Some(frame) = self.frame {
                let close = if frame.object { b'}' } else { b']' };
                match frame.state {
                    0 | 4 if self.peek()? == Some(close) && frame.state == 0 => {
                        self.take()?;
                        self.frame = self.stack.pop()?;
                        continue;
                    }
                    0 | 4 if frame.object => {
                        let token = self.string(arena, true)?;
                        if let Some(frame) = self.frame.as_mut() {
                            frame.state = 1;
                            frame.key = token.decoded;
                        }
                        return Ok(Some(token));
                    }
                    1 => {
                        if self.take()? != b':' {
                            return Err(invalid());
                        }
                        if let Some(frame) = self.frame.as_mut() {
                            frame.state = 2;
                        }
                        continue;
                    }
                    3 => {
                        match self.take()? {
                            byte if byte == close => {
                                self.frame = self.stack.pop()?;
                            }
                            b',' => {
                                if let Some(frame) = self.frame.as_mut() {
                                    frame.state = 4;
                                }
                            }
                            _ => return Err(invalid()),
                        }
                        continue;
                    }
                    _ => {}
                }
            } else {
                if self.peek()?.is_none() {
                    if (self.roots == 0 && (!self.lines || self.position != self.line_start))
                        || (self.lines && self.separated && self.position != self.line_start)
                    {
                        return Err(invalid());
                    }
                    return Ok(None);
                }
                if self.roots != 0 && (!self.lines || !self.separated) {
                    return Err(invalid());
                }
                self.roots += 1;
                self.root = self.position;
                self.separated = false;
            }
            if let Some(frame) = self.frame.as_mut() {
                frame.state = 3;
            }
            let start = self.position;
            match self.peek()?.ok_or_else(invalid)? {
                b'{' | b'[' => {
                    let object = self.take()? == b'{';
                    if let Some(frame) = self.frame {
                        self.stack.push(frame)?;
                    }
                    self.frame = Some(Frame {
                        object,
                        state: 0,
                        start,
                        parent: self.frame.map(|frame| frame.start),
                        parent_is_object: self.frame.is_some_and(|frame| frame.object),
                        parent_key: self.frame.map_or(Span::default(), |frame| frame.key),
                        key: Span::default(),
                    });
                }
                b'"' => return self.string(arena, false).map(Some),
                b'-' | b'0'..=b'9' => {
                    self.number()?;
                    if primitives {
                        return Ok(Some(self.token(
                            start,
                            Span::default(),
                            false,
                            JsonTokenKind::Number,
                        )));
                    }
                }
                b't' | b'f' | b'n' => {
                    let literal: &[u8] = match self.peek()? {
                        Some(b't') => b"true",
                        Some(b'f') => b"false",
                        _ => b"null",
                    };
                    for byte in literal {
                        if self.take()? != *byte {
                            return Err(invalid());
                        }
                    }
                    if primitives {
                        let kind = if literal == b"null" {
                            JsonTokenKind::Null
                        } else {
                            JsonTokenKind::Boolean
                        };
                        return Ok(Some(self.token(start, Span::default(), false, kind)));
                    }
                }
                _ => return Err(invalid()),
            }
        }
    }
}
