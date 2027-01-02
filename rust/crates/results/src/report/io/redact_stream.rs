// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Private held-member projection. Syntax qualification is not native-loader proof.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};

use sha2::{Digest, Sha256};

use aiperf_core::fsio::artifact_file::IoCleanupFailure;
use aiperf_core::fsio::raw_json::stream::{Arena, Parser, Slice, Span, invalid, is_invalid_syntax};
use aiperf_core::model::exchange::redact::SecretValues;

mod name_index;
pub mod policy;
use name_index::{NameIndex, Namespace};
use policy::{JsonProjectionToken, JsonTokenAction, JsonTokenPolicy};

/// Caller-selected syntax, never inferred from an artifact filename.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectionFormat {
    /// Opaque bytes: exact byte/codec-spelling matching, not decoded JSON privacy.
    Bytes,
    /// Exactly one JSON document, with every decoded key/string inspected.
    Json,
    /// Strict newline-separated JSON documents: no blank physical lines or
    /// whitespace-only file; an empty file has zero records. No row-size cap.
    JsonLines,
    /// Qualify whole JSON/JSONL or individual JSON lines. Withhold all
    /// unprojectable fragments; unknown formats never silently become raw bytes.
    Detect,
}

/// Actual qualified syntax; no provider schema or native-loadability assertion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProjectionSyntax {
    /// Source-established opaque byte policy, or fully withheld unknown content.
    Opaque,
    /// One complete qualified JSON document.
    Json,
    /// Qualified JSON records separated by newlines.
    JsonLines,
    /// Qualified JSON records mixed with explicitly withheld fragments.
    Mixed,
}

/// Actual byte observations, not evidence of provider session loadability.
#[derive(Clone, PartialEq, Eq, serde::Serialize)]
pub struct ProjectionObservation {
    /// Complete original member slice length.
    pub original_bytes: u64,
    /// Complete projected member length.
    pub persisted_bytes: u64,
    /// PRIVATE integrity provenance only: a raw credential-bearing source digest
    /// is a fingerprint, never a public redaction diagnostic or manifest field.
    #[serde(skip_serializing)]
    pub original_sha256: [u8; 32],
    /// SHA-256 of the private projected member.
    pub persisted_sha256: [u8; 32],
    /// Whether the complete bytes changed.
    pub changed: bool,
    /// Whether any decoded object key changed (duplicates retain one mapping).
    pub keys_changed: bool,
    /// Whether any decoded non-key string changed.
    pub strings_changed: bool,
    /// Syntax qualified from actual bytes, not a filename or provider claim.
    pub syntax: ProjectionSyntax,
    /// Complete JSON documents/records actually projected.
    pub json_documents: u64,
    /// Contiguous non-JSON regions (raw under explicit Bytes, withheld in Detect).
    pub opaque_segments: u64,
    /// Non-JSON regions replaced by content-free public placeholders.
    pub withheld_segments: u64,
    /// Original bytes withheld, without raw values or their fingerprints.
    pub withheld_bytes: u64,
    /// Original physical lines represented by withheld-fragment placeholders.
    pub withheld_lines: u64,
}

impl std::fmt::Debug for ProjectionObservation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ProjectionObservation")
            .field("original_bytes", &self.original_bytes)
            .field("persisted_bytes", &self.persisted_bytes)
            .field("syntax", &self.syntax)
            .field("json_documents", &self.json_documents)
            .field("opaque_segments", &self.opaque_segments)
            .field("withheld_segments", &self.withheld_segments)
            .field("withheld_bytes", &self.withheld_bytes)
            .field("withheld_lines", &self.withheld_lines)
            .field("keys_changed", &self.keys_changed)
            .field("strings_changed", &self.strings_changed)
            .finish_non_exhaustive()
    }
}

fn content_free(error: io::Error) -> io::Error {
    // Nested Detect projections already sanitize both causes. Preserve their
    // mandatory cleanup boundary instead of extracting an earlier resource errno.
    if error
        .get_ref()
        .is_some_and(|cause| cause.is::<IoCleanupFailure>())
    {
        return error;
    }
    let mut cause: &(dyn std::error::Error + 'static) = &error;
    loop {
        if cause.is::<IoCleanupFailure>() {
            return io::Error::new(error.kind(), "private member projection cleanup uncertain");
        }
        if let Some(io) = cause.downcast_ref::<io::Error>() {
            if let Some(errno) = io.raw_os_error() {
                return io::Error::from_raw_os_error(errno);
            }
            if let Some(inner) = io.get_ref() {
                cause = inner;
                continue;
            }
        }
        match cause.source() {
            Some(inner) => cause = inner,
            None => return io::Error::new(error.kind(), "private member projection failed"),
        }
    }
}

fn copy_slice(input: &File, span: Span, output: &mut impl Write) -> io::Result<()> {
    let mut reader = Slice::new(
        input,
        span.start,
        span.start.checked_add(span.length).ok_or_else(invalid)?,
    )?;
    let copied = io::copy(&mut reader, output)?;
    if copied != span.length {
        return Err(invalid());
    }
    Ok(())
}

fn hash(input: &File, length: u64, offset: u64) -> io::Result<[u8; 32]> {
    let mut reader = Slice::new(
        input,
        offset,
        offset.checked_add(length).ok_or_else(invalid)?,
    )?;
    let mut digest = Sha256::new();
    let mut bytes = [0; 8192];
    loop {
        let count = reader.read(&mut bytes)?;
        if count == 0 {
            return Ok(digest.finalize().into());
        }
        digest.update(&bytes[..count]);
    }
}

struct HashedWriter<W> {
    inner: W,
    digest: Sha256,
    bytes: u64,
}

impl<W: Write> Write for HashedWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let count = self.inner.write(bytes)?;
        self.bytes = self.bytes.checked_add(count as u64).ok_or_else(invalid)?;
        self.digest.update(&bytes[..count]);
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

struct Append<'a>(&'a mut Arena);
impl Write for Append<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.append(bytes)?;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

fn projected(arena: &mut Arena, original: Span, secrets: &SecretValues) -> io::Result<Span> {
    arena.flush()?;
    let held = arena.file.try_clone()?;
    let mut reader = BufReader::new(Slice::new(
        &held,
        original.start,
        original.start + original.length,
    )?);
    let start = arena.end;
    let changed = secrets.redact_stream_text_into(&mut reader, &mut Append(arena))?;
    arena.flush()?;
    if changed {
        Ok(Span {
            start,
            length: arena.end - start,
        })
    } else {
        Ok(original)
    }
}

fn encode(arena: &Arena, span: Span, output: &mut impl Write) -> io::Result<()> {
    output.write_all(b"\"")?;
    for byte in arena.reader(span)?.bytes() {
        match byte? {
            b'"' => output.write_all(b"\\\"")?,
            b'\\' => output.write_all(b"\\\\")?,
            byte @ 0..=0x1f => write!(output, "\\u{byte:04x}")?,
            byte => output.write_all(&[byte])?,
        }
    }
    output.write_all(b"\"")
}

#[derive(Clone, Copy)]
struct Key {
    object: u64,
    original: Span,
    projected: Span,
    preserve: bool,
}

/// Original occurrences stay ordered; the private name index owns reservation,
/// duplicate lookup and monotonically advancing collision suffix allocation.
struct Keys {
    file: File,
    length: u64,
}
impl Keys {
    const WIDTH: u64 = 48;
    fn read(&mut self, index: u64) -> io::Result<Key> {
        self.file.seek(SeekFrom::Start(
            index.checked_mul(Self::WIDTH).ok_or_else(invalid)?,
        ))?;
        let mut bytes = [0; Self::WIDTH as usize];
        self.file.read_exact(&mut bytes)?;
        let mut values = [0; 6];
        for (index, value) in values.iter_mut().enumerate() {
            let mut word = [0; 8];
            word.copy_from_slice(&bytes[index * 8..index * 8 + 8]);
            *value = u64::from_le_bytes(word);
        }
        Ok(Key {
            object: values[0],
            original: Span {
                start: values[1],
                length: values[2],
            },
            projected: Span {
                start: values[3],
                length: values[4],
            },
            preserve: values[5] != 0,
        })
    }
    fn write(&mut self, index: u64, key: Key) -> io::Result<()> {
        self.file.seek(SeekFrom::Start(
            index.checked_mul(Self::WIDTH).ok_or_else(invalid)?,
        ))?;
        let mut bytes = [0; Self::WIDTH as usize];
        for (index, word) in [
            key.object,
            key.original.start,
            key.original.length,
            key.projected.start,
            key.projected.length,
            u64::from(key.preserve),
        ]
        .iter()
        .enumerate()
        {
            bytes[index * 8..index * 8 + 8].copy_from_slice(&word.to_le_bytes());
        }
        self.file.write_all(&bytes)
    }
    fn assign(
        &mut self,
        arena: &mut Arena,
        names: &mut NameIndex,
        secrets: &SecretValues,
    ) -> io::Result<bool> {
        let mut changed = false;
        for index in 0..self.length {
            let mut key = self.read(index)?;
            let first = names
                .get(arena, Namespace::Original, key.object, key.original)?
                .ok_or_else(invalid)?;
            if first > index {
                return Err(invalid());
            }
            if first < index {
                let original = self.read(first)?;
                if original.preserve != key.preserve {
                    return Err(invalid());
                }
                key.projected = original.projected;
            } else {
                key.projected = if key.preserve {
                    key.original
                } else {
                    projected(arena, key.original, secrets)?
                };
                if !arena.equal(key.original, key.projected)? {
                    let base = key.projected;
                    let mut suffix = names
                        .get(arena, Namespace::Suffix, key.object, base)?
                        .unwrap_or(0);
                    while names
                        .get(arena, Namespace::Original, key.object, key.projected)?
                        .is_some()
                        || names
                            .get(arena, Namespace::Assigned, key.object, key.projected)?
                            .is_some()
                    {
                        suffix = suffix.checked_add(1).ok_or_else(invalid)?;
                        let start = arena.end;
                        let held = arena.file.try_clone()?;
                        copy_slice(&held, base, &mut Append(arena))?;
                        arena.append(format!("#{suffix}").as_bytes())?;
                        arena.flush()?;
                        key.projected = Span {
                            start,
                            length: arena.end - start,
                        };
                    }
                    names.set(arena, Namespace::Suffix, key.object, base, suffix)?;
                }
                names.set(arena, Namespace::Assigned, key.object, key.projected, index)?;
            }
            changed |= !arena.equal(key.original, key.projected)?;
            self.write(index, key)?;
        }
        Ok(changed)
    }
}

fn qualify(
    input: &File,
    span: Span,
    lines: bool,
    private_spill: &mut impl FnMut() -> io::Result<File>,
) -> io::Result<Option<u64>> {
    let mut arena = Arena::new(private_spill()?)?;
    let mut parser = Parser::new(input, span.start, span.length, private_spill()?, lines)?;
    loop {
        match parser.next(&mut arena) {
            Ok(Some(_)) => {}
            Ok(None) => return Ok(Some(parser.documents())),
            Err(error) if is_invalid_syntax(&error) => return Ok(None),
            Err(error) => return Err(error),
        }
    }
}

struct Detection {
    syntax: ProjectionSyntax,
    documents: u64,
    opaque: u64,
    withheld_bytes: u64,
    withheld_lines: u64,
    keys_changed: bool,
    strings_changed: bool,
}

impl Detection {
    #[allow(clippy::too_many_arguments)]
    fn append(
        &mut self,
        input: &File,
        span: Span,
        format: ProjectionFormat,
        output: &mut impl Write,
        secrets: &SecretValues,
        private_spill: &mut impl FnMut() -> io::Result<File>,
        policy: &mut Option<&mut dyn JsonTokenPolicy>,
    ) -> io::Result<()> {
        let mut staged = private_spill()?;
        let facts = project(
            input,
            span.start,
            span.length,
            &mut staged,
            secrets,
            format,
            private_spill,
            policy,
        )?;
        copy_slice(
            &staged,
            Span {
                start: 0,
                length: facts.persisted_bytes,
            },
            output,
        )?;
        self.documents += facts.json_documents;
        self.keys_changed |= facts.keys_changed;
        self.strings_changed |= facts.strings_changed;
        Ok(())
    }

    fn withhold(&mut self, bytes: u64, lines: u64, output: &mut impl Write) -> io::Result<()> {
        if bytes != 0 {
            // Never publish raw source hashes: even a hash can fingerprint a secret.
            writeln!(
                output,
                "[WITHHELD:unprojectable-fragment bytes={bytes} lines={lines}]"
            )?;
            self.opaque += 1;
            self.withheld_bytes += bytes;
            self.withheld_lines += lines;
        }
        Ok(())
    }
}

fn detect(
    input: &File,
    span: Span,
    output: &mut impl Write,
    secrets: &SecretValues,
    private_spill: &mut impl FnMut() -> io::Result<File>,
    policy: &mut Option<&mut dyn JsonTokenPolicy>,
) -> io::Result<Detection> {
    let mut facts = Detection {
        syntax: ProjectionSyntax::Opaque,
        documents: 0,
        opaque: 0,
        withheld_bytes: 0,
        withheld_lines: 0,
        keys_changed: false,
        strings_changed: false,
    };
    if qualify(input, span, false, private_spill)?.is_some() {
        facts.syntax = ProjectionSyntax::Json;
        facts.append(
            input,
            span,
            ProjectionFormat::Json,
            output,
            secrets,
            private_spill,
            policy,
        )?;
        return Ok(facts);
    }
    if qualify(input, span, true, private_spill)?.is_some() {
        facts.syntax = ProjectionSyntax::JsonLines;
        facts.append(
            input,
            span,
            ProjectionFormat::JsonLines,
            output,
            secrets,
            private_spill,
            policy,
        )?;
        return Ok(facts);
    }
    // Line framing is independent of UTF-8 and never allocates a whole record.
    // Adjacent unqualified fragments are coalesced and wholly withheld, so known
    // secrets cannot leak by straddling diagnostic line or format boundaries.
    let reader = BufReader::new(Slice::new(input, span.start, span.start + span.length)?);
    let mut start = span.start;
    let mut end = start;
    let mut pending_bytes = 0;
    let mut pending_lines = 0;
    for byte in reader.bytes() {
        end += 1;
        if byte? != b'\n' && end != span.start + span.length {
            continue;
        }
        let line = Span {
            start,
            length: end - start,
        };
        if qualify(input, line, false, private_spill)?.is_some() {
            facts.withhold(pending_bytes, pending_lines, output)?;
            pending_bytes = 0;
            pending_lines = 0;
            facts.append(
                input,
                line,
                ProjectionFormat::Json,
                output,
                secrets,
                private_spill,
                policy,
            )?;
        } else {
            pending_bytes += line.length;
            pending_lines += 1;
        }
        start = end;
    }
    facts.withhold(pending_bytes, pending_lines, output)?;
    facts.syntax = if facts.documents == 0 {
        ProjectionSyntax::Opaque
    } else {
        ProjectionSyntax::Mixed
    };
    Ok(facts)
}

/// Project an ORIGINAL held member into a new, empty PRIVATE writable output
/// file. The output does not require read access: its digest/length are measured
/// from the successfully flushed write stream, not a second read of the file.
///
/// The caller owns no-follow acquisition, immutability, spill privacy/lifetime,
/// retirement and final publication. The spill factory must return independent,
/// empty, read/write private files (normally anonymous temporary files). No path
/// is opened here. On failure output is truncated and rewound; cleanup failure
/// is returned, never a success observation. Errors never contain source bytes.
/// JSON modes preserve primitives, numeric lexemes, order, duplicate occurrences
/// and all unchanged token bytes. This does not qualify a native provider schema:
/// changed keys/tags/linked identifiers require the owning provider's projection
/// and loadability proof before any functional native-session claim. Detect
/// qualifies actual JSON/JSONL content, retaining every valid record in order;
/// unknown or malformed fragments become content-free withheld placeholders.
/// Ordinary source-established opaque diagnostics must explicitly select Bytes.
/// Raw original hashes remain private integrity provenance and are omitted from
/// Debug/Serialize; only projected-output hashes belong in public observations.
/// Optional-resource classification must inspect ONLY the returned outer I/O
/// error with `artifact_file::is_resource_unavailable`, never chain-search for an
/// older resource cause: cleanup uncertainty remains mandatory even after ENOSPC.
pub fn project_member(
    input: &File,
    offset: u64,
    length: u64,
    output: &mut File,
    secrets: &SecretValues,
    format: ProjectionFormat,
    private_spill: &mut impl FnMut() -> io::Result<File>,
) -> io::Result<ProjectionObservation> {
    project(
        input,
        offset,
        length,
        output,
        secrets,
        format,
        private_spill,
        &mut None,
    )
}

/// Opt into an owning, source-backed structural token policy while retaining
/// the same parser, private spill, collision mapping, byte integrity and cleanup
/// boundary. Generic `project_member` never selects or applies such a policy.
/// The caller owns the policy's schema/credential reasoning, not this kernel.
#[allow(clippy::too_many_arguments)]
pub fn project_member_with_policy(
    input: &File,
    offset: u64,
    length: u64,
    output: &mut File,
    secrets: &SecretValues,
    format: ProjectionFormat,
    private_spill: &mut impl FnMut() -> io::Result<File>,
    policy: &mut dyn JsonTokenPolicy,
) -> io::Result<ProjectionObservation> {
    project(
        input,
        offset,
        length,
        output,
        secrets,
        format,
        private_spill,
        &mut Some(policy),
    )
}

#[allow(clippy::too_many_arguments)]
fn project(
    input: &File,
    offset: u64,
    length: u64,
    output: &mut File,
    secrets: &SecretValues,
    format: ProjectionFormat,
    private_spill: &mut impl FnMut() -> io::Result<File>,
    policy: &mut Option<&mut dyn JsonTokenPolicy>,
) -> io::Result<ProjectionObservation> {
    if output.metadata()?.len() != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "projection output must be empty",
        ));
    }
    output.seek(SeekFrom::Start(0))?;
    let result = (|| {
        let end = offset.checked_add(length).ok_or_else(invalid)?;
        if end > input.metadata()?.len() {
            return Err(invalid());
        }
        let original_sha256 = hash(input, length, offset)?;
        let mut keys_changed = false;
        let mut strings_changed = false;
        let mut json_documents = 0;
        let mut detection = None;
        let (persisted_bytes, persisted_sha256) = {
            let mut writer = HashedWriter {
                inner: BufWriter::new(&mut *output),
                digest: Sha256::new(),
                bytes: 0,
            };
            if format == ProjectionFormat::Bytes {
                let mut reader = BufReader::new(Slice::new(input, offset, end)?);
                secrets.redact_stream_into(&mut reader, &mut writer)?;
            } else if format == ProjectionFormat::Detect {
                let facts = detect(
                    input,
                    Span {
                        start: offset,
                        length,
                    },
                    &mut writer,
                    secrets,
                    private_spill,
                    policy,
                )?;
                keys_changed = facts.keys_changed;
                strings_changed = facts.strings_changed;
                json_documents = facts.documents;
                detection = Some(facts);
            } else {
                let mut arena = Arena::new(private_spill()?)?;
                let mut keys = Keys {
                    file: Arena::new(private_spill()?)?.file,
                    length: 0,
                };
                let mut parser = Parser::new(
                    input,
                    offset,
                    length,
                    private_spill()?,
                    format == ProjectionFormat::JsonLines,
                )?;
                let mut names = NameIndex::new(private_spill()?)?;
                if let Some(policy) = policy.as_deref_mut() {
                    policy.begin()?;
                }
                while let Some(token) = if policy.is_some() {
                    parser.next_token(&mut arena)?
                } else {
                    parser.next(&mut arena)?
                } {
                    if let Some(policy) = policy.as_deref_mut() {
                        policy.inspect(&JsonProjectionToken::new(
                            input,
                            &arena,
                            parser.ancestors(),
                            &token,
                        ))?;
                    }
                    if token.is_key {
                        let object = token.object.ok_or_else(invalid)?;
                        keys.write(
                            keys.length,
                            Key {
                                object,
                                original: token.decoded,
                                projected: token.decoded,
                                preserve: false,
                            },
                        )?;
                        if names
                            .get(&arena, Namespace::Original, object, token.decoded)?
                            .is_none()
                        {
                            names.set(
                                &arena,
                                Namespace::Original,
                                object,
                                token.decoded,
                                keys.length,
                            )?;
                        }
                        keys.length += 1;
                    }
                }
                json_documents = parser.documents();
                if let Some(policy) = policy.as_deref_mut() {
                    policy.finish()?;
                    let mut parser = Parser::new(
                        input,
                        offset,
                        length,
                        private_spill()?,
                        format == ProjectionFormat::JsonLines,
                    )?;
                    let mut index = 0;
                    while let Some(token) = parser.next(&mut arena)? {
                        if token.is_key {
                            let mut key = keys.read(index)?;
                            if key.object != token.object.ok_or_else(invalid)?
                                || !arena.equal(key.original, token.decoded)?
                            {
                                return Err(invalid());
                            }
                            key.preserve = match policy.action(&JsonProjectionToken::new(
                                input,
                                &arena,
                                parser.ancestors(),
                                &token,
                            ))? {
                                JsonTokenAction::Keep => true,
                                JsonTokenAction::Redact => false,
                                JsonTokenAction::ReplaceStatic(_) => return Err(invalid()),
                            };
                            keys.write(index, key)?;
                            index += 1;
                        }
                    }
                    if index != keys.length {
                        return Err(invalid());
                    }
                }
                keys_changed = keys.assign(&mut arena, &mut names, secrets)?;
                let mut parser = Parser::new(
                    input,
                    offset,
                    length,
                    private_spill()?,
                    format == ProjectionFormat::JsonLines,
                )?;
                let mut cursor = offset;
                let mut key_index = 0;
                while let Some(token) = parser.next(&mut arena)? {
                    let safe = if token.is_key {
                        let key = keys.read(key_index)?;
                        key_index += 1;
                        if key.object != token.object.ok_or_else(invalid)?
                            || !arena.equal(key.original, token.decoded)?
                        {
                            return Err(invalid());
                        }
                        key.projected
                    } else {
                        let action = match policy.as_deref_mut() {
                            Some(policy) => policy.action(&JsonProjectionToken::new(
                                input,
                                &arena,
                                parser.ancestors(),
                                &token,
                            ))?,
                            None => JsonTokenAction::Redact,
                        };
                        match action {
                            JsonTokenAction::Keep => token.decoded,
                            JsonTokenAction::Redact => {
                                projected(&mut arena, token.decoded, secrets)?
                            }
                            JsonTokenAction::ReplaceStatic(value) => {
                                let span = Span {
                                    start: arena.end,
                                    length: value.len() as u64,
                                };
                                arena.append(value.as_bytes())?;
                                arena.flush()?;
                                span
                            }
                        }
                    };
                    copy_slice(
                        input,
                        Span {
                            start: cursor,
                            length: token.raw.start - cursor,
                        },
                        &mut writer,
                    )?;
                    if arena.equal(safe, token.decoded)? {
                        copy_slice(input, token.raw, &mut writer)?;
                    } else {
                        if !token.is_key {
                            strings_changed = true;
                        }
                        encode(&arena, safe, &mut writer)?;
                    }
                    cursor = token.raw.start + token.raw.length;
                }
                copy_slice(
                    input,
                    Span {
                        start: cursor,
                        length: end - cursor,
                    },
                    &mut writer,
                )?;
            }
            writer.flush()?;
            (writer.bytes, <[u8; 32]>::from(writer.digest.finalize()))
        };
        // Catch mutation of the caller's supposed immutable source across passes.
        if hash(input, length, offset)? != original_sha256 {
            return Err(invalid());
        }
        output.seek(SeekFrom::Start(0))?;
        Ok(ProjectionObservation {
            original_bytes: length,
            persisted_bytes,
            original_sha256,
            persisted_sha256,
            changed: original_sha256 != persisted_sha256 || length != persisted_bytes,
            keys_changed,
            strings_changed,
            syntax: detection.as_ref().map_or(
                match format {
                    ProjectionFormat::Bytes => ProjectionSyntax::Opaque,
                    ProjectionFormat::Json => ProjectionSyntax::Json,
                    ProjectionFormat::JsonLines => ProjectionSyntax::JsonLines,
                    ProjectionFormat::Detect => ProjectionSyntax::Opaque,
                },
                |facts| facts.syntax,
            ),
            json_documents,
            opaque_segments: detection.as_ref().map_or(
                u64::from(format == ProjectionFormat::Bytes && length != 0),
                |facts| facts.opaque,
            ),
            withheld_segments: detection.as_ref().map_or(0, |facts| facts.opaque),
            withheld_bytes: detection.as_ref().map_or(0, |facts| facts.withheld_bytes),
            withheld_lines: detection.as_ref().map_or(0, |facts| facts.withheld_lines),
        })
    })();
    match result {
        Ok(observation) => Ok(observation),
        Err(error) => {
            let primary = content_free(error);
            if let Err(cleanup) = output
                .set_len(0)
                .and_then(|()| output.seek(SeekFrom::Start(0)).map(|_| ()))
            {
                // An uncertain output cleanup is never optional-resource success.
                return Err(io::Error::new(
                    primary.kind(),
                    IoCleanupFailure {
                        primary,
                        cleanup: content_free(cleanup),
                    },
                ));
            }
            Err(primary)
        }
    }
}
