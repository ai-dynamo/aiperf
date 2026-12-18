// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Streaming original private files without archive extraction or serialized path authority.
//! Framing validates bytes only; the consumer separately validates original program semantics.

use std::collections::BTreeSet;
use std::fs::File;
use std::io::{self, BufRead, Read, Write};
use std::os::unix::fs::FileExt as _;

use crate::model::wire::trial::identity::RunRelativePath;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use super::program_evidence::ensure_same_file;

const SCHEMA: &str = "aiperf.eval.oracle-program-files/1";
const CHUNK_BYTES: usize = 64 * 1024;
// A compact JSON u8 array uses at most four bytes per payload byte. This is a
// framing bound, not a file, report, step-count or complete-stream allowance.
const CHUNK_ROW_BYTES: usize = CHUNK_BYTES * 4 + 128;

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Frame<B> {
    Opened { schema: String },
    File { path: RunRelativePath, length: u64 },
    Chunk { bytes: B },
    FileEnd { sha256: String },
    Closed { files: u64 },
}

/// Writes actual original files. Flush is not a durable-publication ACK.
pub(super) struct ProgramStreamWriter<W: Write> {
    output: io::BufWriter<W>,
    paths: BTreeSet<RunRelativePath>,
    files: u64,
}

impl<W: Write> ProgramStreamWriter<W> {
    pub(super) fn new(output: W) -> anyhow::Result<Self> {
        let mut writer = Self {
            output: io::BufWriter::new(output),
            paths: BTreeSet::new(),
            files: 0,
        };
        writer.row(&Frame::Opened {
            schema: SCHEMA.into(),
        })?;
        Ok(writer)
    }

    /// `path` is descriptive lineage; only the separate held parent/leaf is opened.
    pub(super) fn file(
        &mut self,
        parent: &File,
        leaf: &str,
        path: &RunRelativePath,
    ) -> anyhow::Result<super::program_evidence::ProgramEvidenceReference> {
        anyhow::ensure!(
            self.paths.insert(path.clone()),
            "duplicate original program file"
        );
        let original = aiperf_core::fsio::artifact_file::open_regular_file_at(parent, leaf)?;
        let length = original.metadata()?.len();
        self.row(&Frame::File {
            path: path.clone(),
            length,
        })?;
        let mut offset = 0;
        let mut hash = Sha256::new();
        let mut buffer = [0_u8; CHUNK_BYTES];
        while offset < length {
            let count = usize::try_from((length - offset).min(CHUNK_BYTES as u64))?;
            original.read_exact_at(&mut buffer[..count], offset)?;
            self.row(&Frame::Chunk {
                bytes: &buffer[..count],
            })?;
            hash.update(&buffer[..count]);
            offset += count as u64;
        }
        anyhow::ensure!(
            original.read_at(&mut buffer[..1], length)? == 0
                && original.metadata()?.len() == length,
            "original program file length changed"
        );
        let named = aiperf_core::fsio::artifact_file::open_regular_file_at(parent, leaf)?;
        ensure_same_file(&original, &named)?;
        let reference = super::program_evidence::ProgramEvidenceReference {
            sha256: format!("{:x}", hash.finalize()),
            length,
        };
        self.row(&Frame::FileEnd {
            sha256: reference.sha256.clone(),
        })?;
        self.files = self
            .files
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("program file count overflow"))?;
        Ok(reference)
    }

    pub(super) fn finish(mut self) -> anyhow::Result<W> {
        self.row(&Frame::Closed { files: self.files })?;
        self.output.flush()?;
        self.output
            .into_inner()
            .map_err(|error| error.into_error().into())
    }

    fn row(&mut self, row: &Frame<&[u8]>) -> anyhow::Result<()> {
        serde_json::to_writer(&mut self.output, row)?;
        self.output.write_all(b"\n")?;
        Ok(())
    }
}

/// Reads bytes only in independently expected file order, without filesystem extraction.
pub(super) struct ProgramStreamReader<R> {
    input: R,
    paths: BTreeSet<RunRelativePath>,
    files: u64,
}

impl<R: BufRead> ProgramStreamReader<R> {
    pub(super) fn new(input: R) -> anyhow::Result<Self> {
        let mut reader = Self {
            input,
            paths: BTreeSet::new(),
            files: 0,
        };
        anyhow::ensure!(
            matches!(reader.row(128)?, Frame::Opened { schema } if schema == SCHEMA),
            "invalid original program stream opening"
        );
        Ok(reader)
    }

    /// The expected path comes from the owning semantic reader, never from this stream.
    /// The callback receives logical file bytes and framed length, not a pathname
    /// or an accepted identity. The returned identity covers all observed bytes.
    pub(super) fn file<T>(
        &mut self,
        expected: &RunRelativePath,
        consume: impl FnOnce(&mut dyn Read, u64) -> anyhow::Result<T>,
    ) -> anyhow::Result<(T, super::program_evidence::ProgramEvidenceReference)> {
        anyhow::ensure!(
            self.paths.insert(expected.clone()),
            "duplicate expected program file"
        );
        let header_bound = serde_json::to_vec(expected)?
            .len()
            .checked_add(128)
            .ok_or_else(|| anyhow::anyhow!("program file header overflow"))?;
        let Frame::File { path, length } = self.row(header_bound)? else {
            anyhow::bail!("missing original program file header");
        };
        anyhow::ensure!(
            &path == expected,
            "original program file order or lineage differs"
        );
        let mut body = FileBody {
            owner: self,
            remaining: length,
            buffer: Vec::new(),
            position: 0,
            hash: Sha256::new(),
        };
        let result = consume(&mut body, length)?;
        // Consumers may intentionally skip private diagnostics, but all original
        // bytes still pass through the same framing/hash check before return.
        io::copy(&mut body, &mut io::sink())?;
        let actual = format!("{:x}", body.hash.finalize());
        anyhow::ensure!(
            matches!(self.row(128)?, Frame::FileEnd { sha256 } if sha256 == actual),
            "original program file digest differs"
        );
        self.files = self
            .files
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("program file count overflow"))?;
        Ok((
            result,
            super::program_evidence::ProgramEvidenceReference {
                sha256: actual,
                length,
            },
        ))
    }

    pub(super) fn finish(mut self) -> anyhow::Result<R> {
        anyhow::ensure!(
            matches!(self.row(128)?, Frame::Closed { files } if files == self.files),
            "original program stream is incomplete or has extra files"
        );
        anyhow::ensure!(
            self.input.fill_buf()?.is_empty(),
            "trailing original program stream bytes"
        );
        Ok(self.input)
    }

    fn row(&mut self, limit: usize) -> anyhow::Result<Frame<Vec<u8>>> {
        let mut bytes = Vec::new();
        let count = Read::by_ref(&mut self.input)
            .take(
                u64::try_from(limit)?
                    .checked_add(1)
                    .ok_or_else(|| anyhow::anyhow!("program frame limit overflow"))?,
            )
            .read_until(b'\n', &mut bytes)?;
        anyhow::ensure!(
            count <= limit && bytes.last() == Some(&b'\n'),
            "invalid original program frame length or termination"
        );
        serde_json::from_slice(&bytes)
            .map_err(|_| anyhow::anyhow!("invalid original program frame"))
    }
}

struct FileBody<'a, R> {
    owner: &'a mut ProgramStreamReader<R>,
    remaining: u64,
    buffer: Vec<u8>,
    position: usize,
    hash: Sha256,
}

impl<R: BufRead> Read for FileBody<'_, R> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        if output.is_empty() {
            return Ok(0);
        }
        if self.position == self.buffer.len() {
            if self.remaining == 0 {
                return Ok(0);
            }
            let Frame::Chunk { bytes } = self.owner.row(CHUNK_ROW_BYTES).map_err(invalid_frame)?
            else {
                return Err(invalid_frame("missing original program file chunk"));
            };
            let expected = self.remaining.min(CHUNK_BYTES as u64) as usize;
            if bytes.len() != expected {
                return Err(invalid_frame("original program chunk coverage differs"));
            }
            self.remaining -= bytes.len() as u64;
            self.buffer = bytes;
            self.position = 0;
        }
        let count = output.len().min(self.buffer.len() - self.position);
        output[..count].copy_from_slice(&self.buffer[self.position..self.position + count]);
        self.hash.update(&output[..count]);
        self.position += count;
        Ok(count)
    }
}

fn invalid_frame(error: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, error.to_string())
}

#[cfg(test)]
mod tests;
