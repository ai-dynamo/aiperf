// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Held private spool custody with independent positional readers, never path reopen.

#[cfg(unix)]
use std::sync::Arc;
use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom},
};
use tempfile::NamedTempFile;

#[cfg(test)]
mod tests;

/// Bytes requested per positional private-spool read. One blocking read serves
/// this much of the payload, so replaying an artifact costs one blocking-pool
/// dispatch per chunk rather than one per 64 KiB.
const SPOOL_READ_CHUNK_BYTES: u64 = 1024 * 1024;

pub(crate) enum ArtifactSpool {
    Temporary(NamedTempFile),
    #[cfg(unix)]
    Retained {
        file: Arc<File>,
        offset: u64,
        length: u64,
    },
}
impl ArtifactSpool {
    pub(crate) fn reader(&self) -> io::Result<ArtifactReader> {
        let (file, base, length) = match self {
            Self::Temporary(file) => (file.as_file(), 0_u64, file.as_file().metadata()?.len()),
            #[cfg(unix)]
            Self::Retained {
                file,
                offset,
                length,
            } => (file.as_ref(), *offset, *length),
        };
        let actual_length = file.metadata()?.len();
        if base
            .checked_add(length)
            .is_none_or(|end| end > actual_length)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "private spool range changed",
            ));
        }
        Ok(ArtifactReader {
            file: file.try_clone()?,
            base,
            length,
            position: 0,
            pending: None,
            buffered: Vec::new(),
            buffered_position: 0,
        })
    }
}

/// Independent bounded reader of an already-open private spool range.
/// Positional reads cannot race another reader's cursor or reopen a swapped path.
pub struct ArtifactReader {
    file: File,
    base: u64,
    length: u64,
    position: u64,
    pending: Option<tokio::task::JoinHandle<io::Result<Vec<u8>>>>,
    buffered: Vec<u8>,
    buffered_position: usize,
}
impl ArtifactReader {
    pub(crate) fn from_held(file: &File, length: u64) -> io::Result<Self> {
        if !file.metadata()?.is_file() || file.metadata()?.len() != length {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "private spool length changed",
            ));
        }
        Ok(Self {
            file: file.try_clone()?,
            base: 0,
            length,
            position: 0,
            pending: None,
            buffered: Vec::new(),
            buffered_position: 0,
        })
    }

    fn clear_pending(&mut self) {
        if let Some(job) = self.pending.take() {
            job.abort();
        }
        self.buffered.clear();
        self.buffered_position = 0;
    }
    #[cfg(all(test, unix))]
    pub(crate) fn allocated_bytes(&self) -> io::Result<u64> {
        use std::os::unix::fs::MetadataExt;
        Ok(self.file.metadata()?.blocks().saturating_mul(512))
    }
    pub(crate) fn range(mut self, offset: u64, length: u64) -> io::Result<Self> {
        if offset
            .checked_add(length)
            .is_none_or(|end| end > self.length)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "private spool range unavailable",
            ));
        }
        self.clear_pending();
        self.base = self
            .base
            .checked_add(offset)
            .ok_or_else(|| io::Error::other("private spool offset overflow"))?;
        self.length = length;
        self.position = 0;
        Ok(self)
    }
    /// The held logical range length, not an ambient path's metadata.
    pub fn length(&self) -> io::Result<u64> {
        let actual_length = self.file.metadata()?.len();
        if self
            .base
            .checked_add(self.length)
            .is_none_or(|end| end > actual_length)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "private spool range changed",
            ));
        }
        Ok(self.length)
    }
}
impl Read for ArtifactReader {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        self.clear_pending();
        let length = self
            .length
            .saturating_sub(self.position)
            .min(bytes.len() as u64) as usize;
        if length == 0 {
            return Ok(0);
        }
        let offset = self
            .base
            .checked_add(self.position)
            .ok_or_else(|| io::Error::other("private spool offset overflow"))?;
        let count = read_position(&self.file, &mut bytes[..length], offset)?;
        self.position = self
            .position
            .checked_add(count as u64)
            .ok_or_else(|| io::Error::other("private spool offset overflow"))?;
        Ok(count)
    }
}
impl tokio::io::AsyncRead for ArtifactReader {
    fn poll_read(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        output: &mut tokio::io::ReadBuf<'_>,
    ) -> std::task::Poll<io::Result<()>> {
        use std::task::Poll;
        let this = self.get_mut();
        if output.remaining() == 0 {
            return Poll::Ready(Ok(()));
        }
        loop {
            if this.buffered_position < this.buffered.len() {
                let count = output
                    .remaining()
                    .min(this.buffered.len() - this.buffered_position);
                output.put_slice(
                    &this.buffered[this.buffered_position..this.buffered_position + count],
                );
                this.buffered_position += count;
                this.position = this
                    .position
                    .checked_add(count as u64)
                    .ok_or_else(|| io::Error::other("private spool offset overflow"))?;
                return Poll::Ready(Ok(()));
            }
            if this.position >= this.length {
                return Poll::Ready(Ok(()));
            }
            if this.pending.is_none() {
                let runtime = tokio::runtime::Handle::try_current()
                    .map_err(|_| io::Error::other("private spool async runtime unavailable"))?;
                let file = this.file.try_clone()?;
                let offset = this
                    .base
                    .checked_add(this.position)
                    .ok_or_else(|| io::Error::other("private spool offset overflow"))?;
                let count = (this.length - this.position).min(SPOOL_READ_CHUNK_BYTES) as usize;
                this.pending = Some(runtime.spawn_blocking(move || {
                    let mut bytes = Vec::new();
                    bytes.try_reserve_exact(count).map_err(io::Error::other)?;
                    bytes.resize(count, 0);
                    let read = read_position(&file, &mut bytes, offset)?;
                    bytes.truncate(read);
                    Ok(bytes)
                }));
            }
            let pending = this
                .pending
                .as_mut()
                .ok_or_else(|| io::Error::other("private spool read custody unavailable"))?;
            match std::future::Future::poll(std::pin::Pin::new(pending), cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(result) => {
                    this.pending.take();
                    this.buffered = result
                        .map_err(|_| io::Error::other("private spool reader task failed"))??;
                    this.buffered_position = 0;
                }
            }
        }
    }
}
impl Drop for ArtifactReader {
    fn drop(&mut self) {
        self.clear_pending();
    }
}
fn read_position(file: &File, bytes: &mut [u8], offset: u64) -> io::Result<usize> {
    #[cfg(unix)]
    let count = {
        use std::os::unix::fs::FileExt;
        file.read_at(bytes, offset)?
    };
    #[cfg(windows)]
    let count = {
        use std::os::windows::fs::FileExt;
        file.seek_read(bytes, offset)?
    };
    #[cfg(not(any(unix, windows)))]
    let count = {
        let _ = (file, bytes, offset);
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "positional private spool reads unavailable",
        ));
    };
    if count == 0 && !bytes.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "private spool truncated",
        ));
    }
    Ok(count)
}
impl Seek for ArtifactReader {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        self.clear_pending();
        let position = match from {
            SeekFrom::Start(position) => i128::from(position),
            SeekFrom::Current(offset) => i128::from(self.position) + i128::from(offset),
            SeekFrom::End(offset) => i128::from(self.length) + i128::from(offset),
        };
        self.position = u64::try_from(position).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "invalid private spool seek")
        })?;
        Ok(self.position)
    }
}
