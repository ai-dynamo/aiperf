// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Positional image DATA reads under the original worker's pending-I/O custody.

use std::{
    future::Future,
    io::{self, Read},
    pin::Pin,
    rc::Rc,
    task::{Context, Poll, ready},
};

use aiperf_workloads::agent::api::environment::{EnvironmentReaper, PendingWork};
use tokio::{
    io::{AsyncRead, ReadBuf},
    sync::oneshot,
};

use super::{ComposeImagePayloads, ComposeImageReader, READ_CHUNK_BYTES};

type Chunk = (ComposeImageReader, Vec<u8>);

enum Source {
    Held(
        std::sync::Arc<std::fs::File>,
        super::ArtifactCaptureFileIdentity,
    ),
    Reading(ComposeImageReader),
}

impl Source {
    fn read(self, mut buffer: Vec<u8>) -> io::Result<Chunk> {
        let mut reader = match self {
            Self::Held(file, identity) => ComposeImageReader::new(file, identity)?,
            Self::Reading(reader) => reader,
        };
        buffer.resize(READ_CHUNK_BYTES, 0);
        let count = reader.read(&mut buffer)?;
        buffer.truncate(count);
        Ok((reader, buffer))
    }
}

struct Delivery {
    result: Option<io::Result<Chunk>>,
    pending: Option<PendingWork>,
}

impl Delivery {
    fn accept(mut self) -> io::Result<Chunk> {
        self.result.take().ok_or_else(failed)?
    }
}

impl Drop for Delivery {
    fn drop(&mut self) {
        if let Some(result) = self.result.take() {
            let pending = self.pending.take();
            tokio::task::spawn_local(async move {
                let _ = tokio::task::spawn_blocking(move || drop(result)).await;
                drop(pending);
            });
        }
    }
}

/// Internal byte adapter, not an I/O supervisor or an image-import capability.
/// Construct and poll only on the same worker LocalSet as the actual reaper.
pub(crate) struct ArchiveStream {
    reaper: Rc<EnvironmentReaper>,
    source: Option<Source>,
    buffer: Vec<u8>,
    position: usize,
    pending: Option<oneshot::Receiver<Delivery>>,
    is_eof: bool,
    has_failed: bool,
    #[cfg(test)]
    gate: Option<tests::Gate>,
}

impl ArchiveStream {
    pub(crate) fn new(
        payloads: &ComposeImagePayloads,
        index: usize,
        reaper: Rc<EnvironmentReaper>,
    ) -> io::Result<Self> {
        let files = payloads.files.get(index).ok_or_else(super::invalid)?;
        let identity = payloads
            .descriptor
            .payloads
            .get(index)
            .ok_or_else(super::invalid)?;
        Ok(Self {
            reaper,
            source: Some(Source::Held(
                files.archive.clone(),
                identity.archive.clone(),
            )),
            buffer: Vec::new(),
            position: 0,
            pending: None,
            is_eof: false,
            has_failed: false,
            #[cfg(test)]
            gate: None,
        })
    }

    fn begin_read(&mut self) -> io::Result<()> {
        let source = self.source.take().ok_or_else(failed)?;
        let buffer = std::mem::take(&mut self.buffer);
        self.position = 0;
        let pending = self.reaper.register_pending_work();
        let (sender, receiver) = oneshot::channel();
        #[cfg(test)]
        let gate = self.gate.take();
        tokio::task::spawn_local(async move {
            let result = tokio::task::spawn_blocking(move || {
                #[cfg(test)]
                if let Some(gate) = gate {
                    gate.wait();
                }
                source.read(buffer)
            })
            .await
            .map_err(|_| failed())
            .and_then(|result| result);
            // A disappeared receiver still drops the delivery under pending
            // custody, off-thread. No blocking read is aborted or abandoned.
            let _ = sender.send(Delivery {
                result: Some(result),
                pending: Some(pending),
            });
        });
        self.pending = Some(receiver);
        Ok(())
    }

    fn poll_chunk(&mut self, context: &mut Context<'_>) -> Poll<io::Result<()>> {
        if self.pending.is_none() {
            self.begin_read()?;
        }
        let Some(receiver) = self.pending.as_mut() else {
            return Poll::Ready(Err(failed()));
        };
        let delivery = ready!(Pin::new(receiver).poll(context)).map_err(|_| failed())?;
        self.pending = None;
        let (reader, buffer) = delivery.accept()?;
        self.source = Some(Source::Reading(reader));
        self.is_eof = buffer.is_empty();
        self.buffer = buffer;
        self.position = 0;
        Poll::Ready(Ok(()))
    }
}

impl AsyncRead for ArchiveStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        output: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        if self.has_failed {
            return Poll::Ready(Err(failed()));
        }
        if output.remaining() == 0 || self.is_eof {
            return Poll::Ready(Ok(()));
        }
        if (self.pending.is_some() || self.position == self.buffer.len())
            && let Err(error) = ready!(self.poll_chunk(context))
        {
            self.has_failed = true;
            return Poll::Ready(Err(error));
        }
        let Some(available) = self.buffer.len().checked_sub(self.position) else {
            self.has_failed = true;
            return Poll::Ready(Err(failed()));
        };
        let count = output.remaining().min(available);
        output.put_slice(&self.buffer[self.position..self.position + count]);
        self.position += count;
        Poll::Ready(Ok(()))
    }
}

impl Drop for ArchiveStream {
    fn drop(&mut self) {
        // An in-flight read retains its own pending registration through delivery.
        // Accepted held data and buffers also finish disposal before worker drain.
        let source = self.source.take();
        let buffer = std::mem::take(&mut self.buffer);
        if source.is_some() || !buffer.is_empty() {
            let pending = self.reaper.register_pending_work();
            tokio::task::spawn_local(async move {
                let _ = tokio::task::spawn_blocking(move || drop((source, buffer))).await;
                drop(pending);
            });
        }
    }
}

fn failed() -> io::Error {
    io::Error::other("Compose image data I/O failed")
}

#[cfg(test)]
mod tests;
