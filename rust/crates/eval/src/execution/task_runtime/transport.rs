// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Asynchronous byte pumping around the single standard-library protocol codec.

use crate::model::wire::task::protocol::{self as task_protocol, Frame, FrameKind};
use crate::model::wire::task::runtime::TaskRuntimeError;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use super::{LocalReader, LocalWriter};

pub(super) async fn send_frame(
    output: &mut LocalWriter,
    kind: FrameKind,
    payload: &[u8],
) -> Result<(), TaskRuntimeError> {
    let mut bytes = Vec::with_capacity(task_protocol::HEADER_BYTES + payload.len());
    task_protocol::write_frame(&mut bytes, kind, payload)
        .map_err(|_| TaskRuntimeError::Protocol)?;
    output
        .write_all(&bytes)
        .await
        .map_err(|_| TaskRuntimeError::Transport)?;
    output
        .flush()
        .await
        .map_err(|_| TaskRuntimeError::Transport)
}

// Callers pin this future across control/timer wakeups. Dropping a partially
// consumed read and constructing another would destroy frame boundaries.
pub(super) async fn read_frame(input: &mut LocalReader) -> Result<Option<Frame>, TaskRuntimeError> {
    let mut header = [0u8; task_protocol::HEADER_BYTES];
    match input.read(&mut header[..1]).await {
        Ok(0) => return Ok(None),
        Ok(_) => {}
        Err(_) => return Err(TaskRuntimeError::Transport),
    }
    input
        .read_exact(&mut header[1..])
        .await
        .map_err(|_| TaskRuntimeError::Protocol)?;
    let (kind, length) =
        task_protocol::decode_header(header).map_err(|_| TaskRuntimeError::Protocol)?;
    let mut payload = vec![0; length];
    input
        .read_exact(&mut payload)
        .await
        .map_err(|_| TaskRuntimeError::Protocol)?;
    Ok(Some(Frame { kind, payload }))
}

pub(super) async fn drain_diagnostics(mut input: LocalReader) {
    let mut bytes = [0u8; 8192];
    while let Ok(count) = input.read(&mut bytes).await {
        if count == 0 {
            break;
        }
    }
}

/// A local pump is owned by its enclosing shielded operation, never by observers.
pub(super) struct Pump(pub tokio::task::JoinHandle<()>);
impl Drop for Pump {
    fn drop(&mut self) {
        self.0.abort();
    }
}
