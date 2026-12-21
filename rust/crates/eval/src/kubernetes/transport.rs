// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixed-mode, binary Kubernetes exec. No helper framing or command policy here.

use std::{
    cell::RefCell,
    pin::Pin,
    rc::Rc,
    task::{Context, Poll},
};

use crate::execution::task_runtime::HelperTransport;
use crate::model::wire::task::runtime::{HelperExit, TaskRuntimeError};
use k8s_openapi::api::core::v1::Pod;
use kube::{
    Api,
    api::{AttachParams, AttachedProcess},
};
use tokio::io::{AsyncReadExt, AsyncWrite};

type SharedInput = Rc<RefCell<Box<dyn AsyncWrite + Unpin>>>;

/// Maximum bytes one observation probe may return; inspect documents are
/// small and truncation is never parsed as evidence.
const MAX_PROBE_BYTES: u64 = 1 << 20;

struct ExecCustody {
    process: RefCell<Option<AttachedProcess>>,
    // kube 0.98 closes the whole websocket when this writer reaches EOF.
    // Custody, not the request writer's observer, owns its lifetime.
    _stdin: SharedInput,
}

impl Drop for ExecCustody {
    fn drop(&mut self) {
        if let Some(process) = self.process.get_mut().take() {
            process.abort();
        }
    }
}

struct FramedInput(SharedInput);

impl AsyncWrite for FramedInput {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        Pin::new(&mut **self.0.borrow_mut()).poll_write(cx, buf)
    }
    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut **self.0.borrow_mut()).poll_flush(cx)
    }
    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        // Child EOF is an explicit frame. Closing this local writer must not
        // truncate stdout/stderr/status or turn local EOF into command success.
        self.poll_flush(cx)
    }
}

pub(crate) async fn open(
    api: &Api<Pod>,
    name: &str,
    container: &str,
    argv: Vec<String>,
) -> Result<HelperTransport, TaskRuntimeError> {
    let params = AttachParams::default()
        .container(container)
        .stdin(true)
        .stdout(true)
        .stderr(true)
        .tty(false);
    let mut process = api
        .exec(name, argv, &params)
        .await
        .map_err(|_| TaskRuntimeError::Transport)?;
    let input: Box<dyn AsyncWrite + Unpin> =
        Box::new(process.stdin().ok_or(TaskRuntimeError::Transport)?);
    let output = Box::new(process.stdout().ok_or(TaskRuntimeError::Transport)?);
    let stderr = Box::new(process.stderr().ok_or(TaskRuntimeError::Transport)?);
    let status = process.take_status().ok_or(TaskRuntimeError::Transport)?;
    let input = Rc::new(RefCell::new(input));
    let custody = Rc::new(ExecCustody {
        process: RefCell::new(Some(process)),
        _stdin: input.clone(),
    });
    let completion_custody = custody.clone();
    let completion = Box::pin(async move {
        let status = status.await.ok_or(TaskRuntimeError::Transport)?;
        let process = completion_custody
            .process
            .borrow_mut()
            .take()
            .ok_or(TaskRuntimeError::Transport)?;
        process
            .join()
            .await
            .map_err(|_| TaskRuntimeError::Transport)?;
        Ok(HelperExit {
            is_success: status.status.as_deref() == Some("Success"),
        })
    });
    Ok(HelperTransport {
        input: Box::new(FramedInput(input)),
        output,
        stderr,
        completion,
        custody: Box::new(custody),
    })
}

/// One bounded read-only observation command with fixed profile argv in the
/// workload container. This is a provider observation effect, not a task
/// command: no authored material enters argv and no framed helper runs.
pub(crate) async fn probe(
    api: &Api<Pod>,
    name: &str,
    container: &str,
    argv: &[String],
) -> Result<Vec<u8>, TaskRuntimeError> {
    let params = AttachParams::default()
        .container(container)
        .stdin(false)
        .stdout(true)
        .stderr(false)
        .tty(false);
    let mut process = api
        .exec(name, argv, &params)
        .await
        .map_err(|_| TaskRuntimeError::Transport)?;
    let output = process.stdout().ok_or(TaskRuntimeError::Transport)?;
    let mut bytes = Vec::new();
    let read = output
        .take(MAX_PROBE_BYTES + 1)
        .read_to_end(&mut bytes)
        .await
        .map_err(|_| TaskRuntimeError::Transport)?;
    let status = process
        .take_status()
        .ok_or(TaskRuntimeError::Transport)?
        .await
        .ok_or(TaskRuntimeError::Transport)?;
    process
        .join()
        .await
        .map_err(|_| TaskRuntimeError::Transport)?;
    if read > MAX_PROBE_BYTES as usize || status.status.as_deref() != Some("Success") {
        // Truncated or failed observation is uncertainty, never evidence.
        return Err(TaskRuntimeError::Transport);
    }
    Ok(bytes)
}
