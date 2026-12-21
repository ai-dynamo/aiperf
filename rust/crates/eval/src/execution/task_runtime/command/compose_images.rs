// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Image DATA projection through the ordinary retained framed install owner.

use crate::model::wire::task::protocol::{InstallRequest, MemberKind, TransferMember};
use crate::model::wire::task::runtime::TaskRuntimeError;

use super::{TaskRuntime, transfer::TransferReceipt};
use crate::execution::{
    Deadline,
    compose::images::{ComposeImagePayloads, stream::ArchiveStream},
    task_runtime::LocalBoxFuture,
};

impl TaskRuntime {
    /// Project one retained archive into this actual runtime through a checked
    /// framed install. The caller owns source association and destination scope.
    /// This neither imports an image nor admits a topology or Fresh verifier.
    pub fn install_compose_image_archive<'a>(
        &'a self,
        payloads: &ComposeImagePayloads,
        index: usize,
        destination: &str,
        deadline: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<TransferReceipt, TaskRuntimeError>> {
        let admitted = (|| {
            deadline
                .remaining()
                .map_err(|_| TaskRuntimeError::Deadline)?;
            self.ensure_open()?;
            let payload = payloads
                .descriptor()
                .payloads
                .get(index)
                .ok_or(TaskRuntimeError::Admission)?;
            let (root, name) = destination
                .rsplit_once('/')
                .ok_or(TaskRuntimeError::Admission)?;
            let owner = self.command_context()?;
            let request = InstallRequest {
                replace_directories: Vec::new(),
                root: if root.is_empty() {
                    "/".into()
                } else {
                    root.into()
                },
                uid: owner.uid,
                gid: owner.gid,
                members: vec![TransferMember {
                    path: name.into(),
                    kind: MemberKind::File,
                    mode: 0o600,
                    length: payload.archive.length,
                    sha256: payload.archive.sha256,
                }],
            };
            request.encode().map_err(|_| TaskRuntimeError::Admission)?;
            let input = ArchiveStream::new(payloads, index, self.state.resource.reaper.clone())
                .map_err(|_| TaskRuntimeError::Admission)?;
            Ok((request, input))
        })();
        let (request, input) = match admitted {
            Ok(admitted) => admitted,
            Err(error) => return Box::pin(async move { Err(error) }),
        };
        let state = self.state.clone();
        // Keep the actual reaper registration through the encompassing framed
        // result, not just through source EOF. An abandoned in-flight disk read
        // separately retains pending custody until its off-thread cleanup.
        let pending = state.resource.reaper.register_pending_work();
        self.transfer(deadline, move |_| async move {
            let _pending = pending;
            super::transfer::install_operation(&state.resource, request, Box::new(input)).await
        })
    }
}
