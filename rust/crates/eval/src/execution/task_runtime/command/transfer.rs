// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Serialized framed transfers and pre-activation user resolution.

use std::{cell::Cell, io::SeekFrom, rc::Rc};

use crate::model::wire::task::protocol::{
    self as task_protocol, ExportRequest, FrameKind, InstallRequest, MemberKind, ResolveRequest,
    SessionEvent, SessionValidator, TransferMember,
};
use crate::model::wire::task::runtime::{
    HelperMode, OwnedTaskIdentity, TaskCommandContext, TaskRuntimeError,
};
use aiperf_core::clock::timeout;
use sha2::{Digest, Sha256};
use tokio::{
    io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt},
    sync::oneshot,
};

use super::super::{
    HelperTransport, LocalBoxFuture, LocalReader, LocalWriter, TaskCaptureError,
    TaskContextRequest, TaskHomePolicy, TaskUserResolution,
    lifecycle::nanos,
    transport::{Pump, drain_diagnostics, read_frame, send_frame},
};
use super::{Phase, RuntimeState, TaskCommand, TaskRuntime};
use crate::execution::Deadline;

/// Exact-generation transfer completion, never constructible from provider observations.
pub struct TransferReceipt {
    identity: OwnedTaskIdentity,
    members: Vec<TransferMember>,
    bytes: u64,
    missing_paths: Vec<String>,
    private_root: Option<String>,
}
impl TransferReceipt {
    /// Resource incarnation whose completed transfer was validated.
    pub fn identity(&self) -> &OwnedTaskIdentity {
        &self.identity
    }
    /// Validated declared inventory, in stream order.
    pub fn members(&self) -> &[TransferMember] {
        &self.members
    }
    /// Exact file and link-target bytes validated before receipt construction.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    /// Descriptive path of an exclusively installed private root. This receipt
    /// is data, not live authority for reopening a task or authorizing commands.
    pub fn private_root(&self) -> Option<&str> {
        self.private_root.as_deref()
    }
    /// Explicitly optional selections that were absent, never unreadable.
    pub fn missing_paths(&self) -> &[String] {
        &self.missing_paths
    }
}

/// Immutable actual helper attachment, never a view of adopted task identity.
#[derive(Clone, Eq, PartialEq)]
pub(super) struct RootAttachment {
    pub(super) identity: OwnedTaskIdentity,
    epoch: u64,
}
impl RootAttachment {
    fn capture(resource: &super::TaskResourceState) -> Self {
        Self {
            identity: resource.identity.borrow().clone(),
            epoch: resource.restart_epoch.get(),
        }
    }

    pub(super) fn verify(
        &self,
        resource: &super::TaskResourceState,
    ) -> Result<(), TaskRuntimeError> {
        if self.identity != *resource.identity.borrow()
            || self.epoch != resource.restart_epoch.get()
        {
            Err(TaskRuntimeError::Identity)
        } else {
            Ok(())
        }
    }
}

// No runtime/resource back-reference: the original lifecycle registry must keep
// these actual controls without creating resource -> control -> runtime cycles.
pub(in crate::execution::task_runtime) struct PrivateRootControl {
    transport: Rc<std::cell::RefCell<Option<HelperTransport>>>,
    validator: Rc<std::cell::RefCell<SessionValidator>>,
    _diagnostics: Rc<Pump>,
    pub(super) retired: Rc<Cell<bool>>,
    uncertain: Cell<bool>,
    attachment: RootAttachment,
    retirement_started: Cell<bool>,
    retirement_result: Cell<Option<Result<(), TaskRuntimeError>>>,
    changed: tokio::sync::Notify,
}

// The command record retains actual root control, never a runtime back-reference.
// The weak window prevents reusing this capability on a successor view.
pub(super) struct RootCommandBinding {
    window: std::rc::Weak<RuntimeState>,
    control: Rc<PrivateRootControl>,
}
impl RootCommandBinding {
    pub(super) fn check(&self, runtime: &Rc<RuntimeState>) -> Result<(), TaskRuntimeError> {
        let window = self.window.upgrade().ok_or(TaskRuntimeError::Closed)?;
        if !Rc::ptr_eq(&window, runtime) || window.is_retired.get() {
            return Err(TaskRuntimeError::Identity);
        }
        self.control.attachment.verify(&runtime.resource)?;
        if self.control.retired.get()
            || self.control.retirement_started.get()
            || self.control.uncertain.get()
            || self.control.transport.borrow().is_none()
        {
            return Err(TaskRuntimeError::Uncertain);
        }
        Ok(())
    }

    pub(super) async fn verify(&self, runtime: &Rc<RuntimeState>) -> Result<(), TaskRuntimeError> {
        self.check(runtime)?;
        // Readiness deliberately leaves this SAME helper running with root FDs.
        // Poll only its actual completion; process exit is never retirement proof.
        // The RefCell borrow ends inside this always-ready poll, before any await.
        std::future::poll_fn(|cx| {
            let result = {
                let mut slot = self.control.transport.borrow_mut();
                let Some(transport) = slot.as_mut() else {
                    return std::task::Poll::Ready(Err(TaskRuntimeError::Uncertain));
                };
                transport.completion.as_mut().poll(cx)
            };
            std::task::Poll::Ready(match result {
                std::task::Poll::Pending => Ok(()),
                std::task::Poll::Ready(result) => {
                    self.control.uncertain.set(true);
                    match result {
                        Ok(status) if !status.is_success => Err(TaskRuntimeError::Transport),
                        Ok(_) => Err(TaskRuntimeError::Uncertain),
                        Err(error) => Err(error),
                    }
                }
            })
        })
        .await
    }
}

async fn retire_control(
    control: Rc<PrivateRootControl>,
) -> Result<RootAttachment, TaskRuntimeError> {
    if !control.retirement_started.replace(true) {
        let original = control.clone();
        tokio::task::spawn_local(async move {
            let result = retire_control_operation(&original).await;
            original.retirement_result.set(Some(result));
            original.changed.notify_waiters();
        });
    }
    loop {
        let changed = control.changed.notified();
        if let Some(result) = control.retirement_result.get() {
            return result.map(|()| control.attachment.clone());
        }
        changed.await;
    }
}

async fn retire_control_operation(control: &PrivateRootControl) -> Result<(), TaskRuntimeError> {
    if control.uncertain.get() {
        return Err(TaskRuntimeError::Uncertain);
    }
    let mut transport = control
        .transport
        .borrow_mut()
        .take()
        .ok_or(TaskRuntimeError::Uncertain)?;
    let result = async {
        send_frame(&mut transport.input, FrameKind::RetirePrivateRoot, &[]).await?;
        while let Some(frame) = read_frame(&mut transport.output).await? {
            if !matches!(
                control
                    .validator
                    .borrow_mut()
                    .accept(frame)
                    .map_err(|_| TaskRuntimeError::Protocol)?,
                SessionEvent::TransferComplete
            ) {
                return Err(TaskRuntimeError::Protocol);
            }
        }
        if !control.validator.borrow().is_terminal() {
            return Err(TaskRuntimeError::Uncertain);
        }
        if !transport.completion.as_mut().await?.is_success {
            return Err(TaskRuntimeError::Transport);
        }
        // This stream was admitted and stamped before installation. Its original
        // held root cannot become a successor's root when task identity changes.
        control.retired.set(true);
        Ok(())
    }
    .await;
    if result.is_err() {
        control.uncertain.set(true);
        *control.transport.borrow_mut() = Some(transport);
    }
    result
}

pub(super) async fn wait_private_transfers(life: &super::TaskLife) {
    loop {
        let changed = life.private_changed.notified();
        if life.private_transfers.get() == 0 {
            return;
        }
        changed.await;
    }
}

pub(in crate::execution::task_runtime) async fn retire_registered_private_roots(
    life: &super::TaskLife,
) -> Result<(), TaskRuntimeError> {
    wait_private_transfers(life).await;
    let roots = life.private_roots.borrow().clone();
    let mut failure = life
        .private_preparation_failed
        .get()
        .then_some(TaskRuntimeError::Uncertain);
    for root in roots {
        // Another root may have been archived while a previous retirement was
        // awaiting its acknowledgment. Close this root's admission only after
        // that original operation settles; retire_control does so before yielding.
        wait_private_transfers(life).await;
        if let Err(error) = retire_control(root).await {
            failure.get_or_insert(error);
        }
    }
    failure.map_or(Ok(()), Err)
}

/// Original live private-root handle. The retained helper transport owns the
/// original remote parent/root FDs; no path, inode DTO or receipt constructs it.
/// Dropping this handle leaves original lifecycle custody and retirement intact.
pub struct PreparedPrivateRoot {
    window: Rc<RuntimeState>,
    attachment: RootAttachment,
    root: String,
    members: Vec<TransferMember>,
    bytes: u64,
    transport: Rc<std::cell::RefCell<Option<HelperTransport>>>,
    retired: Rc<Cell<bool>>,
    control: Rc<PrivateRootControl>,
}
impl PreparedPrivateRoot {
    /// Descriptive original root label, not independent filesystem authority.
    pub fn path(&self) -> &str {
        &self.root
    }
    /// Original resource incarnation whose live helper owns this root.
    pub fn identity(&self) -> &OwnedTaskIdentity {
        &self.attachment.identity
    }
}

/// Unpublished native data. Public fields alone grant no restore authority.
/// Only the actual producer retains private original capture custody; data-only
/// construction cannot create it. Publication still requires original retirement.
pub struct PrivateRootArchive {
    /// Exact native member metadata, including modification nanoseconds.
    pub members: Vec<task_protocol::PrivateArchiveMember>,
    /// Shared original anonymous payload in member order, including raw links.
    /// Sharing retains the same held object without allocating another descriptor.
    /// Read by explicit offset; descriptor clones still share cursor state.
    pub payload: std::sync::Arc<std::fs::File>,
    /// Explicit optional selections that were absent, not unreadable.
    pub missing_paths: Vec<String>,
    /// Special nodes omitted without opening payloads; distinct from absent paths.
    pub omitted_paths: Vec<String>,
    pub(super) native_origin: Option<super::native_restore::NativeArchiveOrigin>,
}

impl PrivateRootArchive {
    /// Data-only construction for imports and fixtures. This never creates
    /// original capture provenance or privileged native restoration authority.
    pub fn untrusted_data(
        members: Vec<task_protocol::PrivateArchiveMember>,
        payload: std::fs::File,
        missing_paths: Vec<String>,
        omitted_paths: Vec<String>,
    ) -> Self {
        Self::untrusted_shared_data(
            members,
            std::sync::Arc::new(payload),
            missing_paths,
            omitted_paths,
        )
    }

    pub(super) fn untrusted_shared_data(
        members: Vec<task_protocol::PrivateArchiveMember>,
        payload: std::sync::Arc<std::fs::File>,
        missing_paths: Vec<String>,
        omitted_paths: Vec<String>,
    ) -> Self {
        Self {
            members,
            payload,
            missing_paths,
            omitted_paths,
            native_origin: None,
        }
    }
}

impl TaskRuntime {
    /// Start an Agent command qualified by its actual original private root.
    /// The same command kernel retains this capability independently of callers.
    pub fn start_with_private_root<'a>(
        &'a self,
        root: &PreparedPrivateRoot,
        command: TaskCommand,
        admission: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<super::TaskCommandSession, TaskRuntimeError>> {
        let binding = match self.private_root_command_binding(root) {
            Ok(binding) => binding,
            Err(error) => return Box::pin(async move { Err(error) }),
        };
        self.start_registered(command, None, None, None, None, Some(binding), admission)
    }

    pub(super) fn private_root_command_binding(
        &self,
        root: &PreparedPrivateRoot,
    ) -> Result<Rc<RootCommandBinding>, TaskRuntimeError> {
        self.ensure_open()?;
        if self.state.phase.get() != Phase::AgentActive {
            return Err(TaskRuntimeError::Phase);
        }
        if !Rc::ptr_eq(&self.state, &root.window) {
            return Err(TaskRuntimeError::Identity);
        }
        let binding = Rc::new(RootCommandBinding {
            window: Rc::downgrade(&root.window),
            control: root.control.clone(),
        });
        binding.check(&self.state)?;
        Ok(binding)
    }

    /// Install declared members with helper no-follow validation and private completion.
    pub fn install<'a>(
        &'a self,
        request: InstallRequest,
        input: LocalReader,
        deadline: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<TransferReceipt, TaskRuntimeError>> {
        if request.encode().is_err() {
            return Box::pin(async { Err(TaskRuntimeError::Admission) });
        }
        let state = self.state.clone();
        self.transfer(deadline, move |_| async move {
            install_operation(&state.resource, request, input).await
        })
    }

    /// Prepare a create-new 0700 root while retaining its original helper FDs.
    /// Readiness is nonterminal; only later qualified retirement clears its barrier.
    pub fn prepare_private_root<'a>(
        &'a self,
        request: InstallRequest,
        input: LocalReader,
        deadline: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<PreparedPrivateRoot, TaskRuntimeError>> {
        let admitted = request.validate_private_root().is_ok()
            && self.state.resource.role == crate::model::wire::task::runtime::TaskRole::Agent
            && matches!(
                self.state.phase.get(),
                Phase::HarnessReady | Phase::AgentActive
            )
            && self
                .command_context()
                .is_ok_and(|context| request.uid == context.uid && request.gid == context.gid);
        if !admitted {
            return Box::pin(async { Err(TaskRuntimeError::Admission) });
        }
        let state = self.state.clone();
        self.transfer_private(deadline, true, move |settled| async move {
            let dispatched = Rc::new(Cell::new(false));
            let installed = install_operation_kind(
                &state.resource,
                request,
                input,
                FrameKind::InstallPrivateRoot,
                Some(dispatched.clone()),
            )
            .await;
            if installed.is_err() && !dispatched.get() {
                settled.set(true);
            }
            let installed = installed?;
            let Installed::Prepared {
                attachment,
                root,
                members,
                bytes,
                transport,
                validator,
                diagnostics,
            } = installed
            else {
                return Err(TaskRuntimeError::Protocol);
            };
            let retired = Rc::new(Cell::new(false));
            let transport = Rc::new(std::cell::RefCell::new(Some(transport)));
            let control = Rc::new(PrivateRootControl {
                transport: transport.clone(),
                validator: Rc::new(std::cell::RefCell::new(validator)),
                _diagnostics: Rc::new(diagnostics),
                retired: retired.clone(),
                uncertain: Cell::new(false),
                attachment: attachment.clone(),
                retirement_started: Cell::new(false),
                retirement_result: Cell::new(None),
                changed: tokio::sync::Notify::new(),
            });
            {
                let mut roots = state.resource.life.private_roots.borrow_mut();
                roots.retain(|root| !root.retired.get());
                roots.push(control.clone());
            }
            settled.set(true);
            check_identity(&state.resource).await?;
            attachment.verify(&state.resource)?;
            Ok(PreparedPrivateRoot {
                window: state,
                attachment,
                root,
                members,
                bytes,
                transport,
                retired,
                control,
            })
        })
    }

    fn check_private_root(&self, root: &PreparedPrivateRoot) -> Result<(), TaskRuntimeError> {
        self.ensure_open()?;
        root.attachment.verify(&self.state.resource)?;
        if !Rc::ptr_eq(&self.state, &root.window) || root.identity() != &self.identity() {
            return Err(TaskRuntimeError::Identity);
        }
        if self.state.phase.get() != Phase::AgentClosed {
            return Err(TaskRuntimeError::Phase);
        }
        if self.has_live_command() {
            return Err(TaskRuntimeError::Busy);
        }
        if root.retired.get()
            || root.control.retirement_started.get()
            || root.control.uncertain.get()
            || root.transport.borrow().is_none()
        {
            return Err(TaskRuntimeError::Uncertain);
        }
        Ok(())
    }

    /// Archive explicit non-root session/log selections through the original
    /// held helper descriptors. No selected link grants credential-home traversal.
    /// Returned data is unpublished until actual original retirement qualifies.
    pub fn archive_private_root<'a>(
        &'a self,
        root: &'a mut PreparedPrivateRoot,
        paths: Vec<String>,
        deadline: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<PrivateRootArchive, TaskCaptureError>> {
        Box::pin(async move {
            self.check_private_root(root)?;
            let request = ExportRequest {
                root: root.root.clone(),
                paths,
                max_bytes: u64::MAX,
                exclude: Vec::new(),
            };
            if request.paths.is_empty()
                || request.paths.iter().any(|path| path == ".")
                || request.encode().is_err()
            {
                return Err(TaskRuntimeError::Admission.into());
            }
            let control = root.control.clone();
            let source_paths = request.paths.clone();
            let state = self.state.clone();
            let operation_deadline = deadline.clone();
            let result = self
                .transfer_private(deadline, false, move |settled| async move {
                    let remaining = match operation_deadline.remaining() {
                        Ok(remaining) => remaining,
                        Err(_) => {
                            settled.set(true);
                            return Err(TaskRuntimeError::Deadline);
                        }
                    };
                    let mut transport = control
                        .transport
                        .borrow_mut()
                        .take()
                        .ok_or(TaskRuntimeError::Uncertain)?;
                    let result = timeout(
                        &state.resource.clock,
                        nanos(remaining),
                        private_archive_operation(
                            &state.resource,
                            &control.attachment,
                            request,
                            &mut transport,
                            &settled,
                        ),
                    )
                    .await
                    .unwrap_or(Err(TaskCaptureError::Runtime(TaskRuntimeError::Deadline)));
                    match result {
                        Ok(archive) => {
                            *control.transport.borrow_mut() = Some(transport);
                            Ok(Ok(archive))
                        }
                        Err(error) if settled.get() => {
                            *control.transport.borrow_mut() = Some(transport);
                            Ok(Err(error))
                        }
                        Err(TaskCaptureError::Runtime(error)) => {
                            control.uncertain.set(true);
                            *control.transport.borrow_mut() = Some(transport);
                            Err(error)
                        }
                        Err(TaskCaptureError::Unavailable) => {
                            control.uncertain.set(true);
                            *control.transport.borrow_mut() = Some(transport);
                            Err(TaskRuntimeError::Uncertain)
                        }
                    }
                })
                .await?;
            let mut archive = result?;
            self.check_private_root(root)?;
            archive.bind_native_origin(
                self.state.clone(),
                root.attachment.clone(),
                root.retired.clone(),
                source_paths,
            )?;
            Ok(archive)
        })
    }

    /// Restore only original sealed native capture into this actual later Agent
    /// window's private root. This does not select resume/load mode. Imported or
    /// reconstructed data has no privileged ownership authority.
    pub fn restore_private_root<'a>(
        &'a self,
        root: &'a mut PreparedPrivateRoot,
        source: &'a PrivateRootArchive,
        deadline: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<TransferReceipt, TaskRuntimeError>> {
        Box::pin(async move {
            let allowance = self.agent_allowance()?;
            root.attachment.verify(&self.state.resource)?;
            if !Rc::ptr_eq(&self.state, &root.window) || root.identity() != &self.identity() {
                return Err(TaskRuntimeError::Identity);
            }
            if self.has_live_command() {
                return Err(TaskRuntimeError::Busy);
            }
            if root.retired.get()
                || root.control.retirement_started.get()
                || root.control.uncertain.get()
                || root.transport.borrow().is_none()
            {
                return Err(TaskRuntimeError::Uncertain);
            }
            let bounded = match allowance {
                Some(allowance) => {
                    let original = Deadline::from_started(
                        allowance.clock().clone(),
                        crate::model::wire::execution_error::EvalExecutionPhase::Agent,
                        allowance.started_ns(),
                        std::time::Duration::from_nanos(allowance.timeout_ns()),
                    );
                    if original
                        .remaining()
                        .map_err(|_| TaskRuntimeError::Deadline)?
                        <= deadline
                            .remaining()
                            .map_err(|_| TaskRuntimeError::Deadline)?
                    {
                        original
                    } else {
                        deadline.clone()
                    }
                }
                None => deadline.clone(),
            };
            let original = source.original_native_data(self, &root.retired)?;
            let PrivateRootArchive {
                members,
                payload,
                missing_paths,
                omitted_paths,
                ..
            } = original;
            // Only data enters this blocking validator; neither original runtime,
            // private capture provenance nor helper/root authority crosses threads.
            let checked = tokio::task::spawn_blocking(move || {
                let archive = PrivateRootArchive::untrusted_shared_data(
                    members,
                    payload,
                    missing_paths,
                    omitted_paths,
                );
                archive.validate_native_data()?;
                Ok::<_, TaskRuntimeError>((
                    archive.members,
                    archive.payload,
                    archive.missing_paths,
                    archive.omitted_paths,
                ))
            });
            let remaining = bounded
                .remaining()
                .map_err(|_| TaskRuntimeError::Deadline)?;
            let (members, payload, missing_paths, omitted_paths) =
                timeout(&self.state.resource.clock, nanos(remaining), checked)
                    .await
                    .map_err(|_| TaskRuntimeError::Deadline)?
                    .map_err(|_| TaskRuntimeError::Transport)??;
            let data = PrivateRootArchive::untrusted_shared_data(
                members,
                payload,
                missing_paths,
                omitted_paths,
            );
            self.ensure_open()?;
            if self.state.phase.get() != Phase::AgentActive {
                return Err(TaskRuntimeError::Phase);
            }
            if self.has_live_command() {
                return Err(TaskRuntimeError::Busy);
            }
            let receipt_members = data
                .members
                .iter()
                .map(|member| member.member.clone())
                .collect::<Vec<_>>();
            let bytes = total_bytes(&receipt_members)?;
            let missing_paths = data.missing_paths.clone();
            // Keep original control custody recoverable when admission expires
            // before the worker starts; an unsettled stream still stays fenced.
            let operation_control = root.control.clone();
            let operation_deadline = bounded.clone();
            // Observation/settlement can finish after Agent expiry. Only the
            // original allowance admits restore data; this extra bounded wait
            // can complete an in-flight frame and abort through the same helper.
            let settlement_deadline = Deadline::from_timeout(
                self.state.resource.clock.clone(),
                bounded
                    .remaining()
                    .map_err(|_| TaskRuntimeError::Deadline)?
                    .saturating_add(std::time::Duration::from_secs(60)),
            );
            let observation_deadline = settlement_deadline.clone();
            let state = self.state.clone();
            let result = self
                .transfer_private(&settlement_deadline, false, move |settled| async move {
                    if operation_deadline.remaining().is_err() {
                        settled.set(true);
                        return Err(TaskRuntimeError::Deadline);
                    }
                    let remaining = observation_deadline
                        .remaining()
                        .map_err(|_| TaskRuntimeError::Deadline)?;
                    let mut transport = operation_control
                        .transport
                        .borrow_mut()
                        .take()
                        .ok_or(TaskRuntimeError::Uncertain)?;
                    let result = timeout(
                        &state.resource.clock,
                        nanos(remaining),
                        super::native_restore::restore_operation(
                            &state.resource,
                            &operation_control.attachment,
                            &data,
                            &mut transport,
                            &settled,
                            &operation_deadline,
                        ),
                    )
                    .await
                    .unwrap_or(Err(TaskRuntimeError::Deadline));
                    match result {
                        Ok(()) => {
                            *operation_control.transport.borrow_mut() = Some(transport);
                            Ok(Ok(()))
                        }
                        Err(error) if settled.get() => {
                            *operation_control.transport.borrow_mut() = Some(transport);
                            Ok(Err(error))
                        }
                        Err(error) => {
                            operation_control.uncertain.set(true);
                            *operation_control.transport.borrow_mut() = Some(transport);
                            Err(error)
                        }
                    }
                })
                .await;
            result??;
            self.ensure_open()?;
            root.attachment.verify(&self.state.resource)?;
            Ok(TransferReceipt {
                identity: root.attachment.identity.clone(),
                members: receipt_members,
                bytes,
                missing_paths,
                private_root: None,
            })
        })
    }

    /// Consume actual original root custody after archival and Agent quiescence.
    /// Uses only a bounded control-transfer deadline, never another Agent command
    /// or restarted Agent allowance. Completion requires terminal/status/generation.
    pub fn retire_private_root<'a>(
        &'a self,
        root: PreparedPrivateRoot,
        deadline: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<TransferReceipt, TaskRuntimeError>> {
        Box::pin(async move {
            self.check_private_root(&root)?;
            let state = self.state.clone();
            self.transfer_private(deadline, false, move |_| async move {
                check_identity(&state.resource).await?;
                root.attachment.verify(&state.resource)?;
                let retired = retire_control(root.control.clone()).await?;
                if retired != root.attachment {
                    return Err(TaskRuntimeError::Identity);
                }
                check_identity(&state.resource).await?;
                Ok(TransferReceipt {
                    identity: retired.identity,
                    members: root.members,
                    bytes: root.bytes,
                    missing_paths: Vec::new(),
                    private_root: Some(root.root),
                })
            })
            .await
        })
    }

    /// Retire the original registered roots even when their preparation observer
    /// was dropped. This consumes no reconstructed handle or fresh Agent budget.
    pub async fn retire_private_resources(
        &self,
        quiescence: &super::TaskQuiescence,
        deadline: &Deadline,
    ) -> Result<(), TaskRuntimeError> {
        self.validate_quiescence(quiescence, deadline).await?;
        let remaining = deadline
            .remaining()
            .map_err(|_| TaskRuntimeError::Deadline)?;
        timeout(
            &self.state.resource.clock,
            nanos(remaining),
            retire_registered_private_roots(&self.state.resource.life),
        )
        .await
        .map_err(|_| TaskRuntimeError::Deadline)??;
        self.validate_quiesced_resources(quiescence, deadline).await
    }

    /// Export into a private quarantine first. No partial helper bytes reach the
    /// caller's output before inventory, digests, terminal/status and identity validate.
    pub fn export<'a>(
        &'a self,
        request: ExportRequest,
        output: LocalWriter,
        deadline: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<TransferReceipt, TaskRuntimeError>> {
        self.export_selected(request, output, deadline, false)
    }

    /// Explicitly allow absent selections, returning every omission in the receipt.
    /// Unreadable files, extra members and incomplete transfers still fail closed.
    pub fn export_optional<'a>(
        &'a self,
        request: ExportRequest,
        output: LocalWriter,
        deadline: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<TransferReceipt, TaskRuntimeError>> {
        self.export_selected(request, output, deadline, true)
    }

    /// Retain the validated private export file without copying its payload into
    /// a caller's memory. Missing optional selections remain explicit in the receipt.
    pub fn export_optional_spooled<'a>(
        &'a self,
        request: ExportRequest,
        deadline: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<(TransferReceipt, tempfile::NamedTempFile), TaskRuntimeError>>
    {
        if request.encode().is_err() {
            return Box::pin(async { Err(TaskRuntimeError::Admission) });
        }
        let state = self.state.clone();
        self.transfer(deadline, move |is_complete| async move {
            let (receipt, quarantine, file) =
                export_operation(&state.resource, request, true, &is_complete).await?;
            drop(quarantine);
            Ok((receipt, file))
        })
    }

    fn export_selected<'a>(
        &'a self,
        request: ExportRequest,
        mut output: LocalWriter,
        deadline: &'a Deadline,
        allow_missing: bool,
    ) -> LocalBoxFuture<'a, Result<TransferReceipt, TaskRuntimeError>> {
        if request.encode().is_err() {
            return Box::pin(async { Err(TaskRuntimeError::Admission) });
        }
        let state = self.state.clone();
        self.transfer(deadline, move |is_complete| async move {
            let (receipt, mut quarantine, _file) =
                export_operation(&state.resource, request, allow_missing, &is_complete).await?;
            quarantine
                .seek(SeekFrom::Start(0))
                .await
                .map_err(|_| TaskRuntimeError::Transport)?;
            tokio::io::copy(&mut quarantine, &mut output)
                .await
                .map_err(|_| TaskRuntimeError::Transport)?;
            output
                .flush()
                .await
                .map_err(|_| TaskRuntimeError::Transport)?;
            Ok(receipt)
        })
    }

    /// Resolve environment readiness from the provider's unmerged startup context.
    /// Phase and Agent-provider overlays are deliberately not inputs to this API.
    pub fn resolve_context<'a>(
        &'a self,
        user: Option<&str>,
        cwd: Option<&str>,
        environment: &std::collections::BTreeMap<String, String>,
        deadline: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<TaskCommandContext, TaskRuntimeError>> {
        if self.state.phase.get() != Phase::HarnessReady {
            return Box::pin(async { Err(TaskRuntimeError::Phase) });
        }
        let user = user.map(str::to_owned);
        let cwd = cwd.map(str::to_owned);
        let environment = environment.clone();
        let state = self.state.clone();
        self.transfer(deadline, move |_| async move {
            let identity = state.resource.identity.borrow().clone();
            let mut request = state.resource.mechanism.baseline_context(&identity).await?;
            if let Some(user) = user {
                request.user = TaskUserResolution::Lookup(user);
            }
            if let Some(cwd) = cwd {
                request.cwd = cwd;
            }
            request.environment.extend(environment);
            resolve_context(&state.resource, request).await
        })
    }

    /// Resolve an authored numeric/named phase user before Agent mutation.
    /// The caller retains this immutable value for root Harness or verifier use.
    pub fn resolve_user<'a>(
        &'a self,
        user: &'a str,
        deadline: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<TaskCommandContext, TaskRuntimeError>> {
        if self.state.phase.get() != Phase::HarnessReady {
            return Box::pin(async { Err(TaskRuntimeError::Phase) });
        }
        let context = match self.command_context() {
            Ok(context) => context,
            Err(error) => return Box::pin(async move { Err(error) }),
        };
        let user = user.to_owned();
        if (ResolveRequest { name: user.clone() }).encode().is_err() {
            return Box::pin(async { Err(TaskRuntimeError::Admission) });
        }
        let mut request =
            self.state
                .context_request
                .clone()
                .unwrap_or_else(|| TaskContextRequest {
                    user: TaskUserResolution::Lookup(user.clone()),
                    cwd: context.cwd.clone(),
                    environment: context.environment.clone(),
                    home_policy: TaskHomePolicy::Preserve,
                });
        request.user = TaskUserResolution::Lookup(user);
        let state = self.state.clone();
        self.transfer(deadline, move |_| async move {
            resolve_context(&state.resource, request).await
        })
    }

    pub(super) fn transfer<'a, T: 'static, F>(
        &'a self,
        deadline: &'a Deadline,
        operation: impl FnOnce(Rc<Cell<bool>>) -> F + 'static,
    ) -> LocalBoxFuture<'a, Result<T, TaskRuntimeError>>
    where
        F: std::future::Future<Output = Result<T, TaskRuntimeError>> + 'static,
    {
        self.transfer_inner(deadline, false, false, operation)
    }

    fn transfer_private<'a, T: 'static, F>(
        &'a self,
        deadline: &'a Deadline,
        is_preparation: bool,
        operation: impl FnOnce(Rc<Cell<bool>>) -> F + 'static,
    ) -> LocalBoxFuture<'a, Result<T, TaskRuntimeError>>
    where
        F: std::future::Future<Output = Result<T, TaskRuntimeError>> + 'static,
    {
        self.transfer_inner(deadline, true, is_preparation, operation)
    }

    fn transfer_inner<'a, T: 'static, F>(
        &'a self,
        deadline: &'a Deadline,
        retain_on_close: bool,
        is_preparation: bool,
        operation: impl FnOnce(Rc<Cell<bool>>) -> F + 'static,
    ) -> LocalBoxFuture<'a, Result<T, TaskRuntimeError>>
    where
        F: std::future::Future<Output = Result<T, TaskRuntimeError>> + 'static,
    {
        if deadline.remaining().is_err() {
            return Box::pin(async { Err(TaskRuntimeError::Deadline) });
        }
        let admitted = self.ensure_open().and_then(|()| {
            if self.has_live_command() {
                return Err(TaskRuntimeError::Busy);
            }
            if self.state.phase.get() == Phase::Quiescing {
                return Err(TaskRuntimeError::Phase);
            }
            if retain_on_close {
                let life = &self.state.resource.life;
                life.private_transfers.set(
                    life.private_transfers
                        .get()
                        .checked_add(1)
                        .ok_or(TaskRuntimeError::Uncertain)?,
                );
            }
            self.state.resource.transfer.set(true);
            Ok(())
        });
        if let Err(error) = admitted {
            return Box::pin(async move { Err(error) });
        }
        let state = self.state.clone();
        let (sender, receiver) = oneshot::channel();
        tokio::task::spawn_local(async move {
            let closed = state.resource.life.changed.notified();
            let is_complete = Rc::new(Cell::new(false));
            let result = if retain_on_close {
                operation(is_complete.clone()).await
            } else {
                tokio::select! {
                    biased;
                    result = operation(is_complete.clone()) => result,
                    _ = closed => Err(TaskRuntimeError::Closed),
                }
            };
            // Validated completion or an explicit export refusal with delivered
            // failure status and exact identity releases custody on failure.
            // Protocol/Identity alone do not prove
            // completion: malformed midstream bytes or generation loss stay fenced.
            // A canceled receiver never drops an in-flight transfer's custody.
            if result.is_ok() || is_complete.get() {
                state.resource.transfer.set(false);
            }
            if retain_on_close {
                let life = &state.resource.life;
                life.private_transfers.set(life.private_transfers.get() - 1);
                if is_preparation && result.is_err() && !is_complete.get() {
                    life.private_preparation_failed.set(true);
                }
                life.private_changed.notify_waiters();
            }
            let _ = sender.send(result);
        });
        Box::pin(async move {
            let remaining = deadline
                .remaining()
                .map_err(|_| TaskRuntimeError::Deadline)?;
            timeout(&self.state.resource.clock, nanos(remaining), receiver)
                .await
                .map_err(|_| TaskRuntimeError::Deadline)?
                .map_err(|_| TaskRuntimeError::Uncertain)?
        })
    }
}

pub(in crate::execution::task_runtime) async fn resolve_context(
    resource: &Rc<super::TaskResourceState>,
    request: TaskContextRequest,
) -> Result<TaskCommandContext, TaskRuntimeError> {
    let (mode, payload) = match request.user {
        TaskUserResolution::Lookup(name) => (
            HelperMode::CommandV2,
            Some(
                ResolveRequest { name }
                    .encode()
                    .map_err(|_| TaskRuntimeError::Admission)?,
            ),
        ),
        TaskUserResolution::BackendDefault => (HelperMode::CurrentIdentityV2, None),
    };
    let mut transport = attach(resource, mode).await?;
    let _diagnostics = drain(&mut transport);
    if let Some(payload) = payload {
        send_frame(&mut transport.input, FrameKind::Resolve, &payload).await?;
    }
    let mut validator = SessionValidator::resolve();
    let mut user = None;
    while let Some(frame) = read_frame(&mut transport.output).await? {
        match validator
            .accept(frame)
            .map_err(|_| TaskRuntimeError::Protocol)?
        {
            SessionEvent::Resolved(resolved) => user = Some(resolved),
            _ => return Err(TaskRuntimeError::Protocol),
        }
    }
    finish(resource, &mut transport, &validator).await?;
    let user = user.ok_or(TaskRuntimeError::Uncertain)?;
    let mut environment = request.environment;
    if matches!(request.home_policy, TaskHomePolicy::ResolvedUserDefault) {
        environment.entry("HOME".into()).or_insert(user.home);
    }
    Ok(TaskCommandContext {
        cwd: request.cwd,
        environment,
        uid: user.uid,
        gid: user.gid,
        groups: user.groups,
    })
}

pub(super) async fn install_operation(
    resource: &Rc<super::TaskResourceState>,
    request: InstallRequest,
    input: LocalReader,
) -> Result<TransferReceipt, TaskRuntimeError> {
    match install_operation_kind(resource, request, input, FrameKind::Install, None).await? {
        Installed::Complete(receipt) => Ok(receipt),
        Installed::Prepared { .. } => Err(TaskRuntimeError::Protocol),
    }
}

enum Installed {
    Complete(TransferReceipt),
    Prepared {
        attachment: RootAttachment,
        root: String,
        members: Vec<TransferMember>,
        bytes: u64,
        transport: HelperTransport,
        validator: SessionValidator,
        diagnostics: Pump,
    },
}

async fn install_operation_kind(
    resource: &Rc<super::TaskResourceState>,
    request: InstallRequest,
    mut input: LocalReader,
    kind: FrameKind,
    dispatched: Option<Rc<Cell<bool>>>,
) -> Result<Installed, TaskRuntimeError> {
    let payload = request.encode().map_err(|_| TaskRuntimeError::Admission)?;
    let root = request.root;
    let is_private = kind == FrameKind::InstallPrivateRoot;
    let members = request.members;
    let expected = total_bytes(&members)?;
    let mut transport = attach(resource, HelperMode::CommandV2).await?;
    let attachment = RootAttachment::capture(resource);
    let diagnostics = drain(&mut transport);
    let mut writer = std::mem::replace(&mut transport.input, Box::new(tokio::io::sink()));
    let produced_members = members.clone();
    let (sent, received) = oneshot::channel();
    let _writer = Pump(tokio::task::spawn_local(async move {
        let result = async {
            if let Some(dispatched) = dispatched {
                dispatched.set(true);
            }
            send_frame(&mut writer, kind, &payload).await?;
            let mut buffer = vec![0u8; task_protocol::MAX_FRAME_BYTES];
            for member in &produced_members {
                if member.kind == MemberKind::Dir {
                    continue;
                }
                let mut remaining = member.length;
                let mut digest = Sha256::new();
                while remaining > 0 {
                    let count = remaining.min(buffer.len() as u64) as usize;
                    input
                        .read_exact(&mut buffer[..count])
                        .await
                        .map_err(|_| TaskRuntimeError::Protocol)?;
                    digest.update(&buffer[..count]);
                    send_frame(&mut writer, FrameKind::TransferData, &buffer[..count]).await?;
                    remaining -= count as u64;
                }
                let actual: [u8; 32] = digest.finalize().into();
                if actual != member.sha256 {
                    return Err(TaskRuntimeError::Protocol);
                }
            }
            let mut extra = [0u8; 1];
            if input
                .read(&mut extra)
                .await
                .map_err(|_| TaskRuntimeError::Transport)?
                != 0
            {
                return Err(TaskRuntimeError::Protocol);
            }
            send_frame(&mut writer, FrameKind::TransferComplete, &[]).await?;
            Ok(())
        }
        .await;
        // Keep the actual writer alive in the encompassing owner, including
        // across root preparation/retirement. Kube closes WS on writer EOF.
        // A failed producer drops it so an incomplete install cannot hang.
        let _ = sent.send(result.map(|()| writer));
    }));
    let mut validator = if is_private {
        SessionValidator::private_root()
    } else {
        SessionValidator::install()
    };
    let mut received = received;
    let mut producer = None;
    let prepared = loop {
        let next_frame = read_frame(&mut transport.output);
        tokio::pin!(next_frame);
        let frame = loop {
            tokio::select! {
                biased;
                // Keep the same partial frame across a successful producer
                // notification. Failure returns without claiming completion.
                result = &mut received, if producer.is_none() => {
                    match result {
                        Ok(Ok(writer)) => producer = Some(writer),
                        Ok(Err(error)) => return Err(error),
                        Err(_) => return Err(TaskRuntimeError::Uncertain),
                    }
                }
                frame = &mut next_frame => break frame?,
            }
        };
        let Some(frame) = frame else {
            break false;
        };
        match validator
            .accept(frame)
            .map_err(|_| TaskRuntimeError::Protocol)?
        {
            SessionEvent::PrivateRootReady if is_private => break true,
            SessionEvent::TransferComplete if !is_private => {}
            _ => return Err(TaskRuntimeError::Protocol),
        }
    };
    let writer = match producer {
        Some(writer) => writer,
        None => received.await.map_err(|_| TaskRuntimeError::Uncertain)??,
    };
    transport.input = writer;
    if prepared {
        // A successful prepare intentionally keeps the helper alive. An already
        // exited transport cannot retain the original root descriptors.
        std::future::poll_fn(|cx| match transport.completion.as_mut().poll(cx) {
            std::task::Poll::Ready(result) => std::task::Poll::Ready(match result {
                Ok(status) if !status.is_success => Err(TaskRuntimeError::Transport),
                Ok(_) => Err(TaskRuntimeError::Uncertain),
                Err(error) => Err(error),
            }),
            std::task::Poll::Pending => std::task::Poll::Ready(Ok(())),
        })
        .await?;
        return Ok(Installed::Prepared {
            attachment,
            root,
            members,
            bytes: expected,
            transport,
            validator,
            diagnostics,
        });
    }
    finish(resource, &mut transport, &validator).await?;
    attachment.verify(resource)?;
    Ok(Installed::Complete(TransferReceipt {
        identity: resource.identity.borrow().clone(),
        members,
        bytes: expected,
        missing_paths: Vec::new(),
        private_root: None,
    }))
}

async fn private_archive_operation(
    resource: &Rc<super::TaskResourceState>,
    attachment: &RootAttachment,
    request: ExportRequest,
    transport: &mut HelperTransport,
    settled: &Cell<bool>,
) -> Result<PrivateRootArchive, TaskCaptureError> {
    let mut availability = None;
    let result: Result<_, TaskRuntimeError> = async {
        settled.set(true);
        check_identity(resource).await?;
        attachment.verify(resource)?;
        let payload = match super::super::capture::anonymous_file() {
            Ok(file) => file,
            Err(error) => {
                availability = Some(error);
                settled.set(true);
                return Err(TaskRuntimeError::Transport);
            }
        };
        let mut file = match payload.try_clone() {
            Ok(file) => tokio::fs::File::from_std(file),
            Err(error) => {
                availability = Some(TaskCaptureError::from_io(&error));
                settled.set(true);
                return Err(TaskRuntimeError::Transport);
            }
        };
        let request_payload = request.encode().map_err(|_| TaskRuntimeError::Admission)?;
        settled.set(false);
        send_frame(&mut transport.input, FrameKind::Export, &request_payload).await?;
        let mut validator = SessionValidator::export();
        let mut archive = Vec::new();
        let mut members = Vec::new();
        let mut omitted_paths = Vec::new();
        let mut has_omissions = false;
        let mut has_members = false;
        let mut accumulator = MemberAccumulator::default();
        let mut failure = None;
        loop {
            let frame = read_frame(&mut transport.output)
                .await?
                .ok_or(TaskRuntimeError::Uncertain)?;
            if frame.kind == FrameKind::PrivateArchiveOmissions {
                if has_members {
                    return Err(TaskRuntimeError::Protocol);
                }
                has_omissions = true;
                let paths = task_protocol::decode_private_archive_omissions(&frame.payload)
                    .map_err(|_| TaskRuntimeError::Protocol)?;
                for path in paths {
                    if omitted_paths.contains(&path)
                        || !request.paths.iter().any(|selected| {
                            path == *selected
                                || path
                                    .strip_prefix(selected)
                                    .is_some_and(|rest| rest.starts_with('/'))
                        })
                    {
                        return Err(TaskRuntimeError::Protocol);
                    }
                    omitted_paths.push(path);
                }
                continue;
            }
            let frame = if frame.kind == FrameKind::PrivateArchiveManifest {
                if !has_omissions {
                    return Err(TaskRuntimeError::Protocol);
                }
                has_members = true;
                let metadata = task_protocol::decode_private_archive_members(&frame.payload)
                    .map_err(|_| TaskRuntimeError::Protocol)?;
                let normal: Vec<_> = metadata.iter().map(|item| item.member.clone()).collect();
                if normal
                    .iter()
                    .any(|member| omitted_paths.contains(&member.path))
                {
                    return Err(TaskRuntimeError::Protocol);
                }
                archive
                    .try_reserve(metadata.len())
                    .map_err(|_| TaskRuntimeError::Protocol)?;
                archive.extend(metadata);
                task_protocol::Frame {
                    kind: FrameKind::TransferManifest,
                    payload: task_protocol::encode_members(&normal)
                        .map_err(|_| TaskRuntimeError::Protocol)?,
                }
            } else {
                if frame.kind == FrameKind::TransferManifest {
                    return Err(TaskRuntimeError::Protocol);
                }
                frame
            };
            match validator
                .accept(frame)
                .map_err(|_| TaskRuntimeError::Protocol)?
            {
                SessionEvent::Members(next) => {
                    members
                        .try_reserve(next.len())
                        .map_err(|_| TaskRuntimeError::Protocol)?;
                    members.extend(next);
                    validate_export_members(&request, &members, false)?;
                }
                SessionEvent::TransferData(bytes) => {
                    if failure.is_none() {
                        if let Err(error) = accumulator.accept(&members, &bytes) {
                            failure = Some(error);
                        } else if let Err(error) = file.write_all(&bytes).await {
                            availability = Some(TaskCaptureError::from_io(&error));
                            failure = Some(TaskRuntimeError::Transport);
                        }
                    }
                }
                SessionEvent::TransferComplete => break,
                SessionEvent::Failed => {
                    settled.set(true);
                    check_identity(resource).await?;
                    attachment.verify(resource)?;
                    return Err(failure.unwrap_or(TaskRuntimeError::Refused));
                }
                _ => return Err(TaskRuntimeError::Protocol),
            }
        }
        if !validator.is_terminal() || !has_omissions || archive.len() != members.len() {
            return Err(TaskRuntimeError::Uncertain);
        }
        // The protected suboperation is closed, not the original root/helper.
        // Preserve that framing fact before admission/identity checks can fail,
        // allowing original-FD cleanup without qualifying an invalid archive.
        settled.set(true);
        check_identity(resource).await?;
        attachment.verify(resource)?;
        if let Some(error) = failure {
            return Err(error);
        }
        accumulator.finish(&members)?;
        file.flush().await.map_err(|error| {
            availability = Some(TaskCaptureError::from_io(&error));
            TaskRuntimeError::Transport
        })?;
        file.sync_all().await.map_err(|error| {
            availability = Some(TaskCaptureError::from_io(&error));
            TaskRuntimeError::Transport
        })?;
        let missing_paths = request
            .paths
            .iter()
            .filter(|path| {
                !members.iter().any(|member| member.path == **path) && !omitted_paths.contains(path)
            })
            .cloned()
            .collect();
        Ok(PrivateRootArchive::untrusted_data(
            archive,
            payload,
            missing_paths,
            omitted_paths,
        ))
    }
    .await;
    result.map_err(|error| {
        if error == TaskRuntimeError::Transport {
            availability.unwrap_or(TaskCaptureError::Runtime(error))
        } else {
            TaskCaptureError::Runtime(error)
        }
    })
}

async fn export_operation(
    resource: &Rc<super::TaskResourceState>,
    request: ExportRequest,
    allow_missing: bool,
    is_complete: &Cell<bool>,
) -> Result<(TransferReceipt, tokio::fs::File, tempfile::NamedTempFile), TaskRuntimeError> {
    let payload = request.encode().map_err(|_| TaskRuntimeError::Admission)?;
    let mut transport = attach(resource, HelperMode::CommandV2).await?;
    let _diagnostics = drain(&mut transport);
    send_frame(&mut transport.input, FrameKind::Export, &payload).await?;
    let file = tempfile::NamedTempFile::new().map_err(|_| TaskRuntimeError::Transport)?;
    let mut quarantine =
        tokio::fs::File::from_std(file.reopen().map_err(|_| TaskRuntimeError::Transport)?);
    let mut validator = SessionValidator::export();
    let mut members = Vec::new();
    let mut accumulator = MemberAccumulator::default();
    let mut has_data = false;
    while let Some(frame) = read_frame(&mut transport.output).await? {
        match validator
            .accept(frame)
            .map_err(|_| TaskRuntimeError::Protocol)?
        {
            SessionEvent::Members(next) if !has_data => {
                members
                    .try_reserve(next.len())
                    .map_err(|_| TaskRuntimeError::Protocol)?;
                members.extend(next);
                validate_export_members(&request, &members, false)?;
            }
            SessionEvent::TransferData(bytes) => {
                has_data = true;
                accumulator.accept(&members, &bytes)?;
                quarantine
                    .write_all(&bytes)
                    .await
                    .map_err(|_| TaskRuntimeError::Transport)?;
            }
            SessionEvent::TransferComplete | SessionEvent::Failed => {}
            _ => return Err(TaskRuntimeError::Protocol),
        }
    }
    if validator.is_refused() {
        if transport.completion.as_mut().await?.is_success {
            return Err(TaskRuntimeError::Uncertain);
        }
        check_identity(resource).await?;
        is_complete.set(true);
        return Err(TaskRuntimeError::Refused);
    }
    accumulator.finish(&members)?;
    finish(resource, &mut transport, &validator).await?;
    is_complete.set(true);
    // Missing required selections fail the operation, not remote completion.
    validate_export_members(&request, &members, !allow_missing)?;
    let missing_paths = request
        .paths
        .iter()
        .filter(|path| !members.iter().any(|member| member.path == **path))
        .cloned()
        .collect();
    quarantine
        .flush()
        .await
        .map_err(|_| TaskRuntimeError::Transport)?;
    let bytes = total_bytes(&members)?;
    Ok((
        TransferReceipt {
            identity: resource.identity.borrow().clone(),
            members,
            bytes,
            missing_paths,
            private_root: None,
        },
        quarantine,
        file,
    ))
}

#[derive(Default)]
struct MemberAccumulator {
    index: usize,
    consumed: u64,
    digest: Sha256,
}
impl MemberAccumulator {
    fn skip_empty(&mut self, members: &[TransferMember]) -> Result<(), TaskRuntimeError> {
        while let Some(member) = members.get(self.index) {
            if member.kind != MemberKind::Dir && member.length > 0 {
                break;
            }
            if member.kind != MemberKind::Dir {
                let actual: [u8; 32] = Sha256::digest([]).into();
                if actual != member.sha256 {
                    return Err(TaskRuntimeError::Protocol);
                }
            }
            self.index += 1;
        }
        Ok(())
    }
    fn accept(
        &mut self,
        members: &[TransferMember],
        mut bytes: &[u8],
    ) -> Result<(), TaskRuntimeError> {
        while !bytes.is_empty() {
            self.skip_empty(members)?;
            let member = members.get(self.index).ok_or(TaskRuntimeError::Protocol)?;
            let count = (member.length - self.consumed).min(bytes.len() as u64) as usize;
            if member.kind == MemberKind::Symlink && bytes[..count].contains(&0) {
                return Err(TaskRuntimeError::Protocol);
            }
            self.digest.update(&bytes[..count]);
            self.consumed += count as u64;
            bytes = &bytes[count..];
            if self.consumed == member.length {
                let actual: [u8; 32] = std::mem::take(&mut self.digest).finalize().into();
                if actual != member.sha256 {
                    return Err(TaskRuntimeError::Protocol);
                }
                self.index += 1;
                self.consumed = 0;
            }
        }
        Ok(())
    }
    fn finish(&mut self, members: &[TransferMember]) -> Result<(), TaskRuntimeError> {
        self.skip_empty(members)?;
        if self.index != members.len() || self.consumed != 0 {
            return Err(TaskRuntimeError::Protocol);
        }
        Ok(())
    }
}

fn validate_export_members(
    request: &ExportRequest,
    members: &[TransferMember],
    require_selected: bool,
) -> Result<(), TaskRuntimeError> {
    if total_bytes(members)? > request.max_bytes {
        return Err(TaskRuntimeError::Protocol);
    }
    for member in members {
        if request
            .excludes_member(&member.path)
            .map_err(|_| TaskRuntimeError::Protocol)?
        {
            return Err(TaskRuntimeError::Protocol);
        }
    }
    if !request.paths.is_empty()
        && members.iter().any(|member| {
            !request.paths.iter().any(|path| {
                path == "."
                    || member.path == *path
                    || member
                        .path
                        .strip_prefix(path)
                        .is_some_and(|suffix| suffix.starts_with('/'))
            })
        })
    {
        return Err(TaskRuntimeError::Protocol);
    }
    if require_selected
        && request
            .paths
            .iter()
            .any(|path| !members.iter().any(|member| member.path == *path))
    {
        return Err(TaskRuntimeError::Protocol);
    }
    Ok(())
}

fn total_bytes(members: &[TransferMember]) -> Result<u64, TaskRuntimeError> {
    members
        .iter()
        .filter(|m| m.kind != MemberKind::Dir)
        .try_fold(0u64, |sum, member| {
            sum.checked_add(member.length)
                .ok_or(TaskRuntimeError::Protocol)
        })
}
async fn attach(
    resource: &Rc<super::TaskResourceState>,
    mode: HelperMode,
) -> Result<HelperTransport, TaskRuntimeError> {
    check_identity(resource).await?;
    let attachment = RootAttachment::capture(resource);
    let identity = attachment.identity.clone();
    let transport = resource
        .mechanism
        .open_helper_stream(&identity, mode)
        .await?;
    check_identity(resource).await?;
    attachment.verify(resource)?;
    Ok(transport)
}
fn drain(transport: &mut HelperTransport) -> Pump {
    let stderr = std::mem::replace(&mut transport.stderr, Box::new(tokio::io::empty()));
    Pump(tokio::task::spawn_local(drain_diagnostics(stderr)))
}
async fn finish(
    resource: &Rc<super::TaskResourceState>,
    transport: &mut HelperTransport,
    validator: &SessionValidator,
) -> Result<(), TaskRuntimeError> {
    if !validator.is_terminal() {
        return Err(TaskRuntimeError::Uncertain);
    }
    if !transport.completion.as_mut().await?.is_success {
        return Err(TaskRuntimeError::Transport);
    }
    check_identity(resource).await
}
/// Transfer-path identity gate: validated restart and authority-resolved
/// recreate observations share the command path's transition adoption;
/// unproven identity changes fail closed. A current target caught while not
/// ready fails this transfer as Transport, not as identity loss.
pub(super) async fn check_identity(
    resource: &Rc<super::TaskResourceState>,
) -> Result<(), TaskRuntimeError> {
    super::io::verify_identity_resource(resource).await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn member(kind: MemberKind, bytes: &[u8]) -> TransferMember {
        TransferMember {
            path: "member".into(),
            kind,
            mode: 0o777,
            length: bytes.len() as u64,
            sha256: Sha256::digest(bytes).into(),
        }
    }

    #[test]
    fn link_targets_are_hashed_and_counted_across_frame_and_member_boundaries() {
        let mut members = vec![
            member(MemberKind::Dir, &[]),
            member(MemberKind::File, &[]),
            member(MemberKind::Symlink, b"../raw-\xff"),
            member(MemberKind::File, b"tail"),
        ];
        for (index, item) in members.iter_mut().enumerate() {
            item.path = format!("member-{index}");
        }
        members[0].sha256 = [0; 32];
        let mut accumulator = MemberAccumulator::default();
        accumulator.accept(&members, b"../ra").unwrap();
        accumulator.accept(&members, b"w-\xffta").unwrap();
        accumulator.accept(&members, b"il").unwrap();
        accumulator.finish(&members).unwrap();
        assert_eq!(total_bytes(&members).unwrap(), 12);
        let request = ExportRequest {
            root: "/work".into(),
            paths: vec![],
            max_bytes: 11,
            exclude: Vec::new(),
        };
        assert!(validate_export_members(&request, &members, false).is_err());
    }

    #[test]
    fn malformed_link_targets_never_complete() {
        let members = vec![member(MemberKind::Symlink, b"target")];
        let mut truncated = MemberAccumulator::default();
        truncated.accept(&members, b"targe").unwrap();
        assert!(truncated.finish(&members).is_err());
        let mut corrupt = MemberAccumulator::default();
        assert!(corrupt.accept(&members, b"targex").is_err());
        let mut extra = MemberAccumulator::default();
        assert!(extra.accept(&members, b"target!").is_err());
        let nul = vec![member(MemberKind::Symlink, b"tar\0get")];
        assert!(
            MemberAccumulator::default()
                .accept(&nul, b"tar\0get")
                .is_err()
        );
    }
}
