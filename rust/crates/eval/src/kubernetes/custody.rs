// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Durable exact-Pod ownership and retained graceful-deletion evidence.

use crate::execution::{task_custody::TaskCustodyJournal, task_runtime::LocalBoxFuture};
use crate::kubernetes::{
    evidence::{
        KubernetesCustodySnapshot, NoCreateProof, ReleaseProof, ResourceCustody, SNAPSHOT_SCHEMA,
        TerminalContainer,
    },
    pod,
    quota::QuotaProof,
};
use crate::model::wire::task::runtime::{TaskRuntimeError, TrialExecutionContext};
use aiperf_core::clock::Clock;
use k8s_openapi::api::core::v1::{Namespace, Pod};
use kube::{
    Api, Client,
    api::{Patch, PatchParams},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    rc::Rc,
    sync::{Arc, Mutex},
};

pub(crate) type SharedCustody = Arc<Mutex<Option<RunCustody>>>;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Binding {
    pub endpoint_fingerprint: String,
    pub namespace: String,
    pub namespace_uid: String,
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Intent {
    pub execution: TrialExecutionContext,
    pub writer_epoch: u64,
    pub task_id: String,
    pub run_label: String,
    pub role: String,
    pub name: String,
    pub nonce: String,
    pub intent: String,
    pub spec_sha256: String,
    pub execution_sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
enum Event {
    Binding {
        binding: Binding,
        run_id: String,
    },
    WriterEpoch {
        epoch: u64,
        root: PathBuf,
    },
    Intent {
        intent: Intent,
    },
    Observed {
        name: String,
        resource_name: String,
        uid: String,
        node: Option<String>,
        container_id: Option<String>,
    },
    CreateRefused {
        name: String,
        code: u16,
    },
    Rejected {
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        code: Option<u16>,
    },
    CapacityRejected {
        name: String,
        proof: QuotaProof,
    },
    CreateRetried {
        name: String,
    },
    DeleteRequested {
        name: String,
    },
    TerminationObserved {
        name: String,
        uid: String,
        proof: ReleaseProof,
    },
    FinalizerRemovalRequested {
        name: String,
        uid: String,
    },
    FinalizerRemoved {
        name: String,
        uid: String,
    },
    Released {
        name: String,
        uid: String,
    },
}

impl Event {
    /// The single ledger entry this event can touch, if any. `Binding` and
    /// `WriterEpoch` change only the run scalars; every other arm names exactly
    /// one entry, which is all `record` needs to validate and roll back without
    /// cloning the whole map.
    fn entry_name(&self) -> Option<&str> {
        match self {
            Event::Binding { .. } | Event::WriterEpoch { .. } => None,
            Event::Intent { intent } => Some(&intent.name),
            Event::Observed { name, .. }
            | Event::CreateRefused { name, .. }
            | Event::Rejected { name, .. }
            | Event::CapacityRejected { name, .. }
            | Event::CreateRetried { name }
            | Event::DeleteRequested { name }
            | Event::TerminationObserved { name, .. }
            | Event::FinalizerRemovalRequested { name, .. }
            | Event::FinalizerRemoved { name, .. }
            | Event::Released { name, .. } => Some(name),
        }
    }
}

#[derive(Clone)]
pub(crate) struct Entry {
    pub intent: Intent,
    resource_name: String,
    pub uid: Option<String>,
    pub node: Option<String>,
    pub container_id: Option<String>,
    proof: Option<ReleaseProof>,
    finalizer_removal_requested: bool,
    finalizer_removed: bool,
    pub is_released: bool,
    is_capacity_rejected: bool,
    capacity_proof: Option<QuotaProof>,
    refused_create_code: Option<u16>,
    is_throttled: bool,
}

pub struct RunCustody {
    pub root: PathBuf,
    pub binding: Binding,
    run_id: String,
    pub is_ready: bool,
    pub writer_epoch: u64,
    last_writer_root: Option<PathBuf>,
    pub quarantined: Vec<TrialExecutionContext>,
    is_faulted: bool,
    journal: TaskCustodyJournal,
    entries: BTreeMap<String, Entry>,
}

/// Keep a journal storage fault in the uncertainty class while naming its
/// bounded OS error class, matching the execution-side recovery-open seam:
/// a contended lock and a missing or invalid journal are otherwise
/// indistinguishable at the call site.
fn storage_uncertain(error: std::io::Error) -> TaskRuntimeError {
    TaskRuntimeError::UncertainStorage(error.kind())
}

/// Mint one custody journal's run incarnation from independent OS entropy,
/// never from its binding or root: two journals under one binding, or one root
/// recreated after deletion, never share an incarnation, so a sealed snapshot
/// cannot be matched against a successor journal.
fn mint_run_id() -> Result<String, TaskRuntimeError> {
    aiperf_core::rng::os_entropy::hex::<16>().map_err(|_| TaskRuntimeError::Admission)
}

impl RunCustody {
    pub fn open(
        directory: &std::fs::File,
        root: &Path,
        binding: Binding,
    ) -> Result<Self, TaskRuntimeError> {
        let (journal, events) = TaskCustodyJournal::open(directory).map_err(storage_uncertain)?;
        // An empty journal has no Binding to restore yet; it takes a fresh
        // incarnation exactly as `create_new` would. A replayed journal never does.
        let fresh_run_id = events.is_empty().then(mint_run_id).transpose()?;
        Self::from_journal(root, binding, journal, events, fresh_run_id)
    }

    pub fn create_new(
        directory: &std::fs::File,
        root: &Path,
        binding: Binding,
    ) -> Result<Self, TaskRuntimeError> {
        Self::create_new_with(directory, root, binding, mint_run_id)
    }

    fn create_new_with(
        directory: &std::fs::File,
        root: &Path,
        binding: Binding,
        mint: impl FnOnce() -> Result<String, TaskRuntimeError>,
    ) -> Result<Self, TaskRuntimeError> {
        // Mint before the journal exists: a refused mint leaves no empty
        // journal behind, which a pinned fresh controller could never replay.
        let run_id = mint()?;
        let journal = TaskCustodyJournal::create_new(directory).map_err(storage_uncertain)?;
        Self::from_journal(root, binding, journal, Vec::new(), Some(run_id))
    }

    /// A new journal records its caller's freshly minted run incarnation; a
    /// replayed journal restores, verbatim, the one its first Binding event
    /// persisted. Exactly one of `fresh_run_id` and `events` supplies it.
    fn from_journal(
        root: &Path,
        binding: Binding,
        journal: TaskCustodyJournal,
        events: Vec<serde_json::Value>,
        fresh_run_id: Option<String>,
    ) -> Result<Self, TaskRuntimeError> {
        if fresh_run_id.is_some() != events.is_empty() {
            return Err(TaskRuntimeError::Uncertain);
        }
        let mut custody = Self {
            root: root.to_owned(),
            binding: binding.clone(),
            run_id: fresh_run_id.clone().unwrap_or_default(),
            is_ready: false,
            writer_epoch: 0,
            last_writer_root: None,
            quarantined: Vec::new(),
            is_faulted: false,
            journal,
            entries: BTreeMap::new(),
        };
        if let Some(run_id) = fresh_run_id {
            custody.record(Event::Binding { binding, run_id })?;
        } else {
            for (index, value) in events.into_iter().enumerate() {
                let event: Event =
                    serde_json::from_value(value).map_err(|_| TaskRuntimeError::Uncertain)?;
                if (index == 0) != matches!(&event, Event::Binding { .. }) {
                    return Err(TaskRuntimeError::Uncertain);
                }
                if let Event::Binding { run_id, .. } = &event {
                    custody.run_id = run_id.clone();
                }
                custody.apply(event)?;
            }
        }
        // A copied pending ledger is not proof the original local writer was
        // fenced. Finalized roots remain portable; inode/device are not authority.
        if !custody.unresolved().is_empty() && custody.last_writer_root.as_deref() != Some(root) {
            return Err(TaskRuntimeError::Uncertain);
        }
        Ok(custody)
    }

    fn record(&mut self, event: Event) -> Result<(), TaskRuntimeError> {
        // Validate and apply the transition in place. `apply` checks every arm
        // before it mutates and touches at most one entry plus the writer epoch
        // and root, so only that one entry is snapshotted for rollback — the
        // whole entries map is never cloned. An invalid transition still cannot
        // append an event that makes recovery permanently unreadable, and a
        // failed journal append still leaves the in-memory ledger unchanged.
        let name = event.entry_name();
        let saved_entry = name.and_then(|name| self.entries.get(name).cloned());
        let saved_epoch = self.writer_epoch;
        let saved_writer_root = self.last_writer_root.clone();
        if let Err(error) = apply(
            &self.binding,
            &mut self.writer_epoch,
            &mut self.last_writer_root,
            &mut self.entries,
            &event,
        ) {
            self.restore_transition(name, saved_entry, saved_epoch, saved_writer_root);
            return Err(error);
        }
        if let Err(error) = self.journal.append(&event) {
            self.restore_transition(name, saved_entry, saved_epoch, saved_writer_root);
            self.is_faulted = true;
            self.is_ready = false;
            return Err(storage_uncertain(error));
        }
        Ok(())
    }

    /// Undo the single-entry transition `apply` may have made, restoring the
    /// ledger to its pre-event state after a rejected or unjournaled event.
    fn restore_transition(
        &mut self,
        name: Option<&str>,
        saved_entry: Option<Entry>,
        saved_epoch: u64,
        saved_writer_root: Option<PathBuf>,
    ) {
        if let Some(name) = name {
            match saved_entry {
                Some(entry) => {
                    self.entries.insert(name.to_owned(), entry);
                }
                None => {
                    self.entries.remove(name);
                }
            }
        }
        self.writer_epoch = saved_epoch;
        self.last_writer_root = saved_writer_root;
    }

    fn apply(&mut self, event: Event) -> Result<(), TaskRuntimeError> {
        apply(
            &self.binding,
            &mut self.writer_epoch,
            &mut self.last_writer_root,
            &mut self.entries,
            &event,
        )
    }

    pub fn activate(&mut self) -> Result<(), TaskRuntimeError> {
        self.quarantined = self
            .entries
            .values()
            .filter(|entry| !entry.is_released)
            .map(|entry| entry.intent.execution.clone())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let epoch = self
            .writer_epoch
            .checked_add(1)
            .ok_or(TaskRuntimeError::Uncertain)?;
        self.record(Event::WriterEpoch {
            epoch,
            root: self.root.clone(),
        })?;
        self.is_ready = true;
        Ok(())
    }

    pub fn intent(&mut self, intent: Intent) -> Result<(), TaskRuntimeError> {
        match self.entries.get(&intent.name) {
            Some(entry)
                if (entry.is_capacity_rejected || entry.is_throttled)
                    && entry.is_released
                    && entry.intent == intent =>
            {
                self.record(Event::CreateRetried { name: intent.name })
            }
            Some(_) => Err(TaskRuntimeError::Uncertain),
            None => self.record(Event::Intent { intent }),
        }
    }
    pub fn capacity_reject(
        &mut self,
        name: &str,
        proof: QuotaProof,
    ) -> Result<(), TaskRuntimeError> {
        self.record(Event::CapacityRejected {
            name: name.into(),
            proof,
        })
    }
    pub fn is_capacity_rejected(&self, name: &str) -> bool {
        self.entries
            .get(name)
            .is_some_and(|entry| entry.is_capacity_rejected && entry.is_released)
    }
    pub fn create_refused(&mut self, name: &str, code: u16) -> Result<(), TaskRuntimeError> {
        self.record(Event::CreateRefused {
            name: name.into(),
            code,
        })
    }
    pub fn reject(&mut self, name: &str, code: u16) -> Result<(), TaskRuntimeError> {
        self.record(Event::Rejected {
            name: name.into(),
            code: Some(code),
        })
    }
    pub fn entry(&self, name: &str) -> Result<Entry, TaskRuntimeError> {
        self.entries
            .get(name)
            .cloned()
            .ok_or(TaskRuntimeError::Identity)
    }
    pub fn snapshot(&mut self) -> Result<KubernetesCustodySnapshot, TaskRuntimeError> {
        if self.is_faulted {
            return Err(TaskRuntimeError::Uncertain);
        }
        let result = self.snapshot_inner();
        if result.is_err() {
            self.is_faulted = true;
            self.is_ready = false;
        }
        result
    }

    fn snapshot_inner(&mut self) -> Result<KubernetesCustodySnapshot, TaskRuntimeError> {
        let mut resources = Vec::with_capacity(self.entries.len());
        for entry in self.entries.values() {
            let no_create = if entry.is_released && entry.uid.is_none() {
                match &entry.capacity_proof {
                    Some(proof) => Some(NoCreateProof::Capacity {
                        proof: proof.clone(),
                    }),
                    None => entry
                        .refused_create_code
                        .map(|status| NoCreateProof::ApiRefusal { status }),
                }
            } else {
                None
            };
            resources.push(ResourceCustody {
                intent_name: entry.intent.name.clone(),
                execution: entry.intent.execution.clone(),
                intent_writer_epoch: entry.intent.writer_epoch,
                intent_sha256: format!(
                    "{:x}",
                    Sha256::digest(
                        serde_json::to_vec(&entry.intent)
                            .map_err(|_| TaskRuntimeError::Uncertain)?
                    )
                ),
                resource_name: entry.resource_name.clone(),
                uid: entry.uid.clone(),
                node: entry.node.clone(),
                container_id: entry.container_id.clone(),
                termination: entry.proof.clone(),
                no_create,
                finalizer_removal_requested: entry.finalizer_removal_requested,
                finalizer_removed: entry.finalizer_removed,
                released: entry.is_released,
            });
        }
        let snapshot = KubernetesCustodySnapshot {
            schema: SNAPSHOT_SCHEMA.into(),
            run_id: self.run_id.clone(),
            endpoint_fingerprint: self.binding.endpoint_fingerprint.clone(),
            namespace: self.binding.namespace.clone(),
            namespace_uid: self.binding.namespace_uid.clone(),
            provider_writer_epoch: self.writer_epoch,
            journal: self.journal.committed_prefix().map_err(storage_uncertain)?,
            resources,
        };
        snapshot.validate()?;
        Ok(snapshot)
    }

    pub fn unresolved(&self) -> Vec<String> {
        self.entries
            .iter()
            .filter(|(_, entry)| !entry.is_released)
            .map(|(name, _)| name.clone())
            .collect()
    }

    pub fn observe(&mut self, name: &str, pod: &Pod) -> Result<(), TaskRuntimeError> {
        let uid = pod
            .metadata
            .uid
            .clone()
            .filter(|v| !v.is_empty())
            .ok_or(TaskRuntimeError::Identity)?;
        let resource_name = pod
            .metadata
            .name
            .clone()
            .ok_or(TaskRuntimeError::Identity)?;
        let entry = self.entry(name)?;
        let node = pod
            .spec
            .as_ref()
            .and_then(|spec| spec.node_name.clone())
            .or_else(|| entry.node.clone());
        let container_id = pod
            .status
            .as_ref()
            .and_then(|status| status.container_statuses.as_ref())
            .and_then(|statuses| statuses.iter().find(|status| status.name == pod::CONTAINER))
            .and_then(|status| status.container_id.clone())
            .filter(|id| !id.is_empty())
            .or_else(|| entry.container_id.clone());
        if entry.uid.as_ref() == Some(&uid)
            && entry.resource_name == resource_name
            && entry.node == node
            && entry.container_id == container_id
        {
            return Ok(());
        }
        self.record(Event::Observed {
            name: name.into(),
            resource_name,
            uid,
            node,
            container_id,
        })
    }
    pub fn matches_directory(&self, directory: &std::fs::File) -> Result<bool, TaskRuntimeError> {
        self.journal
            .matches_directory(directory)
            .map_err(storage_uncertain)
    }
}

fn apply(
    binding: &Binding,
    epoch: &mut u64,
    writer_root: &mut Option<PathBuf>,
    entries: &mut BTreeMap<String, Entry>,
    event: &Event,
) -> Result<(), TaskRuntimeError> {
    let invalid = TaskRuntimeError::Uncertain;
    match event {
        Event::Binding {
            binding: observed,
            run_id,
        } if observed == binding
            && run_id.len() == 32
            && run_id.bytes().all(|byte| byte.is_ascii_hexdigit()) =>
        {
            Ok(())
        }
        Event::Binding { .. } => Err(TaskRuntimeError::Identity),
        Event::WriterEpoch { epoch: next, root } => {
            if epoch.checked_add(1) != Some(*next)
                || !root.is_absolute()
                || root.as_os_str().len() > 4096
            {
                return Err(invalid);
            }
            *epoch = *next;
            *writer_root = Some(root.clone());
            Ok(())
        }
        Event::Intent { intent } => {
            if !intent.execution.is_valid()
                || *epoch == 0
                || intent.writer_epoch != *epoch
                || entries.len() >= 20_000
                || entries.contains_key(&intent.name)
                || intent.task_id.is_empty()
                || intent.task_id.len() > 256
                || intent.run_label.is_empty()
                || intent.run_label.len() > 256
                || !matches!(intent.role.as_str(), "agent" | "verifier")
                || !intent.name.starts_with("aiperf-")
                || intent.name.len() > 63
                || intent.nonce.len() != 32
                || !intent.nonce.bytes().all(|b| b.is_ascii_hexdigit())
                || !crate::model::wire::image::is_sha256_hex(&intent.spec_sha256)
                || !crate::model::wire::image::is_sha256_hex(&intent.execution_sha256)
                || !crate::model::wire::image::is_sha256_hex(&intent.intent)
            {
                return Err(invalid);
            }
            entries.insert(
                intent.name.clone(),
                Entry {
                    intent: intent.clone(),
                    resource_name: intent.name.clone(),
                    uid: None,
                    node: None,
                    container_id: None,
                    proof: None,
                    finalizer_removal_requested: false,
                    finalizer_removed: false,
                    is_released: false,
                    is_capacity_rejected: false,
                    capacity_proof: None,
                    refused_create_code: None,
                    is_throttled: false,
                },
            );
            Ok(())
        }
        Event::Observed {
            name,
            resource_name,
            uid,
            node,
            container_id,
        } => {
            let entry = entries.get_mut(name).ok_or(invalid)?;
            if entry.is_released
                || uid.is_empty()
                || uid.len() > 256
                || !safe_resource_name(resource_name)
                || (entry.uid.is_some() && entry.resource_name != *resource_name)
                || entry.uid.as_ref().is_some_and(|old| old != uid)
                || entry
                    .node
                    .as_ref()
                    .is_some_and(|old| Some(old) != node.as_ref())
                || entry
                    .container_id
                    .as_ref()
                    .is_some_and(|old| Some(old) != container_id.as_ref())
            {
                return Err(TaskRuntimeError::Identity);
            }
            entry.resource_name = resource_name.clone();
            entry.uid = Some(uid.clone());
            entry.node = node.clone();
            entry.container_id = container_id.clone();
            Ok(())
        }
        Event::CreateRefused { name, code } => {
            if !matches!(
                code,
                400 | 401 | 403 | 404 | 405 | 406 | 413 | 415 | 422 | 429
            ) {
                return Err(invalid);
            }
            let entry = entries.get_mut(name).ok_or(invalid)?;
            if entry.uid.is_some() || entry.is_released || entry.refused_create_code.is_some() {
                return Err(invalid);
            }
            entry.refused_create_code = Some(*code);
            Ok(())
        }
        Event::Rejected { name, code } => {
            if code.is_some_and(|code| {
                !matches!(
                    code,
                    400 | 401 | 403 | 404 | 405 | 406 | 413 | 415 | 422 | 429
                )
            }) {
                return Err(invalid);
            }
            let entry = entries.get_mut(name).ok_or(invalid)?;
            if entry.uid.is_some() || entry.is_released {
                return Err(invalid);
            }
            if entry
                .refused_create_code
                .is_some_and(|pending| Some(pending) != *code)
            {
                return Err(invalid);
            }
            entry.refused_create_code = *code;
            entry.is_throttled = *code == Some(429);
            entry.is_released = true;
            Ok(())
        }
        Event::CapacityRejected { name, proof } => {
            let entry = entries.get_mut(name).ok_or(invalid)?;
            if entry.uid.is_some() || entry.is_released || !proof.is_valid() {
                return Err(invalid);
            }
            entry.is_capacity_rejected = true;
            entry.capacity_proof = Some(proof.clone());
            entry.is_released = true;
            Ok(())
        }
        Event::CreateRetried { name } => {
            let entry = entries.get_mut(name).ok_or(invalid)?;
            if entry.uid.is_some()
                || !entry.is_released
                || !(entry.is_capacity_rejected || entry.is_throttled)
            {
                return Err(invalid);
            }
            entry.is_capacity_rejected = false;
            entry.capacity_proof = None;
            entry.is_throttled = false;
            entry.refused_create_code = None;
            entry.is_released = false;
            Ok(())
        }
        Event::DeleteRequested { name } => {
            let entry = entries.get(name).ok_or(invalid)?;
            if entry.uid.is_none() || entry.is_released {
                return Err(invalid);
            }
            Ok(())
        }
        Event::TerminationObserved { name, uid, proof } => {
            let entry = entries.get_mut(name).ok_or(invalid)?;
            if entry.is_released
                || entry.uid.as_ref() != Some(uid)
                || !proof.is_valid()
                || (matches!(proof, ReleaseProof::NeverScheduled)
                    && (entry.node.is_some() || entry.container_id.is_some()))
                || entry.proof.as_ref().is_some_and(|old| old != proof)
            {
                return Err(invalid);
            }
            entry.proof = Some(proof.clone());
            Ok(())
        }
        Event::FinalizerRemovalRequested { name, uid } => {
            let entry = entries.get_mut(name).ok_or(invalid)?;
            if entry.is_released || entry.uid.as_ref() != Some(uid) || entry.proof.is_none() {
                return Err(invalid);
            }
            entry.finalizer_removal_requested = true;
            Ok(())
        }
        Event::FinalizerRemoved { name, uid } => {
            let entry = entries.get_mut(name).ok_or(invalid)?;
            if entry.is_released
                || entry.uid.as_ref() != Some(uid)
                || entry.proof.is_none()
                || !entry.finalizer_removal_requested
            {
                return Err(invalid);
            }
            entry.finalizer_removed = true;
            Ok(())
        }
        Event::Released { name, uid } => {
            let entry = entries.get_mut(name).ok_or(invalid)?;
            if entry.is_released
                || entry.uid.as_ref() != Some(uid)
                || entry.proof.is_none()
                || !entry.finalizer_removed
            {
                return Err(invalid);
            }
            entry.is_released = true;
            Ok(())
        }
    }
}

fn safe_resource_name(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 253
        && value.split('.').all(|part| {
            !part.is_empty()
                && part.len() <= 63
                && part
                    .bytes()
                    .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
                && part
                    .as_bytes()
                    .first()
                    .is_some_and(u8::is_ascii_alphanumeric)
                && part
                    .as_bytes()
                    .last()
                    .is_some_and(u8::is_ascii_alphanumeric)
        })
}

#[derive(Clone, Copy, Debug)]
enum RecoveryProgress {
    AwaitingProof,
    OperationTimeout,
    Refused(TaskRuntimeError),
}

impl RecoveryProgress {
    fn is_retryable(self) -> bool {
        match self {
            Self::AwaitingProof | Self::OperationTimeout => true,
            Self::Refused(error) => error == TaskRuntimeError::Transport || error.is_uncertain(),
        }
    }
}

fn recovery_operation(
    client: Client,
    shared: SharedCustody,
    name: String,
) -> LocalBoxFuture<'static, Result<bool, TaskRuntimeError>> {
    Box::pin(async move { cleanup(client, &shared, &name).await })
}

pub(crate) async fn reconcile(
    client: Client,
    shared: &SharedCustody,
    clock: &Rc<dyn Clock>,
) -> Result<(), TaskRuntimeError> {
    let names = with(shared, |state| Ok(state.unresolved()))?;
    let mut retained: BTreeMap<_, _> = names
        .iter()
        .cloned()
        .map(|name| (name, (0_usize, RecoveryProgress::AwaitingProof)))
        .collect();
    let mut pending: std::collections::VecDeque<_> = names
        .into_iter()
        .map(|name| {
            let operation = recovery_operation(client.clone(), shared.clone(), name.clone());
            (name, operation)
        })
        .collect();
    let started = clock.now_ns();
    let end = started.saturating_add(60_000_000_000);
    while let Some((name, mut operation)) = pending.pop_front() {
        let remaining = end.saturating_sub(clock.now_ns());
        if remaining <= 0 {
            break;
        }
        if let Some((trials, last)) = retained.get_mut(&name)
            && !matches!(*last, RecoveryProgress::OperationTimeout)
        {
            *trials += 1;
        }
        // Borrow the pinned operation so a slice never restarts slow API progress.
        let outcome =
            aiperf_core::clock::timeout(clock, remaining.min(1_000_000_000), &mut operation).await;
        let has_timed_out = outcome.is_err();
        let progress = match outcome {
            Ok(Ok(true)) => {
                retained.remove(&name);
                continue;
            }
            Ok(Ok(false)) => RecoveryProgress::AwaitingProof,
            Ok(Err(error)) => RecoveryProgress::Refused(error),
            Err(_) => RecoveryProgress::OperationTimeout,
        };
        if let Some((_, last)) = retained.get_mut(&name) {
            *last = progress;
        }
        if progress.is_retryable() {
            if !has_timed_out {
                operation = recovery_operation(client.clone(), shared.clone(), name.clone());
            }
            pending.push_back((name, operation));
            let remaining = end.saturating_sub(clock.now_ns());
            clock.clone().sleep(remaining.min(25_000_000)).await;
        }
    }
    for (name, (trials, reason)) in &retained {
        tracing::warn!(
            phase = "task_custody_reconciliation", resource_name = %name, ?reason, trials,
            unresolved_count = retained.len(), elapsed_ns = clock.now_ns().saturating_sub(started),
            budget_ns = 60_000_000_000_i64,
            "Kubernetes task custody retained; no release is inferred"
        );
    }
    check_namespace(client, shared).await
}

pub(crate) fn with<T>(
    shared: &SharedCustody,
    operation: impl FnOnce(&mut RunCustody) -> Result<T, TaskRuntimeError>,
) -> Result<T, TaskRuntimeError> {
    let mut state = shared.lock().map_err(|_| TaskRuntimeError::Uncertain)?;
    let state = state.as_mut().ok_or(TaskRuntimeError::Admission)?;
    if state.is_faulted {
        return Err(TaskRuntimeError::Uncertain);
    }
    operation(state)
}

pub(crate) async fn namespace_uid(
    client: Client,
    namespace: &str,
) -> Result<String, TaskRuntimeError> {
    Api::<Namespace>::all(client)
        .get(namespace)
        .await
        .map_err(|error| match error {
            kube::Error::Api(response) if response.code == 404 => TaskRuntimeError::Identity,
            kube::Error::Api(response)
                if response.code == 429 || (500..600).contains(&response.code) =>
            {
                TaskRuntimeError::Transport
            }
            kube::Error::HyperError(_) | kube::Error::Service(_) => TaskRuntimeError::Transport,
            _ => TaskRuntimeError::Admission,
        })?
        .metadata
        .uid
        .filter(|uid| !uid.is_empty())
        .ok_or(TaskRuntimeError::Identity)
}

pub(crate) async fn check_namespace(
    client: Client,
    shared: &SharedCustody,
) -> Result<(), TaskRuntimeError> {
    let binding = with(shared, |state| Ok(state.binding.clone()))?;
    if namespace_uid(client, &binding.namespace).await? != binding.namespace_uid {
        return Err(TaskRuntimeError::Identity);
    }
    Ok(())
}

fn matches_intent(entry: &Entry, binding: &Binding, pod: &Pod) -> bool {
    let Some(annotations) = pod.metadata.annotations.as_ref() else {
        return false;
    };
    pod.metadata.namespace.as_ref() == Some(&binding.namespace)
        && pod.metadata.name.as_ref() == Some(&entry.intent.name)
        && annotations.get(pod::INTENT) == Some(&entry.intent.intent)
        && annotations.get(pod::NONCE) == Some(&entry.intent.nonce)
        && annotations.get(pod::SPEC_HASH) == Some(&entry.intent.spec_sha256)
        && annotations.get(pod::EXECUTION_HASH) == Some(&entry.intent.execution_sha256)
        && pod
            .spec
            .as_ref()
            .and_then(|spec| {
                pod::execution_spec_digest(
                    spec,
                    annotations
                        .get(pod::EXPLICIT_PULL_SECRETS)
                        .is_some_and(|value| value == "true"),
                )
                .ok()
            })
            .as_ref()
            == Some(&entry.intent.execution_sha256)
        && pod
            .metadata
            .finalizers
            .as_ref()
            .is_some_and(|values| values.iter().any(|value| value == pod::CUSTODY_FINALIZER))
}

fn release_proof(pod: &Pod) -> Option<ReleaseProof> {
    pod.metadata.deletion_timestamp.as_ref()?;
    let spec = pod.spec.as_ref()?;
    let status = pod.status.as_ref();
    // nodeName is immutable after binding. A deleting, never-bound Pod cannot
    // acquire a node, so no kubelet has authority to start its containers.
    if spec.node_name.is_none()
        && status.is_none_or(|status| {
            status.container_statuses.as_ref().is_none_or(Vec::is_empty)
                && status
                    .init_container_statuses
                    .as_ref()
                    .is_none_or(Vec::is_empty)
                && status
                    .ephemeral_container_statuses
                    .as_ref()
                    .is_none_or(Vec::is_empty)
        })
    {
        return Some(ReleaseProof::NeverScheduled);
    }
    let status = status?;
    let expected: Vec<_> = spec
        .containers
        .iter()
        .map(|container| container.name.as_str())
        .chain(
            spec.init_containers
                .as_deref()
                .unwrap_or_default()
                .iter()
                .map(|container| container.name.as_str()),
        )
        .chain(
            spec.ephemeral_containers
                .as_deref()
                .unwrap_or_default()
                .iter()
                .map(|container| container.name.as_str()),
        )
        .collect();
    let mut statuses: Vec<_> = status
        .container_statuses
        .as_deref()
        .unwrap_or_default()
        .iter()
        .chain(
            status
                .init_container_statuses
                .as_deref()
                .unwrap_or_default(),
        )
        .chain(
            status
                .ephemeral_container_statuses
                .as_deref()
                .unwrap_or_default(),
        )
        .collect();
    if statuses.len() != expected.len() || expected.is_empty() {
        return None;
    }
    statuses.sort_by(|a, b| a.name.cmp(&b.name));
    let mut containers = Vec::new();
    for name in expected {
        let mut matching = statuses.iter().filter(|status| status.name == name);
        let observed = matching.next()?;
        if matching.next().is_some() {
            return None;
        }
        let terminated = observed.state.as_ref()?.terminated.as_ref()?;
        let id = observed.container_id.as_ref().filter(|id| !id.is_empty())?;
        if terminated.container_id.as_ref() != Some(id) {
            return None;
        }
        let finished_at = terminated.finished_at.as_ref()?;
        if finished_at.0.timestamp() <= 0 {
            return None;
        }
        containers.push(TerminalContainer {
            name: name.into(),
            container_id: id.clone(),
            exit_code: terminated.exit_code,
            signal: terminated.signal,
            finished_at: finished_at.0.to_rfc3339(),
        });
    }
    containers.sort_by(|a, b| a.name.cmp(&b.name));
    Some(ReleaseProof::Terminated { containers })
}

/// Reconcile one owned generation. Missing objects without retained proof stay fenced.
pub(crate) async fn cleanup(
    client: Client,
    shared: &SharedCustody,
    name: &str,
) -> Result<bool, TaskRuntimeError> {
    check_namespace(client.clone(), shared).await?;
    let (entry, binding) = with(shared, |state| {
        Ok((state.entry(name)?, state.binding.clone()))
    })?;
    if entry.is_released {
        return Ok(true);
    }
    let api = Api::<Pod>::namespaced(client, &binding.namespace);
    let observed = match api.get(&entry.resource_name).await {
        Ok(pod) => pod,
        Err(kube::Error::Api(error)) if error.code == 404 => {
            if entry.uid.is_none()
                && let Some(code) = entry.refused_create_code
            {
                with(shared, |state| state.reject(name, code))?;
                return Ok(true);
            }
            if let Some(uid) = entry
                .uid
                .as_deref()
                .filter(|_| entry.proof.is_some() && entry.finalizer_removal_requested)
            {
                if !entry.finalizer_removed {
                    with(shared, |state| {
                        state.record(Event::FinalizerRemoved {
                            name: name.into(),
                            uid: uid.into(),
                        })
                    })?;
                }
                with(shared, |state| {
                    state.record(Event::Released {
                        name: name.into(),
                        uid: uid.into(),
                    })
                })?;
                return Ok(true);
            }
            return Err(TaskRuntimeError::Uncertain);
        }
        Err(_) => return Err(TaskRuntimeError::Transport),
    };
    let uid = observed
        .metadata
        .uid
        .as_deref()
        .filter(|uid| !uid.is_empty())
        .ok_or(TaskRuntimeError::Identity)?;
    if observed.metadata.name.as_ref() != Some(&entry.resource_name)
        || observed.metadata.namespace.as_ref() != Some(&binding.namespace)
    {
        return Err(TaskRuntimeError::Identity);
    }
    if let Some(expected) = &entry.uid {
        if expected != uid {
            return Err(TaskRuntimeError::Identity);
        }
    } else if !matches_intent(&entry, &binding, &observed) {
        return Err(TaskRuntimeError::Identity);
    }
    with(shared, |state| state.observe(name, &observed))?;
    if observed.metadata.deletion_timestamp.is_none() {
        with(shared, |state| {
            state.record(Event::DeleteRequested { name: name.into() })
        })?;
        pod::delete(&api, &entry.resource_name, uid)
            .await
            .map_err(|_| TaskRuntimeError::Uncertain)?;
        return Ok(false);
    }
    let entry = with(shared, |state| state.entry(name))?;
    if entry.proof.is_none() {
        let Some(proof) = release_proof(&observed) else {
            return Ok(false);
        };
        with(shared, |state| {
            state.record(Event::TerminationObserved {
                name: name.into(),
                uid: uid.into(),
                proof,
            })
        })?;
    }
    if !entry.finalizer_removal_requested {
        with(shared, |state| {
            state.record(Event::FinalizerRemovalRequested {
                name: name.into(),
                uid: uid.into(),
            })
        })?;
    }
    let finalizers = observed.metadata.finalizers.as_deref().unwrap_or_default();
    if finalizers
        .iter()
        .any(|value| value == pod::CUSTODY_FINALIZER)
    {
        let version = observed
            .metadata
            .resource_version
            .as_ref()
            .ok_or(TaskRuntimeError::Identity)?;
        let remaining: Vec<_> = finalizers
            .iter()
            .filter(|value| value.as_str() != pod::CUSTODY_FINALIZER)
            .collect();
        let patched = api.patch(&entry.resource_name, &PatchParams::default(), &Patch::Merge(serde_json::json!({"metadata":{"uid":uid,"resourceVersion":version,"finalizers":remaining}}))).await.map_err(|_| TaskRuntimeError::Uncertain)?;
        if patched.metadata.uid.as_deref() != Some(uid)
            || patched
                .metadata
                .finalizers
                .as_deref()
                .unwrap_or_default()
                .iter()
                .any(|value| value == pod::CUSTODY_FINALIZER)
        {
            return Err(TaskRuntimeError::Uncertain);
        }
    }
    if !entry.finalizer_removed {
        with(shared, |state| {
            state.record(Event::FinalizerRemoved {
                name: name.into(),
                uid: uid.into(),
            })
        })?;
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use k8s_openapi::api::core::v1::{
        Container, ContainerState, ContainerStateTerminated, ContainerStatus, PodSpec, PodStatus,
    };

    fn snapshot_fixture() -> (tempfile::TempDir, RunCustody, Intent) {
        let root = tempfile::tempdir().unwrap();
        let binding = Binding {
            endpoint_fingerprint: format!("{:x}", Sha256::digest(b"injected:snapshot-fixture")),
            namespace: "user-eval".into(),
            namespace_uid: "namespace-uid".into(),
        };
        let mut state = RunCustody::open(
            &std::fs::File::open(root.path()).unwrap(),
            root.path(),
            binding,
        )
        .unwrap();
        state.activate().unwrap();
        let intent = Intent {
            execution: TrialExecutionContext {
                profile: "model".into(),
                task: "task".into(),
                repetition_index: 0,
                trial: 0,
                generation: 0,
            },
            writer_epoch: 1,
            task_id: "physical".into(),
            run_label: "run".into(),
            role: "agent".into(),
            name: "aiperf-agent-snapshot".into(),
            nonce: "a".repeat(32),
            intent: "b".repeat(64),
            spec_sha256: "c".repeat(64),
            execution_sha256: "d".repeat(64),
        };
        state.intent(intent.clone()).unwrap();
        (root, state, intent)
    }

    #[test]
    fn snapshot_accounts_for_later_intents_not_only_activation_quarantine() {
        let (root, mut state, intent) = snapshot_fixture();
        assert!(state.quarantined.is_empty());
        let before = state.snapshot().unwrap();
        assert_eq!(before.resources.len(), 1);
        assert_eq!(before.unresolved_resources().unwrap(), 1);
        assert!(!before.is_fully_released().unwrap());
        assert_eq!(before.resources[0].intent_name, intent.name);
        let binding = state.binding.clone();
        drop(state);
        let mut reopened = RunCustody::open(
            &std::fs::File::open(root.path()).unwrap(),
            root.path(),
            binding,
        )
        .unwrap();
        let after = reopened.snapshot().unwrap();
        assert_eq!(after, before);
        assert!(!reopened.is_ready);
        assert_eq!(after.provider_writer_epoch, 1);
    }

    #[test]
    fn snapshot_preserves_qualified_api_and_capacity_refusal_proofs() {
        let (_root, mut state, intent) = snapshot_fixture();
        state.reject(&intent.name, 403).unwrap();
        let snapshot = state.snapshot().unwrap();
        assert!(snapshot.is_fully_released().unwrap());
        assert_eq!(
            snapshot.resources[0].no_create,
            Some(NoCreateProof::ApiRefusal { status: 403 })
        );
        let (_root, mut state, intent) = snapshot_fixture();
        let proof = QuotaProof {
            quota_uid: "quota-uid".into(),
            resource_version: "1".into(),
            dimension: "pods".into(),
            hard: "0".into(),
            used: "0".into(),
            demand: "1000000000".into(),
        };
        state.capacity_reject(&intent.name, proof.clone()).unwrap();
        let snapshot = state.snapshot().unwrap();
        assert!(snapshot.is_fully_released().unwrap());
        assert_eq!(
            snapshot.resources[0].no_create,
            Some(NoCreateProof::Capacity { proof })
        );
        state.intent(intent).unwrap();
        let retried = state.snapshot().unwrap();
        assert_eq!(retried.unresolved_resources().unwrap(), 1);
        assert!(retried.resources[0].no_create.is_none());
    }

    #[test]
    fn a_release_flag_without_retained_proof_is_not_qualified_release() {
        let (_root, mut state, intent) = snapshot_fixture();
        state
            .record(Event::Rejected {
                name: intent.name,
                code: None,
            })
            .unwrap();
        let snapshot = state.snapshot().unwrap();
        assert!(snapshot.resources[0].released);
        assert_eq!(snapshot.unresolved_resources().unwrap(), 1);
        assert!(!snapshot.is_fully_released().unwrap());
        let mut invalid = snapshot;
        invalid.journal.records = 0;
        assert!(invalid.is_fully_released().is_err());
    }

    #[test]
    fn created_resource_release_requires_retained_proof_and_finalizer_transitions() {
        let (_root, mut state, intent) = snapshot_fixture();
        let mut observed = Pod::default();
        observed.metadata.name = Some(intent.name.clone());
        observed.metadata.uid = Some("pod-uid".into());
        state.observe(&intent.name, &observed).unwrap();
        state
            .record(Event::TerminationObserved {
                name: intent.name.clone(),
                uid: "pod-uid".into(),
                proof: ReleaseProof::NeverScheduled,
            })
            .unwrap();
        assert_eq!(state.snapshot().unwrap().unresolved_resources().unwrap(), 1);
        assert!(
            state
                .record(Event::Released {
                    name: intent.name.clone(),
                    uid: "pod-uid".into()
                })
                .is_err()
        );
        state
            .record(Event::FinalizerRemovalRequested {
                name: intent.name.clone(),
                uid: "pod-uid".into(),
            })
            .unwrap();
        state
            .record(Event::FinalizerRemoved {
                name: intent.name.clone(),
                uid: "pod-uid".into(),
            })
            .unwrap();
        state
            .record(Event::Released {
                name: intent.name,
                uid: "pod-uid".into(),
            })
            .unwrap();
        let mut snapshot = state.snapshot().unwrap();
        assert!(snapshot.is_fully_released().unwrap());
        snapshot.resources[0].node = Some("a-node-was-observed".into());
        assert!(!snapshot.is_fully_released().unwrap());
        snapshot.resources[0].node = None;
        snapshot.resources[0].container_id = Some("containerd://observed".into());
        assert!(!snapshot.is_fully_released().unwrap());
    }

    #[test]
    fn retained_container_generation_refuses_never_scheduled_proof() {
        let (_root, mut state, intent) = snapshot_fixture();
        let mut observed = Pod::default();
        observed.metadata.name = Some(intent.name.clone());
        observed.metadata.uid = Some("pod-uid".into());
        observed.status = Some(PodStatus {
            container_statuses: Some(vec![ContainerStatus {
                name: pod::CONTAINER.into(),
                container_id: Some("containerd://observed".into()),
                ..Default::default()
            }]),
            ..Default::default()
        });
        state.observe(&intent.name, &observed).unwrap();
        assert!(
            state
                .record(Event::TerminationObserved {
                    name: intent.name,
                    uid: "pod-uid".into(),
                    proof: ReleaseProof::NeverScheduled,
                })
                .is_err()
        );
        assert_eq!(state.snapshot().unwrap().unresolved_resources().unwrap(), 1);
    }

    /// A journal storage fault keeps the uncertainty class but names its
    /// bounded OS error class: without this, an intermittent reopen failure
    /// (a contended lock) is indistinguishable from every other custody
    /// uncertainty at the call site.
    #[test]
    fn journal_storage_faults_name_their_bounded_cause() {
        let root = tempfile::tempdir().unwrap();
        let binding = Binding {
            endpoint_fingerprint: "a".repeat(64),
            namespace: "user-eval".into(),
            namespace_uid: "namespace-uid".into(),
        };
        let directory = std::fs::File::open(root.path()).unwrap();
        let held = RunCustody::create_new(&directory, root.path(), binding.clone()).unwrap();
        assert_eq!(
            RunCustody::open(&directory, root.path(), binding).err(),
            Some(TaskRuntimeError::UncertainStorage(
                std::io::ErrorKind::WouldBlock
            )),
            "a journal lock still held elsewhere names its contention"
        );
        drop(held);
        // The named cause stays in the uncertainty class, so reconciliation
        // retries it exactly like the opaque variant it refines; both poles
        // are pinned, not just their equality.
        assert!(RecoveryProgress::Refused(TaskRuntimeError::Uncertain).is_retryable());
        assert!(
            RecoveryProgress::Refused(TaskRuntimeError::UncertainStorage(
                std::io::ErrorKind::WouldBlock
            ))
            .is_retryable()
        );
        assert!(!RecoveryProgress::Refused(TaskRuntimeError::Identity).is_retryable());
    }

    fn incarnation_binding() -> Binding {
        Binding {
            endpoint_fingerprint: "a".repeat(64),
            namespace: "user-eval".into(),
            namespace_uid: "namespace-uid".into(),
        }
    }

    /// The run incarnation is independent per journal, never derived from the
    /// shared binding, and reopen restores the persisted one verbatim rather
    /// than minting a successor that a sealed snapshot would not match.
    #[test]
    fn run_incarnation_is_independent_per_journal_and_restored_on_reopen() {
        let first_root = tempfile::tempdir().unwrap();
        let second_root = tempfile::tempdir().unwrap();
        let first_directory = std::fs::File::open(first_root.path()).unwrap();
        let second_directory = std::fs::File::open(second_root.path()).unwrap();
        let first =
            RunCustody::create_new(&first_directory, first_root.path(), incarnation_binding())
                .unwrap();
        let second =
            RunCustody::create_new(&second_directory, second_root.path(), incarnation_binding())
                .unwrap();
        assert_ne!(first.run_id, second.run_id);
        for run_id in [&first.run_id, &second.run_id] {
            assert_eq!(run_id.len(), 32);
            assert!(
                run_id
                    .bytes()
                    .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
            );
        }
        let persisted = first.run_id.clone();
        drop(first);
        let reopened =
            RunCustody::open(&first_directory, first_root.path(), incarnation_binding()).unwrap();
        assert_eq!(reopened.run_id, persisted);
    }

    /// The incarnation is minted before the journal file exists: a refused
    /// mint leaves nothing a later fresh create would have to replay or adopt.
    #[test]
    fn refused_run_incarnation_leaves_no_journal_behind() {
        let root = tempfile::tempdir().unwrap();
        let directory = std::fs::File::open(root.path()).unwrap();
        assert_eq!(
            RunCustody::create_new_with(&directory, root.path(), incarnation_binding(), || {
                Err(TaskRuntimeError::Admission)
            })
            .err(),
            Some(TaskRuntimeError::Admission)
        );
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);
        let created =
            RunCustody::create_new(&directory, root.path(), incarnation_binding()).unwrap();
        assert_eq!(created.run_id.len(), 32);
    }

    #[test]
    fn snapshot_file_contradiction_faults_provider_custody() {
        let (root, mut state, _intent) = snapshot_fixture();
        std::fs::write(root.path().join("task-custody.jsonl"), b"different").unwrap();
        assert!(state.snapshot().is_err());
        assert!(state.is_faulted);
        assert!(!state.is_ready);
        assert!(state.activate().is_err());
    }

    #[test]
    fn terminal_release_requires_each_exact_cri_id_and_actual_finished_at() {
        let time: k8s_openapi::apimachinery::pkg::apis::meta::v1::Time =
            serde_json::from_value(serde_json::json!("2026-10-18T00:00:00Z")).unwrap();
        let terminal = |name: &str, id: &str| ContainerStatus {
            name: name.into(),
            container_id: Some(id.into()),
            state: Some(ContainerState {
                terminated: Some(ContainerStateTerminated {
                    exit_code: 0,
                    container_id: Some(id.into()),
                    finished_at: Some(time.clone()),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut pod = Pod {
            spec: Some(PodSpec {
                containers: vec![Container {
                    name: "task".into(),
                    ..Default::default()
                }],
                init_containers: Some(vec![Container {
                    name: "install-helper".into(),
                    ..Default::default()
                }]),
                node_name: Some("node-a".into()),
                ..Default::default()
            }),
            status: Some(PodStatus {
                container_statuses: Some(vec![terminal("task", "containerd://task")]),
                init_container_statuses: Some(vec![terminal(
                    "install-helper",
                    "containerd://helper",
                )]),
                ..Default::default()
            }),
            ..Default::default()
        };
        pod.metadata.deletion_timestamp = Some(time);
        assert!(release_proof(&pod).unwrap().is_valid());
        let complete = pod.clone();
        pod.status
            .as_mut()
            .unwrap()
            .container_statuses
            .as_mut()
            .unwrap()[0]
            .state
            .as_mut()
            .unwrap()
            .terminated
            .as_mut()
            .unwrap()
            .finished_at = None;
        assert!(release_proof(&pod).is_none());
        pod = complete;
        pod.status
            .as_mut()
            .unwrap()
            .container_statuses
            .as_mut()
            .unwrap()[0]
            .state
            .as_mut()
            .unwrap()
            .terminated
            .as_mut()
            .unwrap()
            .container_id = Some("containerd://foreign".into());
        assert!(release_proof(&pod).is_none());
    }

    #[test]
    fn pending_root_copy_is_not_writer_fencing_but_finalized_roots_are_portable() {
        let root = tempfile::tempdir().unwrap();
        let binding = Binding {
            endpoint_fingerprint: "a".repeat(64),
            namespace: "user-eval".into(),
            namespace_uid: "namespace-uid".into(),
        };
        let mut state = RunCustody::open(
            &std::fs::File::open(root.path()).unwrap(),
            root.path(),
            binding.clone(),
        )
        .unwrap();
        state.activate().unwrap();
        let intent = Intent {
            execution: TrialExecutionContext {
                profile: "model".into(),
                task: "task".into(),
                repetition_index: 0,
                trial: 0,
                generation: 0,
            },
            writer_epoch: 1,
            task_id: "physical".into(),
            run_label: "run".into(),
            role: "agent".into(),
            name: "aiperf-agent-copy".into(),
            nonce: "a".repeat(32),
            intent: "b".repeat(64),
            spec_sha256: "c".repeat(64),
            execution_sha256: "d".repeat(64),
        };
        state.intent(intent.clone()).unwrap();
        drop(state);
        let copied = tempfile::tempdir().unwrap();
        std::fs::copy(
            root.path().join("task-custody.jsonl"),
            copied.path().join("task-custody.jsonl"),
        )
        .unwrap();
        assert!(matches!(
            RunCustody::open(
                &std::fs::File::open(copied.path()).unwrap(),
                copied.path(),
                binding.clone()
            ),
            Err(TaskRuntimeError::Uncertain)
        ));
        let mut state = RunCustody::open(
            &std::fs::File::open(root.path()).unwrap(),
            root.path(),
            binding.clone(),
        )
        .unwrap();
        state.reject(&intent.name, 403).unwrap();
        drop(state);
        std::fs::copy(
            root.path().join("task-custody.jsonl"),
            copied.path().join("task-custody.jsonl"),
        )
        .unwrap();
        let mut state = RunCustody::open(
            &std::fs::File::open(copied.path()).unwrap(),
            copied.path(),
            binding,
        )
        .unwrap();
        state.activate().unwrap();
        assert!(state.quarantined.is_empty());
        assert_eq!(state.writer_epoch, 2);
    }

    /// Reference `record`: validate on a full clone of the entries map, then
    /// publish. A differential oracle for the single-entry rollback in `record`.
    fn clone_validate_record(state: &mut RunCustody, event: Event) -> Result<(), TaskRuntimeError> {
        let mut entries = state.entries.clone();
        let mut epoch = state.writer_epoch;
        let mut writer_root = state.last_writer_root.clone();
        apply(
            &state.binding,
            &mut epoch,
            &mut writer_root,
            &mut entries,
            &event,
        )?;
        if let Err(error) = state.journal.append(&event) {
            state.is_faulted = true;
            state.is_ready = false;
            return Err(storage_uncertain(error));
        }
        state.entries = entries;
        state.writer_epoch = epoch;
        state.last_writer_root = writer_root;
        Ok(())
    }

    fn scripted_intent(name: &str, writer_epoch: u64) -> Intent {
        Intent {
            execution: TrialExecutionContext {
                profile: "model".into(),
                task: "task".into(),
                repetition_index: 0,
                trial: 0,
                generation: 0,
            },
            writer_epoch,
            task_id: "physical".into(),
            run_label: "run".into(),
            role: "agent".into(),
            name: name.into(),
            nonce: "a".repeat(32),
            intent: "b".repeat(64),
            spec_sha256: "c".repeat(64),
            execution_sha256: "d".repeat(64),
        }
    }

    /// A scripted sequence that drives every `Event` arm through both an
    /// accepted and a rejected transition, so the differential check below is
    /// not vacuous.
    fn scripted_events(binding: &Binding) -> Vec<Event> {
        let capacity = QuotaProof {
            quota_uid: "quota-uid".into(),
            resource_version: "1".into(),
            dimension: "pods".into(),
            hard: "0".into(),
            used: "0".into(),
            demand: "1000000000".into(),
        };
        let mut wrong_binding = binding.clone();
        wrong_binding.namespace = "other-namespace".into();
        vec![
            Event::Binding {
                binding: binding.clone(),
                run_id: "a".repeat(32),
            },
            Event::Binding {
                binding: wrong_binding,
                run_id: "a".repeat(32),
            },
            Event::WriterEpoch {
                epoch: 99,
                root: PathBuf::from("/tmp/elsewhere"),
            },
            Event::Intent {
                intent: scripted_intent("aiperf-agent-a", 1),
            },
            // Duplicate name must be refused without disturbing the ledger.
            Event::Intent {
                intent: scripted_intent("aiperf-agent-a", 1),
            },
            Event::Intent {
                intent: scripted_intent("not-prefixed", 1),
            },
            Event::Intent {
                intent: scripted_intent("aiperf-agent-b", 2),
            },
            Event::Intent {
                intent: scripted_intent("aiperf-agent-b", 1),
            },
            Event::Intent {
                intent: scripted_intent("aiperf-agent-c", 1),
            },
            Event::Intent {
                intent: scripted_intent("aiperf-agent-d", 1),
            },
            Event::Observed {
                name: "aiperf-agent-a".into(),
                resource_name: "aiperf-agent-a".into(),
                uid: "uid-a".into(),
                node: None,
                container_id: None,
            },
            Event::Observed {
                name: "aiperf-agent-a".into(),
                resource_name: "aiperf-agent-other".into(),
                uid: "uid-a".into(),
                node: None,
                container_id: None,
            },
            Event::Observed {
                name: "aiperf-agent-missing".into(),
                resource_name: "aiperf-agent-missing".into(),
                uid: "uid-x".into(),
                node: None,
                container_id: None,
            },
            Event::CreateRefused {
                name: "aiperf-agent-c".into(),
                code: 403,
            },
            Event::CreateRefused {
                name: "aiperf-agent-c".into(),
                code: 403,
            },
            Event::Rejected {
                name: "aiperf-agent-c".into(),
                code: Some(429),
            },
            Event::Rejected {
                name: "aiperf-agent-c".into(),
                code: Some(403),
            },
            Event::CreateRetried {
                name: "aiperf-agent-c".into(),
            },
            Event::CapacityRejected {
                name: "aiperf-agent-d".into(),
                proof: capacity.clone(),
            },
            Event::CreateRetried {
                name: "aiperf-agent-d".into(),
            },
            Event::DeleteRequested {
                name: "aiperf-agent-a".into(),
            },
            Event::DeleteRequested {
                name: "aiperf-agent-b".into(),
            },
            Event::TerminationObserved {
                name: "aiperf-agent-a".into(),
                uid: "uid-a".into(),
                proof: ReleaseProof::NeverScheduled,
            },
            Event::TerminationObserved {
                name: "aiperf-agent-a".into(),
                uid: "uid-wrong".into(),
                proof: ReleaseProof::NeverScheduled,
            },
            Event::FinalizerRemovalRequested {
                name: "aiperf-agent-a".into(),
                uid: "uid-a".into(),
            },
            Event::FinalizerRemoved {
                name: "aiperf-agent-a".into(),
                uid: "uid-a".into(),
            },
            Event::Released {
                name: "aiperf-agent-a".into(),
                uid: "uid-a".into(),
            },
            Event::Released {
                name: "aiperf-agent-a".into(),
                uid: "uid-a".into(),
            },
            Event::DeleteRequested {
                name: "aiperf-agent-a".into(),
            },
            Event::Observed {
                name: "aiperf-agent-a".into(),
                resource_name: "aiperf-agent-a".into(),
                uid: "uid-a".into(),
                node: None,
                container_id: None,
            },
            Event::Rejected {
                name: "aiperf-agent-b".into(),
                code: Some(400),
            },
            Event::CreateRetried {
                name: "aiperf-agent-b".into(),
            },
            Event::CapacityRejected {
                name: "aiperf-agent-b".into(),
                proof: capacity,
            },
        ]
    }

    /// The single-entry rollback in `record` must accept and reject exactly the
    /// transitions the clone-validate reference algorithm does, with the same
    /// errors and the same resulting ledger.
    #[test]
    fn record_matches_the_clone_validate_ledger_for_every_transition() {
        let (_root_a, mut actual, _) = snapshot_fixture();
        let (_root_b, mut oracle, _) = snapshot_fixture();
        let events = scripted_events(&actual.binding);
        let oracle_events = scripted_events(&oracle.binding);
        assert_eq!(events.len(), oracle_events.len());

        let mut accepted = 0usize;
        let mut rejected = 0usize;
        for (index, (event, oracle_event)) in events.into_iter().zip(oracle_events).enumerate() {
            let actual_result = actual.record(event);
            let oracle_result = clone_validate_record(&mut oracle, oracle_event);
            assert_eq!(
                actual_result, oracle_result,
                "decision diverged at scripted step {index}"
            );
            match actual_result {
                Ok(()) => accepted += 1,
                Err(_) => rejected += 1,
            }
            let actual_ledger = actual.snapshot().unwrap();
            let oracle_ledger = oracle.snapshot().unwrap();
            assert_eq!(
                actual_ledger.resources, oracle_ledger.resources,
                "ledger diverged at scripted step {index}"
            );
            assert_eq!(
                actual_ledger.provider_writer_epoch, oracle_ledger.provider_writer_epoch,
                "writer epoch diverged at scripted step {index}"
            );
            assert_eq!(
                actual.unresolved(),
                oracle.unresolved(),
                "unresolved set diverged at scripted step {index}"
            );
        }
        assert!(accepted >= 10, "only {accepted} transitions accepted");
        assert!(rejected >= 10, "only {rejected} transitions rejected");
    }
}
