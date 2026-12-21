// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! One worker-local task runtime and lifecycle over effect-only provider mechanisms.

mod capture;
mod command;

pub use capture::TaskCaptureError;
mod context;
mod lifecycle;
mod native_archive;
mod startup;
#[cfg(any(test, feature = "test-util"))]
pub mod test_support;
#[cfg(test)]
mod tests;
mod transport;

pub use command::transfer::{PreparedPrivateRoot, PrivateRootArchive, TransferReceipt};
pub use command::{
    CommandOutputSpool, CommandSettlementEvidence, PreparedExternalDriverCommand,
    TaskCommandAdapterProcess, TaskCommandSession, TaskQuiescence, TaskRuntime, TaskWindowOwner,
};
pub use context::TaskWindowInputs;
pub use lifecycle::{EvalTaskFactory, OpenTaskBudget, OpenedTask, TaskAdmissionEvidence};

use std::{any::Any, future::Future, pin::Pin, rc::Rc};

#[cfg(unix)]
use crate::model::wire::task::runtime::TaskCustodyPrefix;
use crate::model::wire::task::runtime::{
    DeletionObservation, HelperExit, HelperMode, OwnedTaskIdentity, TargetObservation,
    TaskPathProtections, TaskRole, TaskRuntimeError, TrialExecutionContext,
};
use aiperf_core::clock::Clock;
use aiperf_workloads::agent::api::environment::{EnvLabel, ResolvedEnvironmentSpec};
use tokio::io::{AsyncRead, AsyncWrite};

/// Bounds on the two passes of a provider's run-label orphan sweep.
///
/// The listing and removal passes have distinct costs and distinct callers:
/// a suite coordinator resuming an interrupted run may list a daemon with many
/// leftover resources, while an independent worker sweeps only its own label.
/// Carrying both values keeps those policies explicit instead of collapsing
/// them to one bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrphanSweepBounds {
    /// Bound on the listing pass that enumerates the label's resources.
    pub listing: std::time::Duration,
    /// Bound on the removal pass for each enumerated resource.
    pub removal: std::time::Duration,
}

impl OrphanSweepBounds {
    /// An independently owned worker's sweep: one minute per pass.
    pub const WORKER: Self = Self {
        listing: std::time::Duration::from_secs(60),
        removal: std::time::Duration::from_secs(60),
    };

    /// The suite coordinator's resume sweep: a resuming run lists a daemon
    /// shared with other work, so listing keeps the wider two-minute bound
    /// while removal stays at one minute.
    pub const COORDINATOR: Self = Self {
        listing: std::time::Duration::from_secs(120),
        removal: std::time::Duration::from_secs(60),
    };
}

/// Provider-owned run-label sweep, opened from the mechanism source that also
/// stamped the label on its resources.
///
/// This is the orphan backstop behind exact guards and a crashed process: an
/// owner sweeps only the label it independently owns and never a shared suite
/// label. A provider that cannot enumerate its resources by label has no
/// sweeper, which is distinct from an empty sweep.
pub trait OrphanSweeper {
    /// The listing/removal bounds this sweeper enforces, so a caller's policy
    /// choice stays observable.
    fn bounds(&self) -> OrphanSweepBounds;
    /// Remove every resource still carrying `label` and report how many were
    /// removed. A failure proves nothing about absence, so the caller retains
    /// its cleanup uncertainty.
    fn sweep<'a>(
        &'a self,
        label: &'a EnvLabel,
    ) -> LocalBoxFuture<'a, Result<u64, TaskRuntimeError>>;
}

/// Thread-safe composition source; each worker builds its own local mechanism.
pub trait TaskMechanismSource: Send + Sync + std::fmt::Debug {
    /// Reports selected ordinary-profile facts without building or initializing a mechanism.
    /// Unknown sources refuse; these facts never qualify a live provider.
    fn ordinary_runtime_facts(
        &self,
    ) -> Result<crate::model::wire::task::runtime::TaskMechanismFacts, TaskRuntimeError> {
        Err(TaskRuntimeError::Unsupported)
    }

    /// Initialize protected run custody after the caller owns the actual run root.
    /// Recovery accounts for each prior intent before worker dispatch, retaining
    /// unresolved exact executions as quarantine rather than a run-wide failure.
    fn initialize_run<'a>(
        &'a self,
        _run_directory: &'a std::fs::File,
        _run_root_label: &'a std::path::Path,
        _clock: &'a Rc<dyn Clock>,
    ) -> LocalBoxFuture<'a, Result<(), TaskRuntimeError>> {
        Box::pin(async { Ok(()) })
    }

    /// Prior exact executions whose resource custody is unresolved after recovery.
    /// The caller validates these identities and retains their trial reservations.
    fn quarantined_executions(&self) -> Vec<TrialExecutionContext> {
        Vec::new()
    }

    /// Whether this source records per-(generation, role) custody journals below
    /// the trial root, so superseded generations are deleted by exact ID rather
    /// than released over unaccounted resources.
    ///
    /// Absent, the caller keeps the source's existing custody authority: a
    /// task-ledger provider journals through its own mechanism source, and an
    /// ephemeral scripted provider records no external custody at all.
    fn binds_trial_custody_directory(&self) -> bool {
        false
    }

    /// Whether this source's custody evidence across process boundaries must be
    /// reconstructed from the run journal rather than from a source-owned
    /// ledger.
    ///
    /// A journal-reconstructing provider owns real external custody that the
    /// caller must recover from the journal before sweeping: unmatched starts
    /// stay quarantined until a sweep proves release. A ledger-owning provider
    /// already reconciled in [`Self::initialize_run`] and is not re-read here.
    fn reconstructs_journal_custody(&self) -> bool {
        false
    }

    /// The per-worker image-build runtime this source observes lazily built
    /// images through, or `None` when it prepares no images.
    ///
    /// The caller supplies the operator-shutdown source and the label stamped
    /// on helper containers, so the orphan backstop can attribute them to this
    /// run. Construction only; no daemon contact happens here.
    fn image_runtime(
        &self,
        _clock: &Rc<dyn Clock>,
        _cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
        _run_label: Option<&EnvLabel>,
    ) -> Option<Rc<dyn crate::execution::contracts::execution::DockerRuntime>> {
        None
    }

    /// Reconcile one retained verifier custody journal through a newly
    /// qualified provider owner.
    ///
    /// Cleanup-only: it never reconstructs a task runtime or admits a new task.
    /// The whole recovery runs inside this hook and only the committed prefix
    /// is returned, because the provider's cleanup backend borrows its own
    /// mechanism and cannot outlive this call.
    #[cfg(unix)]
    fn reconcile_verifier_custody<'a>(
        &'a self,
        _directory: &'a std::fs::File,
        _execution: &'a TrialExecutionContext,
        _clock: &'a Rc<dyn Clock>,
        _deadline: &'a crate::execution::Deadline,
    ) -> LocalBoxFuture<'a, Result<TaskCustodyPrefix, TaskRuntimeError>> {
        Box::pin(async { Err(TaskRuntimeError::Unsupported) })
    }

    /// Open this source's run-label orphan backstop, or `None` when it keeps
    /// no independently sweepable resources.
    ///
    /// `bounds` is the caller's sweep policy: an independently owned worker and
    /// a suite coordinator have different listing costs even though both sweep
    /// one label.
    fn open_orphan_sweeper(
        &self,
        _clock: &Rc<dyn Clock>,
        _bounds: OrphanSweepBounds,
    ) -> Option<Rc<dyn OrphanSweeper>> {
        None
    }

    /// Construct one worker's mechanism on its injected clock.
    fn build(
        &self,
        worker_id: &str,
        clock: &Rc<dyn Clock>,
    ) -> Result<Rc<dyn TaskMechanism>, TaskRuntimeError>;
}

/// Worker-local future: providers and operation handles never require Send.
pub type LocalBoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + 'a>>;
/// Independently owned incoming binary bytes.
pub type LocalReader = Box<dyn AsyncRead + Unpin>;
/// Independently owned outgoing binary bytes.
pub type LocalWriter = Box<dyn AsyncWrite + Unpin>;

/// Complete immutable source payload and authored topology held across pending opens.
#[derive(Clone)]
pub struct TaskTopologyRequest {
    /// Authored documents, source identity and startup policy.
    pub topology: crate::model::wire::task::topology::HarborComposeTopology,
    /// Captured environment subtree archive, never a mutable host path.
    pub environment_archive: std::sync::Arc<[u8]>,
}

impl TaskTopologyRequest {
    /// Prove the actual retained source bytes match the topology's admitted digest.
    pub fn validate(&self) -> Result<(), TaskRuntimeError> {
        self.topology
            .validate()
            .map_err(|_| TaskRuntimeError::Admission)?;
        if aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(
            &self.environment_archive,
        ) != self.topology.environment_archive_digest
        {
            return Err(TaskRuntimeError::Identity);
        }
        Ok(())
    }
}

/// Retained ordinary-environment contents bound to the exact image being opened.
/// This local preparation material is never serialized or recovered from host paths.
#[derive(Clone)]
pub struct TaskSourceInstall {
    image: String,
    archive: std::sync::Arc<[u8]>,
    digest: aiperf_core::digest::artifact_digest::ArtifactDigest,
}

impl TaskSourceInstall {
    /// Bind captured bytes to the immutable image selected by the source owner.
    pub fn new(image: String, archive: std::sync::Arc<[u8]>) -> Self {
        Self {
            image,
            digest: aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(&archive),
            archive,
        }
    }

    fn validate_for(&self, image: &str) -> Result<(), TaskRuntimeError> {
        if self.image.is_empty()
            || self.image != image
            || self.digest
                != aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(&self.archive)
        {
            return Err(TaskRuntimeError::Identity);
        }
        Ok(())
    }
}

/// Effect-free admission inputs. Explicit Agent-only secret overlays require
/// provider admission; they never enter task metadata or other command phases.
pub struct TaskAdmissionRequest<'a> {
    /// Optional complete multi-service topology; absent means the ordinary profile.
    pub topology: Option<&'a TaskTopologyRequest>,
    /// Optional ordinary prebuilt contents, installed after exact instance/context
    /// resolution under its provision deadline. Never combined with a topology.
    pub source_install: Option<&'a TaskSourceInstall>,
    /// Immutable resolved image, resource, user, workspace and public environment.
    pub spec: &'a ResolvedEnvironmentSpec,
    /// Resource ownership label.
    pub label: &'a EnvLabel,
    /// Unique execution/role identity.
    pub task_id: &'a str,
    /// Exact trusted execution within the protected run, never inferred from task_id.
    /// Providers with durable external custody require this context.
    pub execution: Option<&'a TrialExecutionContext>,
    /// Agent or separate fresh verifier admission.
    pub role: TaskRole,
}

/// How the provider obtains command identity, without string-valued default aliases.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TaskUserResolution {
    /// Resolve the explicit authored/image numeric or named user specification.
    Lookup(String),
    /// Observe the effective kernel identity of the backend's default exec user
    /// through the dedicated current-identity helper mode. Never implies root.
    BackendDefault,
}

/// A provider's pinned Harbor readiness behavior after a proven command timeout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HealthcheckTimeoutDisposition {
    /// Docker-style timeout exceptions abort readiness without another probe.
    #[default]
    Abort,
    /// GKE-style timeout results count as a failed probe only after lineage settles.
    RetrySettled,
}

/// Provider-declared HOME semantics, never copied from the helper's ambient environment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TaskHomePolicy {
    /// Preserve the admitted environment exactly, including an absent HOME.
    #[default]
    Preserve,
    /// When HOME is absent, derive it from the resolved command user's passwd entry.
    /// An explicit value, including an empty value, always wins.
    ResolvedUserDefault,
}

/// Immutable raw public context inputs from pinned image/daemon and authored policy.
/// Per-user defaults are resolved separately; Agent secret overlays are never here.
/// Debug is deliberately absent because authored public values remain protected.
#[derive(Clone)]
pub struct TaskContextRequest {
    /// Explicit lookup or a dedicated backend-default identity observation.
    pub user: TaskUserResolution,
    /// Effective absolute working directory.
    pub cwd: String,
    /// Raw public environment, with image/daemon/authored overlays already applied.
    /// HOME is still absent when it must be derived for each resolved phase user.
    pub environment: std::collections::BTreeMap<String, String>,
    /// Whether an absent HOME follows the resolved command user.
    pub home_policy: TaskHomePolicy,
}

/// Provider preparation, held locally and never serialized.
#[derive(Clone)]
pub struct PreparedTaskOpen {
    /// Complete retained topology source, assigned by the shared factory after admission.
    pub topology: Option<TaskTopologyRequest>,
    /// Factory-bound source contents retained through installation or cleanup.
    pub source_install: Option<TaskSourceInstall>,
    /// Expected lookup/image/ownership. Generation may be empty until create.
    pub identity: OwnedTaskIdentity,
    /// Initial lifecycle role.
    pub role: TaskRole,
    /// Selected initial-window inputs, assigned by the shared factory.
    /// Private delivery and control provenance never enter serialized task metadata.
    pub inputs: TaskWindowInputs,
    /// Provider-owned immutable preparation, downcast only by that provider.
    pub provider: Rc<dyn Any>,
}

/// Original terminal owner's permission to retire provider preparation memory.
/// Minted only after terminal cleanup and exact original accounting; this is
/// neither provider release evidence nor authority to admit, execute or delete.
/// No DTO, identity, readback or file can construct this nonserialized value.
pub struct TaskPreparationRetirement {
    identity: OwnedTaskIdentity,
    provider: Rc<dyn Any>,
    _accounted_prefix: Option<crate::model::wire::task::runtime::TaskCustodyPrefix>,
}

impl TaskPreparationRetirement {
    /// Final identity retained by the original close owner, including recreates.
    pub fn identity(&self) -> &OwnedTaskIdentity {
        &self.identity
    }

    /// Actual original preparation, not a reconstructed provider description.
    pub fn provider(&self) -> &Rc<dyn Any> {
        &self.provider
    }
}

/// Duplex bytes plus independent transport status and cancellation custody.
/// Dropping an observer does not drop this value: the shared command registry owns it.
pub struct HelperTransport {
    /// Framed requests; retained until explicit terminal/status completion.
    pub input: LocalWriter,
    /// Protected framed helper stdout (authored output is nested frames).
    pub output: LocalReader,
    /// Separately drained helper diagnostics; never interpreted as authority.
    pub stderr: LocalReader,
    /// Explicit exec status, never inferred from EOF or local task join.
    pub completion: LocalBoxFuture<'static, Result<HelperExit, TaskRuntimeError>>,
    /// Provider-specific process/websocket owner; no remote kill on observer timeout.
    pub custody: Box<dyn Any>,
}

/// Effect mechanism only. All lifecycle, framing and evidence live in the runtime.
pub trait TaskMechanism {
    /// Select the pinned backend's readiness timeout semantics, never a user knob.
    fn healthcheck_timeout_disposition(&self) -> HealthcheckTimeoutDisposition {
        HealthcheckTimeoutDisposition::Abort
    }
    /// Whether this mechanism's backend identity admits keyed capture.
    ///
    /// A property of the mechanism that stamped `identity.backend`, so it is
    /// answered per task rather than per run: a backend whose generation is a
    /// concrete, addressable container can key captured traffic to it, while a
    /// backend without that identity cannot. It grants no capture authority by
    /// itself; the caller still proves its own capture-plane eligibility.
    fn admits_keyed_capture(&self) -> bool {
        false
    }
    /// Exact reserved paths of this mechanism's own command authority for the
    /// bound task generation, plus the task-owned writable mount targets the
    /// retained preparation or topology admitted. Derived only from retained
    /// preparation and the pinned identity: no remote effects, no guessed
    /// mappings, and never a fabricated empty inventory — an unprovable
    /// mapping is an explicit error. Every implementer answers explicitly.
    fn path_protections(
        &self,
        target: &OwnedTaskIdentity,
    ) -> Result<TaskPathProtections, TaskRuntimeError>;
    /// Validate without remote effects or credential resolution.
    fn admit(
        &self,
        request: TaskAdmissionRequest<'_>,
    ) -> Result<PreparedTaskOpen, TaskRuntimeError>;
    /// Qualify the actual provider connection before create intent or resource effects.
    /// The factory retains its selected inputs and the same pending-open owner;
    /// other providers preserve their original preparation without extra effects.
    fn qualify_preparation<'a>(
        &'a self,
        open: &'a PreparedTaskOpen,
        _scope: Option<&'a crate::execution::task_custody::recording::TaskResourceAdmissionScope>,
    ) -> LocalBoxFuture<'a, Result<PreparedTaskOpen, TaskRuntimeError>> {
        Box::pin(async move { Ok(open.clone()) })
    }
    /// Retire only local preparation memory after the original terminal owner
    /// completed cleanup and exact accounting. Success is not release evidence.
    fn retire_preparation(
        &self,
        _retirement: TaskPreparationRetirement,
    ) -> Result<(), TaskRuntimeError> {
        Ok(())
    }
    /// Produce the topology's bootstrap plan before final service context resolution.
    fn startup_plan(
        &self,
        _open: &PreparedTaskOpen,
    ) -> Result<Option<crate::model::wire::task::topology::TaskStartupPlan>, TaskRuntimeError> {
        Ok(None)
    }
    /// Pin an observed nested service while retaining the original outer-resource owner.
    fn activate_service<'a>(
        &'a self,
        _open: &'a PreparedTaskOpen,
        _outer: &'a OwnedTaskIdentity,
        _observed: &'a crate::model::wire::task::topology::ServiceActivation,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
        Box::pin(async { Err(TaskRuntimeError::Unsupported) })
    }
    /// Create only while the concrete factory owns pending-open registration.
    fn create<'a>(
        &'a self,
        open: &'a PreparedTaskOpen,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>>;
    /// Observe exact identity/readiness; never silently adopt a replacement.
    fn inspect<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>>;

    /// Read raw command defaults for this exact target, without prior-window overlays.
    /// Startup/readiness identity can differ; no user/cwd/environment is inferred
    /// from that separate baseline or from an earlier window's resolved HOME.
    /// An effective-context-only mechanism needs no raw base; absent both, the
    /// shared factory refuses admission without guessing command identity.
    fn command_context_base<'a>(
        &'a self,
        _target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TaskContextRequest, TaskRuntimeError>> {
        Box::pin(async { Err(TaskRuntimeError::Admission) })
    }
    /// Return the exact image/daemon startup context before phase overlays.
    /// Used only before Agent mutation for authored environment readiness.
    fn baseline_context<'a>(
        &'a self,
        _target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TaskContextRequest, TaskRuntimeError>> {
        Box::pin(async { Err(TaskRuntimeError::Unsupported) })
    }
    /// Attach the fixed helper mode, returning independently owned channels.
    fn open_helper_stream<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
        mode: HelperMode,
    ) -> LocalBoxFuture<'a, Result<HelperTransport, TaskRuntimeError>>;
    /// Resolve exact-generation release, retaining required termination or
    /// qualified never-started evidence before any object disappearance.
    /// Ambiguous create, API acknowledgement and absence alone cannot return true.
    fn delete<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<DeletionObservation, TaskRuntimeError>>;

    /// Provider-qualified interactive Agent CommandV2 support, without effects.
    /// Ordinary CommandV2 support alone does not qualify stdin half-close/custody.
    fn supports_agent_protocol(&self) -> bool {
        false
    }
}
