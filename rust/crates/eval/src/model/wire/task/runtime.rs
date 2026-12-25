// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Provider-neutral task observations. None of these values is authority evidence.

use std::{collections::BTreeMap, fmt, io, path::PathBuf, time::Duration};

use crate::model::wire::task::protocol::CommandPurpose;
use serde::{Deserialize, Serialize};

/// Exact committed custody prefix; this alone is not qualified resource release.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskCustodyPrefix {
    /// Number of dense validated records, including provider binding records.
    pub records: u64,
    /// Exact bytes including newline delimiters.
    pub bytes: u64,
    /// SHA-256 of the validated, synced bytes under the retained journal lock.
    pub sha256: String,
}

/// Container startup policy, independent of authored command-phase identities.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskStartupProfile {
    /// Docker preserves the image's default ENTRYPOINT and USER at container startup.
    DockerImageDefault,
    /// Kubernetes preserves ENTRYPOINT but explicitly starts it with UID/GID zero.
    /// This is not Docker image-USER equivalence.
    KubernetesRootEntrypoint,
}

/// Numeric startup identity established by the selected provider policy.
/// No authored Agent, Harness or Verifier command identity is implied.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskStartupIdentity {
    /// Effective startup user.
    pub uid: u32,
    /// Effective startup primary group.
    pub gid: u32,
}

/// Recorded protected startup semantics. Absence stays unknown.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskStartupDisclosure {
    /// Provider policy used for the unchanged image ENTRYPOINT.
    pub profile: TaskStartupProfile,
    /// Explicit numeric startup identity, absent when image default was not resolved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity: Option<TaskStartupIdentity>,
}

impl TaskStartupDisclosure {
    /// Docker's image default is preserved; no numeric USER is fabricated.
    pub const fn docker() -> Self {
        Self {
            profile: TaskStartupProfile::DockerImageDefault,
            identity: None,
        }
    }

    /// The current native Pod policy explicitly fixes the ENTRYPOINT UID/GID.
    pub const fn kubernetes() -> Self {
        Self {
            profile: TaskStartupProfile::KubernetesRootEntrypoint,
            identity: Some(TaskStartupIdentity { uid: 0, gid: 0 }),
        }
    }

    /// Whether this is one of the implemented, completely recorded policies.
    pub fn is_valid(self) -> bool {
        match self.profile {
            TaskStartupProfile::DockerImageDefault => self.identity.is_none(),
            TaskStartupProfile::KubernetesRootEntrypoint => {
                self.identity == Some(TaskStartupIdentity { uid: 0, gid: 0 })
            }
        }
    }

    /// Content-free public qualification, never a projection of raw task/user data.
    pub const fn qualification(self) -> &'static str {
        match self.profile {
            TaskStartupProfile::DockerImageDefault => {
                "startup preserves image ENTRYPOINT/USER; numeric startup identity unrecorded"
            }
            TaskStartupProfile::KubernetesRootEntrypoint => {
                "startup preserves image ENTRYPOINT with UID/GID 0; authored command identities are separate; not Docker image-USER equivalent"
            }
        }
    }
}

/// Fully resolved authored command identity and environment, never guessed by dispatch.
#[derive(Clone, PartialEq, Eq)]
pub struct TaskCommandContext {
    /// Absolute authored working directory.
    pub cwd: String,
    /// Complete effective task environment (not the helper's environment).
    pub environment: BTreeMap<String, String>,
    /// Resolved effective user.
    pub uid: u32,
    /// Resolved primary group.
    pub gid: u32,
    /// Exact supplementary groups.
    pub groups: Vec<u32>,
}

impl fmt::Debug for TaskCommandContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TaskCommandContext")
            .field("uid", &self.uid)
            .field("gid", &self.gid)
            .finish_non_exhaustive()
    }
}

/// Explicit command inputs; the runtime adds task and command generation IDs.
#[derive(Clone)]
pub struct TaskCommand {
    /// Admitted operation phase.
    pub purpose: CommandPurpose,
    /// Literal argv (shell use must be explicit).
    pub argv: Vec<String>,
    /// Absolute working directory.
    pub cwd: String,
    /// Complete effective child environment.
    pub environment: BTreeMap<String, String>,
    /// Effective numeric user.
    pub uid: u32,
    /// Effective primary group.
    pub gid: u32,
    /// Supplementary groups.
    pub groups: Vec<u32>,
    /// Initial bounded input, followed by framed stdin EOF.
    pub stdin: Vec<u8>,
    /// Optional authored lifetime, distinct from an observation window.
    pub lifetime: Option<Duration>,
}

/// Why a live command entered lineage settlement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettlementCause {
    /// Explicit caller stop.
    Cancelled,
    /// Authored command lifetime or live Agent budget exhausted.
    Deadline,
    /// Agent admission permanently closed before freeze.
    Quiescence,
}

/// Observed command state; authored exits 124/137 remain ordinary Exited values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommandState {
    /// Command still owns its slot, including attachment/start in flight.
    Running,
    /// Leader exited normally and all output was drained.
    Exited {
        /// The exit code.
        exit_code: i32,
    },
    /// Live command lineage was settled for the stated cause.
    Settled {
        /// The exit code.
        exit_code: i32,
        /// The cause.
        cause: SettlementCause,
    },
}

/// Cumulative bounded output snapshot. Debug never exposes authored bytes.
#[derive(Clone, PartialEq, Eq)]
pub struct CommandObservation {
    /// Retained stdout head and tail within the bounded output policy.
    pub stdout: Vec<u8>,
    /// Retained stderr head and tail within the bounded output policy.
    pub stderr: Vec<u8>,
    /// Observed byte count before retention limits.
    pub raw_output_bytes: u64,
    /// Some authored output exceeded the retention bound.
    pub is_truncated: bool,
    /// Running or validated terminal state.
    pub state: CommandState,
}

impl fmt::Debug for CommandObservation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommandObservation")
            .field("raw_output_bytes", &self.raw_output_bytes)
            .field("is_truncated", &self.is_truncated)
            .field("state", &self.state)
            .finish()
    }
}

/// Trusted caller's exact execution identity within the custody-bound run.
/// Physical task UUIDs and diagnostic labels cannot substitute for this value.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrialExecutionContext {
    /// Endpoint profile selected by the controller.
    pub profile: String,
    /// Selected immutable task member.
    pub task: String,
    /// Logical repetition index.
    pub repetition_index: u32,
    /// Trial index within that logical repetition.
    pub trial: u32,
    /// Outcome/regrade generation; not the custody writer epoch.
    pub generation: u32,
}

/// Bind a trial's logical execution before any physical task UUID is minted.
pub trait TrialKeyExecution {
    /// The trial's execution context for `generation`.
    fn execution_identity(&self, generation: u32) -> TrialExecutionContext;
}

impl TrialKeyExecution for crate::model::wire::trial::identity::TrialKey {
    fn execution_identity(&self, generation: u32) -> TrialExecutionContext {
        TrialExecutionContext {
            profile: self.repetition.endpoint_profile_id.clone(),
            task: self.repetition.task_id.clone(),
            repetition_index: self.repetition.repetition_index,
            trial: self.trial_index,
            generation,
        }
    }
}

impl TrialExecutionContext {
    /// Validate bounded single-component public identifiers before persistence.
    pub fn is_valid(&self) -> bool {
        [&self.profile, &self.task].iter().all(|value| {
            !value.is_empty()
                && value.len() <= 256
                && !matches!(value.as_str(), "." | "..")
                && !value.contains(['/', '\\'])
                && !value.chars().any(char::is_control)
        })
    }

    /// A quarantined older trial fences replacements of the same logical repetition.
    pub fn same_repetition(&self, other: &Self) -> bool {
        self.profile == other.profile
            && self.task == other.task
            && self.repetition_index == other.repetition_index
    }
}

/// Exact in-container path authority of one bound task generation, derived by
/// the selected mechanism from its retained preparation and pinned identity —
/// never serialized, never evidence, and never guessed from observed mounts or
/// authored strings. Every value is absolute in the task's own mount namespace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskPathProtections {
    /// Reserved directory roots: a path at or beneath one is mechanism-owned
    /// (the read-only helper/authority mount, a masked alias mount point, and
    /// provider-owned staging).
    pub protected_subtrees: Vec<PathBuf>,
    /// Reserved exact paths: one mechanism-owned file (for example the DinD
    /// service-activation observation file). A leaf claims no parent or child.
    pub protected_leaves: Vec<PathBuf>,
    /// The absolute helper executable the mechanism actually prepared or
    /// observed for the bound generation, when the mechanism has one. Absent
    /// only for a mechanism with no helper executable (a scripted fake);
    /// callers must never substitute a guessed path.
    pub command_authority: Option<PathBuf>,
    /// Exact task-owned writable mount targets admitted by the retained
    /// preparation or topology (a declared workspace target, or the retained
    /// topology's authored writable mount targets for the selected service).
    /// Mechanism-owned read-only plumbing lives in the protected sets, and
    /// authored bindings the topology retains byte-exact but never parses out
    /// (nested Compose service volumes) are not claimed here.
    pub task_owned_mounts: Vec<PathBuf>,
}

impl TaskPathProtections {
    /// The explicit empty inventory of a scripted fake with no real mount
    /// namespace and no helper executable. This is never a real provider's
    /// answer: a mechanism whose mapping cannot be proven from its retained
    /// preparation returns an error instead.
    pub const fn scripted_fake() -> Self {
        Self {
            protected_subtrees: Vec::new(),
            protected_leaves: Vec::new(),
            command_authority: None,
            task_owned_mounts: Vec::new(),
        }
    }
}

/// Exact resource identity, including its non-reusable provider generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnedTaskIdentity {
    /// Trusted execution/role nonce, also sent in helper requests.
    pub task_id: String,
    /// Concrete provider kind.
    pub backend: String,
    /// Daemon endpoint or cluster/namespace identity (never credentials).
    pub site: String,
    /// Resource lookup key; not sufficient identity on its own.
    pub resource: String,
    /// Immutable container ID or pod UID/container incarnation.
    pub generation: String,
    /// Container runtime incarnation, pinned at readiness for pod providers.
    pub container_generation: Option<String>,
    /// Explicit workload container.
    pub container: String,
    /// Admitted immutable image identity.
    pub image: String,
}

/// Validate monotonic physical lineage without granting live resource authority.
/// A first observation may add a generation/incarnation but cannot replace a pin.
pub fn validate_resource_observation(
    expected: &OwnedTaskIdentity,
    actual: &OwnedTaskIdentity,
) -> Result<(), TaskRuntimeError> {
    if expected.task_id != actual.task_id
        || expected.backend != actual.backend
        || expected.site != actual.site
        || expected.resource != actual.resource
        || expected.container != actual.container
        || expected.image != actual.image
        || actual.generation.is_empty()
        || (!expected.generation.is_empty() && expected.generation != actual.generation)
        || (expected.container_generation.is_some()
            && expected.container_generation != actual.container_generation)
    {
        return Err(TaskRuntimeError::Identity);
    }
    Ok(())
}

/// Strict descriptive wire projection; decoding does not establish physical custody.
#[derive(Serialize, Deserialize)]
#[serde(remote = "OwnedTaskIdentity", deny_unknown_fields)]
pub(crate) struct OwnedTaskIdentityWire {
    /// Trusted execution/role nonce, also sent in helper requests.
    pub task_id: String,
    /// Concrete provider kind.
    pub backend: String,
    /// Daemon endpoint or cluster/namespace identity (never credentials).
    pub site: String,
    /// Resource lookup key; not sufficient identity on its own.
    pub resource: String,
    /// Immutable container ID or pod UID/container incarnation.
    pub generation: String,
    /// Container runtime incarnation, pinned at readiness for pod providers.
    pub container_generation: Option<String>,
    /// Explicit workload container.
    pub container: String,
    /// Admitted immutable image identity.
    pub image: String,
}

/// Evidence of one followed same-generation container restart. The mechanism
/// re-binds its activation/exec target when the container ID and bind mounts
/// are unchanged and only the start generation (`State.StartedAt` /
/// `RestartCount`) moved. A changed container ID requires separately authorized
/// [`RecreateTransition`] evidence with explicit predecessor disposition. This
/// restart transition never establishes a new container identity; a changed
/// mount set fails closed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RestartTransition {
    /// `State.StartedAt` retained before this transition.
    pub previous_started_at: String,
    /// Freshly observed `State.StartedAt`.
    pub observed_started_at: String,
    /// `RestartCount` retained before this transition.
    pub previous_restart_count: u64,
    /// Freshly observed `RestartCount`.
    pub observed_restart_count: u64,
}

/// Evidence of one followed recreate: the pinned container generation
/// disappeared or changed and the target was re-resolved through the owning
/// authority (ownership labels for local Docker, the compose project+service
/// for DinD). The mechanism has already re-bound its activation/exec target.
/// An image-digest move across the recreate is followed but recorded here,
/// never silent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecreateTransition {
    /// The retained identity before re-resolution (previous container
    /// generation and image identity).
    pub previous_identity: OwnedTaskIdentity,
    /// Resolved daemon image identity before the recreate.
    pub previous_image_id: String,
    /// Resolved daemon image identity after the recreate.
    pub observed_image_id: String,
    /// Whether the previous generation is proven gone or stopped. Only a
    /// retired previous generation proves its command lineages dead; a
    /// replacement whose old container still runs is followed but never
    /// releases lineage fences.
    pub previous_generation_retired: bool,
    /// Whether the previous generation is proven absent (deleted). Lineage
    /// retirement and resource release are different proofs: a stopped
    /// predecessor is retired but not absent and must stay in custody until
    /// its deletion is proven.
    pub previous_generation_absent: bool,
    /// `State.StartedAt` retained before this transition.
    pub previous_started_at: String,
    /// Freshly observed `State.StartedAt`.
    pub observed_started_at: String,
    /// `RestartCount` retained before this transition.
    pub previous_restart_count: u64,
    /// Freshly observed `RestartCount`.
    pub observed_restart_count: u64,
}

/// Readiness observations from create or inspect, not readiness evidence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetObservation {
    /// Observed immutable resource identity.
    pub identity: OwnedTaskIdentity,
    /// Placement was admitted (PodScheduled for Kubernetes), independent of image/helper readiness.
    pub is_admitted: bool,
    /// Workload is running and its helper/context are ready.
    pub is_ready: bool,
    /// Resolved authored context; absent means no context-dependent dispatch admission.
    pub context: Option<TaskCommandContext>,
    /// Followed restart transition evidence when the observed start generation
    /// moved under an unchanged identity; the mechanism has already re-bound.
    /// The runtime records it as custody evidence before the next command.
    pub restart: Option<RestartTransition>,
    /// Followed recreate transition evidence when the pinned container
    /// generation was replaced and re-resolved through the owning authority;
    /// the mechanism has already re-bound. `identity` is the new generation;
    /// the transition carries the previous identity and both image identities.
    pub recreate: Option<RecreateTransition>,
}

/// Provider observation of definitively resolved exact-generation release.
/// API deletion acknowledgement or absence alone must never establish this.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeletionObservation {
    /// True only after create ambiguity is resolved and the provider has retained
    /// required exact-generation termination/qualified never-started evidence,
    /// completed owned deletion, and observed absence. A definite no-create
    /// rejection also releases custody. This is not command-terminal authority.
    pub is_absent: bool,
}

/// Fixed helper invocation mode; commands never appear in exec argv.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HelperMode {
    /// Version-two command framing.
    CommandV2,
    /// Response-only kernel identity observation for a backend's default exec user.
    /// Uses existing Resolved framing, never a magic Resolve name or root fallback.
    CurrentIdentityV2,
}

impl HelperMode {
    /// The exact helper argv token selecting this mode. Providers compose exec
    /// argv from this single owner. The standalone static command-authority
    /// binary cannot link this crate and keeps its own parser literals, pinned
    /// from that side by its supervisor tests.
    pub const fn argv(self) -> &'static str {
        match self {
            HelperMode::CommandV2 => "framed-v2",
            HelperMode::CurrentIdentityV2 => "identity-v2",
        }
    }
}

/// Local transport status, separate from the authored command's exit code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HelperExit {
    /// Explicit successful helper transport completion.
    pub is_success: bool,
}

/// Task admission role, frozen before any remote effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskRole {
    /// Agent task, initially permitting only Harness commands.
    Agent,
    /// Separate fresh-verifier task.
    Verifier,
}

impl<'de> Deserialize<'de> for TaskRole {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match String::deserialize(deserializer)?.as_str() {
            "agent" => Ok(Self::Agent),
            "verifier" => Ok(Self::Verifier),
            _ => Err(serde::de::Error::custom("unknown task role")),
        }
    }
}

/// Bounded, content-free errors safe for retained diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaskRuntimeError {
    /// Request cannot be admitted unchanged.
    Admission,
    /// The selected backend does not implement this explicit operation or mode.
    Unsupported,
    /// The selected backend does not implement the authored multi-service
    /// (Docker Compose) task topology. Distinct from [`Self::Unsupported`] so a
    /// refusal names the unsupported configuration instead of the backend's
    /// general capability, and stays content-free.
    UnsupportedTopology,
    /// An operation was attempted in the wrong lifecycle phase.
    Phase,
    /// Agent activation is one-shot, including unbounded activation.
    AlreadyActivated,
    /// A command or transfer still owns the operation slot.
    Busy,
    /// The exact generation changed or disappeared.
    Identity,
    /// A caller deadline expired; not proof of remote termination.
    Deadline,
    /// Deadline expired before any authored Start or unsettled transfer trial.
    /// This is not a command terminal or remote termination proof.
    NotStartedDeadline,
    /// A definite permanent refusal. No retry or quota cause is inferred.
    PermanentCreateRejection,
    /// Structured retryable capacity refusal with exact-intent absence proof.
    DefiniteCreateRejection,
    /// Transient API throttling with exact-intent absence proof, not a capacity exclusion.
    CreateThrottled,
    /// Placement/admission wait exhausted before the admitted milestone.
    AdmissionExhausted,
    /// The post-admission image/helper/context provisioning allowance expired.
    ProvisionExpired,
    /// Transport or helper status is missing/failed.
    Transport,
    /// A completed optional export proved the selected file absent.
    Missing,
    /// Read-only export was explicitly refused with delivered failure status.
    Refused,
    /// Invalid, truncated, reordered or oversized framing.
    Protocol,
    /// Custody remains but terminal evidence cannot be established.
    Uncertain,
    /// Retained custody storage could not be reopened or revalidated, so custody
    /// itself could not be established. This is the same uncertainty class as
    /// [`Self::Uncertain`], and it names the bounded OS error class that the
    /// storage seam observed, so a failed recovery diagnoses its own cause
    /// instead of collapsing every storage fault into one opaque variant.
    UncertainStorage(io::ErrorKind),
    /// The guard has invalidated this operation handle.
    Closed,
}

impl TaskRuntimeError {
    /// Whether this error is the uncertainty class: custody may remain and no
    /// terminal evidence was established. [`Self::UncertainStorage`] belongs to
    /// this class, because an unreadable journal is exactly how uncertainty
    /// arises, and it differs only in naming its bounded cause.
    pub fn is_uncertain(&self) -> bool {
        matches!(self, Self::Uncertain | Self::UncertainStorage(_))
    }
}

impl fmt::Display for TaskRuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Self::UncertainStorage(kind) = self {
            return write!(f, "task custody storage is uncertain: {kind:?}");
        }
        f.write_str(match self {
            Self::Admission => "task admission refused",
            Self::Unsupported => "task backend does not support the requested operation",
            Self::UnsupportedTopology => {
                "multi-service (Docker Compose) task topology is not supported by the selected task backend"
            }
            Self::Phase => "task operation not admitted in this phase",
            Self::AlreadyActivated => "task agent already activated",
            Self::Busy => "task operation slot occupied",
            Self::Identity => "task generation does not match",
            Self::Deadline => "task operation deadline exhausted",
            Self::NotStartedDeadline => "task deadline exhausted before authored start",
            Self::PermanentCreateRejection => "task create permanently refused by admission",
            Self::DefiniteCreateRejection => {
                "task create rejected with exact resource absence proven"
            }
            Self::CreateThrottled => "task create throttled with exact resource absence proven",
            Self::AdmissionExhausted => "task placement admission wait exhausted",
            Self::ProvisionExpired => "task post-admission provisioning allowance exhausted",
            Self::Transport => "task helper transport failed or lacks status",
            Self::Missing => "selected task artifact does not exist",
            Self::Refused => "task helper refused the file export",
            Self::Protocol => "invalid task helper framing",
            Self::Uncertain => "task command custody is uncertain",
            Self::UncertainStorage(_) => "task custody storage is uncertain",
            Self::Closed => "task guard is closing or closed",
        })
    }
}
impl std::error::Error for TaskRuntimeError {}

/// Selected ordinary-profile mechanism class, not an observed resource identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskMechanismBackend {
    /// A real container provider; this alone is not provider qualification.
    Container(TaskBackendClass),
    /// A scripted mechanism, never Docker or Kubernetes evidence.
    Scripted,
}

/// Pure selected mechanism facts, not initialization or execution authority.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskMechanismFacts {
    /// Effect backend class, never a cross-backend equivalence assertion.
    pub backend: TaskMechanismBackend,
    /// Selected framed command contract, not a live helper observation.
    pub helper_protocol_version: u32,
    /// Interactive Agent admission support, never live-provider qualification.
    pub supports_agent_protocol: bool,
    /// Provider startup profile and explicit startup identity, not authored phases.
    /// Scripted mechanisms have no real container startup observation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub startup: Option<crate::model::wire::task::runtime::TaskStartupDisclosure>,
}

/// Task runtime semantics that participate in score and timing identity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuntimeDisclosure {
    /// Effect backend class, never a cross-backend equivalence assertion.
    pub backend: TaskBackendClass,
    /// Shared framed command authority protocol.
    pub helper_protocol_version: u32,
    /// Effective finite bounds and their explicitly resolved sources.
    pub budgets: crate::model::wire::budget::ResolvedBudgets,
    /// Provider startup profile and explicit startup identity, not authored phases.
    /// Missing older evidence remains unknown and is never reconstructed from config.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub startup: Option<crate::model::wire::task::runtime::TaskStartupDisclosure>,
}

/// The task execution backend, independent of placement and endpoint profiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskBackendClass {
    /// A Docker task container.
    Docker,
    /// A Kubernetes task Pod.
    Kubernetes,
}

impl RuntimeDisclosure {
    /// Whether the helper and complete budget policy are recognized and executable.
    pub fn is_valid(&self) -> bool {
        use crate::model::wire::budget::BudgetPolicy;
        if self.helper_protocol_version != crate::model::wire::task::protocol::VERSION {
            return false;
        }
        if let Some(startup) = self.startup {
            use crate::model::wire::task::runtime::TaskStartupProfile;
            let expected = match self.backend {
                TaskBackendClass::Docker => TaskStartupProfile::DockerImageDefault,
                TaskBackendClass::Kubernetes => TaskStartupProfile::KubernetesRootEntrypoint,
            };
            if !startup.is_valid() || startup.profile != expected {
                return false;
            }
        }
        if self.budgets.policy == BudgetPolicy::CurrentV1
            && self.backend != TaskBackendClass::Docker
        {
            return false;
        }
        self.budgets.is_valid()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scripted_fake_inventory_is_explicitly_empty() {
        let protections = TaskPathProtections::scripted_fake();
        assert!(protections.protected_subtrees.is_empty());
        assert!(protections.protected_leaves.is_empty());
        assert_eq!(protections.command_authority, None);
        assert!(protections.task_owned_mounts.is_empty());
    }

    #[test]
    fn helper_mode_argv_tokens_are_the_exact_helper_parser_contract() {
        // The standalone helper binary parses exactly these tokens; its own
        // supervisor tests pin the same literals from the binary side.
        assert_eq!(HelperMode::CommandV2.argv(), "framed-v2");
        assert_eq!(HelperMode::CurrentIdentityV2.argv(), "identity-v2");
    }
}
