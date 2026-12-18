// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! [`FakeContainerRuntime`]: an in-memory implementation of the existing
//! eval `DockerRuntime` provider trait for the suite fault matrix. It is **not** a sandbox backend: it exists only in test
//! builds and in builds with the `fake-container-runtime` feature, which
//! the CLI's fake-runtime e2e enables. A production binary never contains
//! it, so no run can silently score against it.
//!
//! The fake runs the real trial lifecycle ([`crate`]) and the
//! real environment factory over a modeled workspace:
//!
//! - **Images.** A task's `environment/fake-image.json`
//!   (`{"task": "<name>", "files": {"<path>": "<content>"}}`) is the image:
//!   its bytes' SHA-256 is the image ID, its files the base workspace.
//! - **Agent commands.** `write <path> <content>` sets a workspace file;
//!   `exit <status>` returns the low eight bits of a signed 32-bit fixture status.
//!   Any other command exits 0. Commands run through
//!   `exec_live_command_async`, exactly where the sandbox dispatcher sends
//!   them.
//! - **Freeze / apply / verify.** The freeze reports a patch of the changed
//!   files in a fixed `fake-patch v1` format; the fresh verifier's apply
//!   step applies it; the verifier scores 1 when every file named in the
//!   task's `tests/fake-expect.json` holds its expected content (or is absent
//!   for a JSON null expectation), else 0, and writes `reward.json`.
//! - **Oracle.** A task's `solution/solve.sh` holds `write <path> <content>`
//!   lines; installing `solution/` at `/solution` stores them, and running
//!   `/solution/solve.sh` applies them to the workspace.
//! - **Prepared images.** With [`FakeScript::image_store`] the built images
//!   and tags persist
//!   in that JSON file, so separate CLI processes (`eval images`, then
//!   `eval eligibility` or `eval run`) share them as a daemon's image store
//!   would.
//! - **Image facts.** The facts script reports the uv version
//!   [`FakeScript::uv_versions`] names for the task (none when absent) and
//!   [`FakeScript::available_kib`] free KiB.
//! - **Faults.** A [`FakeScript`] injects, per task, the first `times`
//!   occurrences of a provider failure at one operation: environment create
//!   (`EnvironmentOpen`), an agent command (`SandboxLost`), the freeze, or
//!   the verifier run (a verifier fault). A task can also block its agent
//!   commands on a gate the test releases.

mod artifact_collect;
#[cfg(unix)]
mod git_replay;
#[cfg(any(test, feature = "test-util"))]
mod native_archive;
mod task_mechanism;

use std::collections::BTreeMap;
use std::future::Future;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use crate::execution::contracts::execution::{
    DockerBuildRequest, DockerCommandCleanupFence, DockerCopyRequest, DockerCreateRequest,
    DockerExecOutput, DockerExecRequest, DockerLocalImageIdentity, DockerRemoveRequest,
    DockerRuntime, DockerStartRequest,
};
use crate::model::wire::execution_error::EvalExecutionError;
use crate::model::wire::plan::ProviderCapabilities;

/// Scripted delivered bytes and protected loss for an actual fake Agent command.
/// Command effects and authentic terminal generation still use the original model.
#[cfg(any(test, feature = "test-util"))]
#[derive(Debug, Default)]
pub struct FakeAgentOutput {
    /// Explicit delivered stdout, or the modeled command's stdout when absent.
    pub stdout: Option<Vec<u8>>,
    /// Explicit delivered stderr, or the modeled command's stderr when absent.
    pub stderr: Option<Vec<u8>>,
    /// Protected missing/undrained-tail observation, never inferred from bytes.
    pub loss: crate::model::wire::task::protocol::CommandOutputLoss,
    /// Signal after actual Started delivery/stdin EOF, then hold for exact Stop.
    pub hold_after_started: Option<tokio::sync::oneshot::Sender<()>>,
}

/// The base commit every fake workspace reports.
const FAKE_BASE_COMMIT: &str = "fa4efa4efa4efa4efa4efa4efa4efa4efa4efa4e";
/// The provisioned baseline tree every fake container reports.
const FAKE_BASE_TREE: &str = "7ee07ee07ee07ee07ee07ee07ee07ee07ee07ee0";
/// The fake patch format's header line.
const PATCH_HEADER: &str = "fake-patch v1\n";

// Exact valid-shell fixtures whose modeled effects are deliberately narrow.
pub(crate) const FRESH_SETUP_FIXTURE: &str = "count=0\nif [ -f /work/setup-count ]; then count=$(cat /work/setup-count); fi\nprintf '%s' \"$((count + 1))\" > /work/setup-count\n";
pub(crate) const FRESH_GRADER_WRITE: &str = "printf '%s' grader > /work/grader-only";

/// The provider operation a fault fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FakeOperation {
    /// A task base build returns a registry HTTP 429.
    ImageRateLimit,
    /// A task image build fails without a retryable registry classification.
    ImageBuild,
    /// Environment create: the trial's environment never opens.
    Create,
    /// Transient deletion transport failures; foreground close retries until exhausted.
    Delete,
    /// Exact cleanup authority is refused; foreground close must not retry.
    DeleteRefused,
    /// Structured capacity refusal with exact proof that no task was created.
    AdmissionCapacity,
    /// Definite permanent admission refusal without a created task.
    AdmissionRefused,
    /// Fresh-verifier create is throttled with exact proof that no task was created.
    VerifierAdmissionThrottle,
    /// The task was created but its create response is lost.
    AmbiguousCreate,
    /// An agent command: the container is lost (`SandboxLost`).
    AgentCommand,
    /// Installed CLI setup command exits nonzero.
    ProviderInstall,
    /// Installed CLI remains missing after the installer exits zero.
    ProviderMissing,
    /// CLI disappears between setup and provider invocation.
    ProviderCommandNotFound,
    /// The freeze: the frozen workspace is lost.
    Freeze,
    /// The verifier script permission utility exits unsuccessfully.
    VerifierScriptPermissions,
    /// The verifier script permission operation loses transport custody.
    VerifierScriptPermissionsTransport,
    /// The verifier run: a verifier infrastructure fault.
    Verifier,
    /// The verifier exits successfully without producing a reward file.
    VerifierNoReward,
    /// The verifier produces a valid empty reward-metrics object.
    VerifierEmptyReward,
    /// The verifier produces a malformed selected reward file.
    VerifierInvalidReward,
    /// The artifact stream ends without terminal status, fencing the runtime.
    ArtifactExport,
    /// The artifact collector exits nonzero normally without losing custody.
    ArtifactExportRefused,
}

/// One injected fault.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FakeFault {
    /// The task whose operations fail.
    pub task: String,
    /// The failing operation.
    pub op: FakeOperation,
    /// How many occurrences (from the first) fail.
    pub times: u32,
}

/// The fault script (also the CLI fake e2e's `AIPERF_EVAL_FAKE_CONTAINER_RUNTIME`
/// document).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FakeScript {
    /// Injected faults.
    #[serde(default)]
    pub faults: Vec<FakeFault>,
    /// Tasks whose agent commands block until [`FakeContainerState::release_blocked`].
    #[serde(default)]
    pub blocked_tasks: Vec<String>,
    /// Whether the environment probe passes (default true).
    #[serde(default = "default_healthy")]
    pub healthy: bool,
    /// The JSON file the image store persists in (none: in memory only).
    #[serde(default)]
    pub image_store: Option<PathBuf>,
    /// Task -> the uv version its image holds (absent: no uv).
    #[serde(default)]
    pub uv_versions: BTreeMap<String, String>,
    /// The free KiB the facts script reports (default 1 TiB).
    #[serde(default = "default_available_kib")]
    pub available_kib: u64,
    /// Numeric Retry-After exposed by fake registry 429s.
    #[serde(default)]
    pub registry_retry_after_seconds: Option<u64>,
    /// The daemon's `(os, architecture)` (default `linux`/`amd64`).
    #[serde(default)]
    pub platform: Option<(String, String)>,
    /// Whether the daemon fails to see trial material (colima's default
    /// shares against a TMPDIR outside the home directory).
    #[serde(default)]
    pub invisible_material: bool,
}

fn default_healthy() -> bool {
    true
}

fn default_available_kib() -> u64 {
    1 << 30
}

impl Default for FakeScript {
    /// No faults, nothing blocked, a healthy environment (a derived
    /// `Default` would make the probe fail).
    fn default() -> Self {
        Self {
            faults: Vec::new(),
            blocked_tasks: Vec::new(),
            healthy: default_healthy(),
            image_store: None,
            uv_versions: BTreeMap::new(),
            available_kib: default_available_kib(),
            registry_retry_after_seconds: None,
            platform: None,
            invisible_material: false,
        }
    }
}

#[derive(Default)]
struct FakeContainer {
    task: String,
    network: String,
    files: BTreeMap<String, String>,
    binary_files: BTreeMap<String, Vec<u8>>,
    artifact_links: BTreeMap<String, Vec<u8>>,
    #[cfg(test)]
    expected_artifact_links: Option<BTreeMap<String, Vec<u8>>>,
    artifact_directories: std::collections::BTreeSet<String>,
    native_metadata: BTreeMap<String, crate::model::wire::task::protocol::PrivateArchiveMember>,
    base: BTreeMap<String, String>,
    #[cfg(unix)]
    image_files: BTreeMap<String, String>,
    #[cfg(unix)]
    git_replay: BTreeMap<String, git_replay::GitReplay>,
    #[cfg(unix)]
    git_modes: BTreeMap<String, u32>,
    staged_patch: Option<Vec<u8>>,
    /// The dispatcher's staged command payloads, keyed
    /// by their exact staged destination — the fixed path for a sequential
    /// manual caller, or the invocation's own `-{seq}` path when concurrent
    /// calls share the container — kept strictly separate from the verify
    /// leg's `staged_patch`.
    command_payloads: BTreeMap<String, Vec<u8>>,
    frozen_patch: Option<Vec<u8>>,
    // Exact streamed replay DATA on this physical container, never UTF-8 or a grade.
    fresh_baseline_pack: Option<Arc<std::fs::File>>,
    expected: Option<BTreeMap<String, Option<String>>>,
    reward: Option<Vec<u8>>,
    solution: Option<String>,
}

/// The image store: image ID -> (task, base files), and tags.
#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ImageStore {
    images: BTreeMap<String, (String, BTreeMap<String, String>)>,
    tags: BTreeMap<String, String>,
    #[serde(default)]
    workdirs: BTreeMap<String, String>,
}

#[cfg(any(test, feature = "test-util"))]
struct ScriptedAgentProtocol {
    argv: Vec<String>,
    stdout: Vec<u8>,
    stdin: Vec<u8>,
    starts: usize,
    stops: usize,
}

#[cfg(any(test, feature = "test-util"))]
struct HarnessResultPause {
    task: String,
    argv: Vec<String>,
    ready: tokio::sync::oneshot::Sender<()>,
    release: tokio::sync::oneshot::Receiver<()>,
}

#[cfg(any(test, feature = "test-util"))]
struct FreshPackPause {
    task: String,
    ready: tokio::sync::oneshot::Sender<()>,
    release: tokio::sync::oneshot::Receiver<()>,
}

#[derive(Default)]
struct Inner {
    script: FakeScript,
    #[cfg(any(test, feature = "test-util"))]
    private_root_files: BTreeMap<String, BTreeMap<String, Vec<u8>>>,
    #[cfg(any(test, feature = "test-util"))]
    private_archive_payloads: Vec<Vec<u8>>,
    #[cfg(any(test, feature = "test-util"))]
    refused_private_root_retirements: std::collections::BTreeSet<String>,
    #[cfg(any(test, feature = "test-util"))]
    agent_output: BTreeMap<String, std::collections::VecDeque<FakeAgentOutput>>,
    #[cfg(any(test, feature = "test-util"))]
    agent_protocol: Option<ScriptedAgentProtocol>,
    #[cfg(any(test, feature = "test-util"))]
    agent_protocol_terminal_delay_ns: i64,
    #[cfg(any(test, feature = "test-util"))]
    scripted_image_builds: Option<std::collections::VecDeque<(String, String)>>,
    #[cfg(any(test, feature = "test-util"))]
    image_build_requests: Vec<Vec<String>>,
    store: ImageStore,
    containers: BTreeMap<String, FakeContainer>,
    /// Per-resource recreate count: a followed container recreate moves the
    /// generation the mechanism reports (Harbor re-resolution parity).
    recreations: BTreeMap<String, u64>,
    occurrences: BTreeMap<(String, FakeOperation), u32>,
    log: Vec<String>,
    #[cfg(any(test, feature = "test-util"))]
    executions: Vec<(
        crate::model::wire::task::runtime::TrialExecutionContext,
        crate::model::wire::task::runtime::TaskRole,
    )>,
    is_released: bool,
    #[cfg(any(test, feature = "test-util"))]
    blocked_verifier: Option<tokio::sync::oneshot::Sender<()>>,
    #[cfg(any(test, feature = "test-util"))]
    blocked_agent: Option<(String, tokio::sync::oneshot::Sender<()>)>,
    #[cfg(any(test, feature = "test-util"))]
    held_harness_result: Option<HarnessResultPause>,
    #[cfg(any(test, feature = "test-util"))]
    held_fresh_pack: Option<FreshPackPause>,
    /// Armed verifier-throttle milestone gate: the next throttled
    /// verifier-role create parks until the test releases it.
    #[cfg(any(test, feature = "test-util"))]
    parked_throttle: Option<VerifierThrottleParkState>,
    #[cfg(any(test, feature = "test-util"))]
    held_inspection: Option<(
        tokio::sync::oneshot::Sender<()>,
        tokio::sync::oneshot::Receiver<()>,
    )>,
    #[cfg(any(test, feature = "test-util"))]
    image_build_gate: Option<Arc<ImageBuildGate>>,
    #[cfg(any(test, feature = "test-util"))]
    storage_readings: std::collections::VecDeque<u64>,
    #[cfg(any(test, feature = "test-util"))]
    storage_probe: Option<(String, String, String)>,
    /// Image ID -> the `(os, architecture)` its inspection reports (default
    /// linux/amd64).
    #[cfg(any(test, feature = "test-util"))]
    image_platforms: BTreeMap<String, (String, String)>,
    seeded_sizes: BTreeMap<String, u64>,
    #[cfg(test)]
    setup_advance_ns: i64,
    #[cfg(test)]
    setup_elapsed_ns: i64,
    #[cfg(test)]
    create_advance_ns: i64,
    #[cfg(test)]
    agent_stdout: Option<Vec<u8>>,
    #[cfg(test)]
    verifier_echo_artifact: Option<String>,
    #[cfg(test)]
    artifact_link_fixtures: BTreeMap<String, BTreeMap<String, Vec<u8>>>,
    #[cfg(test)]
    verifier_link_expectations: BTreeMap<String, BTreeMap<String, Vec<u8>>>,
}

/// The fake half of [`VerifierThrottlePark`]: the fake signals when the
/// throttled verifier-role create has parked, then awaits the release.
#[cfg(any(test, feature = "test-util"))]
type VerifierThrottleParkState = (
    tokio::sync::oneshot::Sender<()>,
    tokio::sync::oneshot::Receiver<()>,
);

/// A parked verifier-admission throttle milestone: the fake's next throttled
/// verifier-role create reports its park through [`Self::wait_parked`] and
/// holds the create open until the returned [`VerifierThrottleRelease`] is
/// released (or dropped). This is the deterministic point at which a driver
/// can hold the create in flight past the admission deadline, so the
/// exhaustion that follows is production's own create-cancellation decision
/// (an in-flight create at the open deadline is `Uncertain`, downgraded to
/// the bounded transport cause by exact cleanup), never a fake grade or a
/// wall-clock race against the custody intent sync.
#[cfg(any(test, feature = "test-util"))]
pub struct VerifierThrottlePark {
    parked: tokio::sync::oneshot::Receiver<()>,
    release: tokio::sync::oneshot::Sender<()>,
}

/// The release half of a [`VerifierThrottlePark`].
#[cfg(any(test, feature = "test-util"))]
pub struct VerifierThrottleRelease(tokio::sync::oneshot::Sender<()>);

#[cfg(any(test, feature = "test-util"))]
impl VerifierThrottlePark {
    /// Resolves once the throttled verifier create has parked inside its
    /// admission window, yielding the release half.
    pub async fn wait_parked(self) -> VerifierThrottleRelease {
        let _ = self.parked.await;
        VerifierThrottleRelease(self.release)
    }
}

#[cfg(any(test, feature = "test-util"))]
impl VerifierThrottleRelease {
    /// Lets the parked create return its throttle verdict.
    pub fn release(self) {
        let _ = self.0.send(());
    }
}

#[cfg(any(test, feature = "test-util"))]
struct ImageBuildGate {
    expected: usize,
    arrived: Mutex<usize>,
    ready: Condvar,
}

#[cfg(any(test, feature = "test-util"))]
impl ImageBuildGate {
    fn wait(&self) -> Result<(), EvalExecutionError> {
        let mut arrived = self.arrived.lock().unwrap();
        *arrived += 1;
        self.ready.notify_all();
        let (arrived, _) = self
            .ready
            .wait_timeout_while(arrived, Duration::from_secs(2), |arrived| {
                *arrived < self.expected
            })
            .unwrap();
        if *arrived < self.expected {
            return Err(process_failure("image workers did not run concurrently"));
        }
        Ok(())
    }
}

/// The fake provider's state, shared by every worker thread's
/// [`FakeContainerRuntime`] and by the test that drives it.
pub struct FakeContainerState {
    inner: Mutex<Inner>,
    released: Condvar,
}

impl FakeContainerState {
    /// Arm the next `times` matching operations without resetting occurrence counts
    /// or weakening faults already configured by the original script.
    ///
    /// # Panics
    /// If the requested occurrence threshold exceeds the existing counter range.
    #[cfg(any(test, feature = "test-util"))]
    pub fn arm_fault(&self, mut fault: FakeFault) {
        if fault.times == 0 {
            return;
        }
        let mut inner = self.lock();
        let occurrence = inner
            .occurrences
            .get(&(fault.task.clone(), fault.op))
            .copied()
            .unwrap_or(0);
        fault.times = occurrence
            .checked_add(fault.times)
            .expect("armed fake fault exceeds occurrence counter range");
        inner.script.faults.push(fault);
    }

    /// The single cfg-sensitive admission predicate shared with mechanism facts.
    pub(crate) fn supports_agent_protocol(&self) -> bool {
        #[cfg(any(test, feature = "test-util"))]
        {
            self.lock().agent_protocol.is_some()
        }
        #[cfg(not(any(test, feature = "test-util")))]
        {
            false
        }
    }

    /// Record one container recreate for a task: the mechanism re-resolves
    /// the moved generation on the next inspection (Harbor recreate-following
    /// parity). The container's files persist (the workspace is the mount).
    #[cfg(any(test, feature = "test-util"))]
    pub fn recreate_task(&self, task: &str) {
        let mut inner = self.lock();
        let resource = inner
            .containers
            .iter()
            .find(|(_, container)| container.task == task)
            .map(|(resource, _)| resource.clone())
            .expect("container for task");
        *inner.recreations.entry(resource).or_insert(0) += 1;
    }

    /// Enables exactly one test-only Agent protocol command over this modeled filesystem.
    /// Production fake scripts and real provider capability defaults are unchanged.
    ///
    /// # Panics
    /// If a transcript is already configured or its output exceeds the protocol retention bound.
    #[cfg(any(test, feature = "test-util"))]
    pub fn set_agent_protocol_transcript(&self, argv: Vec<String>, stdout: Vec<u8>) {
        assert!(!argv.is_empty());
        assert!(stdout.len() <= 512 * 1024);
        let previous = self.lock().agent_protocol.replace(ScriptedAgentProtocol {
            argv,
            stdout,
            stdin: Vec::new(),
            starts: 0,
            stops: 0,
        });
        assert!(
            previous.is_none(),
            "an Agent protocol transcript is already configured"
        );
    }

    /// Registers `(expected build tag, seeded immutable image ID)` pairs in order.
    /// Refuses empty/repeated registration and missing or malformed observations.
    /// This does not execute a Dockerfile or qualify the Agent protocol. Every
    /// output retains its original tag, image files and explicit image workdir.
    #[cfg(any(test, feature = "test-util"))]
    pub fn set_image_build_outputs(
        &self,
        outputs: Vec<(String, String)>,
    ) -> Result<(), EvalExecutionError> {
        let mut inner = self.lock();
        if inner.scripted_image_builds.is_some()
            || outputs.is_empty()
            || outputs.iter().any(|(tag, id)| {
                tag.is_empty()
                    || tag.contains('\0')
                    || !crate::model::wire::image::is_sha256_digest(id)
                    || !inner.store.images.contains_key(id)
                    || inner.store.workdirs.get(id).is_none_or(|directory| {
                        !directory.starts_with('/') || directory.contains('\0')
                    })
            })
        {
            return Err(process_failure(
                "invalid or repeated scripted image build registration",
            ));
        }
        inner.scripted_image_builds = Some(outputs.into());
        Ok(())
    }

    /// Delay the terminal response after RequestTrialTerminal, on the injected
    /// clock. The first stdout line must be Ready; remaining lines are held.
    #[cfg(any(test, feature = "test-util"))]
    pub fn set_agent_protocol_terminal_delay_ns(&self, delay_ns: i64) {
        assert!(delay_ns >= 0);
        self.lock().agent_protocol_terminal_delay_ns = delay_ns;
    }

    /// Actual public build arguments observed under explicit scripted registration.
    #[cfg(any(test, feature = "test-util"))]
    pub fn image_build_requests(&self) -> Vec<Vec<String>> {
        self.lock().image_build_requests.clone()
    }

    /// Returns scripted Agent starts, exact Stops and retained input bytes.
    #[cfg(any(test, feature = "test-util"))]
    pub fn agent_protocol_observations(&self) -> (usize, usize, Vec<u8>) {
        let inner = self.lock();
        inner.agent_protocol.as_ref().map_or_else(
            || (0, 0, Vec::new()),
            |protocol| (protocol.starts, protocol.stops, protocol.stdin.clone()),
        )
    }

    /// Parks the next verifier-role create that fires
    /// [`FakeOperation::VerifierAdmissionThrottle`] until the returned gate is
    /// released: an explicit exhaustion milestone. The fault occurrence is
    /// still consumed and the fake still computes the throttle verdict — only
    /// its timing is held, so a driver can let the open's admission budget
    /// expire underneath it. A create held in flight past that deadline is
    /// cancelled by the open before the verdict is delivered, so the
    /// exhaustion surfaces as the cancelled-create cause, not
    /// `CreateThrottled`.
    ///
    /// # Panics
    ///
    /// When another verifier throttle gate is already armed.
    #[cfg(any(test, feature = "test-util"))]
    pub fn park_next_verifier_throttle(&self) -> VerifierThrottlePark {
        let (parked, wait_parked) = tokio::sync::oneshot::channel();
        let (release, wait_release) = tokio::sync::oneshot::channel();
        let previous = self.lock().parked_throttle.replace((parked, wait_release));
        assert!(
            previous.is_none(),
            "a verifier throttle gate is already armed"
        );
        VerifierThrottlePark {
            parked: wait_parked,
            release,
        }
    }

    /// Block the next verifier until its command receives Stop.
    ///
    /// # Panics
    ///
    /// When another verifier gate is already armed.
    #[cfg(any(test, feature = "test-util"))]
    pub fn block_next_verifier(&self) -> tokio::sync::oneshot::Receiver<()> {
        let (started, observed) = tokio::sync::oneshot::channel();
        let previous = self.lock().blocked_verifier.replace(started);
        assert!(previous.is_none(), "a verifier gate is already armed");
        observed
    }

    /// Park the selected task's next ordinary Agent command until actual Stop.
    /// Notification follows its protected Started frame and stdin boundary,
    /// not an execution log or an injected outcome. Protocol transcripts are separate.
    ///
    /// # Panics
    ///
    /// When another Agent gate is already armed.
    #[cfg(any(test, feature = "test-util"))]
    pub fn block_next_agent(&self, task: &str) -> tokio::sync::oneshot::Receiver<()> {
        let (started, observed) = tokio::sync::oneshot::channel();
        let previous = self.lock().blocked_agent.replace((task.into(), started));
        assert!(previous.is_none(), "an Agent gate is already armed");
        observed
    }

    /// Pause an exact task/argv Harness result after real Started, stdin and
    /// effect execution, before its original output/exit frames are delivered.
    /// The receipt grants no settlement or grading authority.
    ///
    /// # Panics
    ///
    /// When another Harness result pause is already armed.
    #[cfg(any(test, feature = "test-util"))]
    pub fn pause_next_harness_result(
        &self,
        task: &str,
        argv: Vec<String>,
    ) -> (
        tokio::sync::oneshot::Receiver<()>,
        tokio::sync::oneshot::Sender<()>,
    ) {
        let (ready, observed) = tokio::sync::oneshot::channel();
        let (release, held) = tokio::sync::oneshot::channel();
        let previous = self.lock().held_harness_result.replace(HarnessResultPause {
            task: task.into(),
            argv,
            ready,
            release: held,
        });
        assert!(
            previous.is_none(),
            "a Harness result pause is already armed"
        );
        (observed, release)
    }

    /// Hold the next selected resource's replay install after actual first-frame
    /// retention, before digest promotion/ACK. Dropping transport aborts the helper.
    ///
    /// # Panics
    ///
    /// When another replay-install pause is already armed.
    #[cfg(any(test, feature = "test-util"))]
    pub fn pause_next_fresh_pack(
        &self,
        task: &str,
    ) -> (
        tokio::sync::oneshot::Receiver<()>,
        tokio::sync::oneshot::Sender<()>,
    ) {
        let (ready, observed) = tokio::sync::oneshot::channel();
        let (release, held) = tokio::sync::oneshot::channel();
        let previous = self.lock().held_fresh_pack.replace(FreshPackPause {
            task: task.into(),
            ready,
            release: held,
        });
        assert!(
            previous.is_none(),
            "a replay install pause is already armed"
        );
        (observed, release)
    }

    /// Hold the next real provider identity inspection until explicitly released.
    /// The caller arms this after the last model request to observe post-Session custody.
    ///
    /// # Panics
    ///
    /// When another inspection gate is already armed.
    #[cfg(any(test, feature = "test-util"))]
    pub fn hold_next_inspection(
        &self,
    ) -> (
        tokio::sync::oneshot::Receiver<()>,
        tokio::sync::oneshot::Sender<()>,
    ) {
        let (entered, observed) = tokio::sync::oneshot::channel();
        let (release, held) = tokio::sync::oneshot::channel();
        let previous = self.lock().held_inspection.replace((entered, held));
        assert!(previous.is_none(), "an inspection gate is already armed");
        (observed, release)
    }

    /// Build a worker-local scripted effect mechanism under the real TaskRuntime.
    pub fn task_mechanism(
        self: &Arc<Self>,
        _worker_id: &str,
        clock: std::rc::Rc<dyn aiperf_core::clock::Clock>,
    ) -> std::rc::Rc<dyn crate::execution::task_runtime::TaskMechanism> {
        std::rc::Rc::new(task_mechanism::FakeTaskMechanism {
            state: self.clone(),
            clock,
        })
    }

    /// A fresh state running `script`, with the images
    /// [`FakeScript::image_store`] already holds.
    ///
    /// # Panics
    ///
    /// When the image store exists but does not decode: the fake (a test
    /// provider) refuses to run over a corrupt store.
    pub fn new(script: FakeScript) -> Arc<Self> {
        let store = script
            .image_store
            .as_ref()
            .and_then(|path| std::fs::read(path).ok())
            .map(|bytes| {
                serde_json::from_slice(&bytes).expect("the fake image store does not decode")
            })
            .unwrap_or_default();
        Arc::new(Self {
            inner: Mutex::new(Inner {
                script,
                store,
                ..Inner::default()
            }),
            released: Condvar::new(),
        })
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    #[cfg(test)]
    pub(crate) fn set_agent_stdout(&self, stdout: Vec<u8>) {
        self.lock().agent_stdout = Some(stdout);
    }

    #[cfg(test)]
    pub(crate) fn echo_verifier_artifact(&self, path: String) {
        self.lock().verifier_echo_artifact = Some(path);
    }

    /// Seed links only in agent containers and require their exact restored
    /// view in verifier containers; the verifier never starts with these links.
    #[cfg(test)]
    pub(crate) fn set_artifact_link_fixture(
        &self,
        agent_task: &str,
        verifier_task: &str,
        links: BTreeMap<String, Vec<u8>>,
    ) {
        let mut inner = self.lock();
        inner
            .artifact_link_fixtures
            .insert(agent_task.into(), links.clone());
        inner
            .verifier_link_expectations
            .insert(verifier_task.into(), links);
    }

    /// Requires this many real image build calls to overlap (bounded test gate).
    #[cfg(any(test, feature = "test-util"))]
    pub fn require_concurrent_image_builds(&self, expected: usize) {
        self.lock().image_build_gate = Some(Arc::new(ImageBuildGate {
            expected,
            arrived: Mutex::new(0),
            ready: Condvar::new(),
        }));
    }

    #[cfg(test)]
    pub(crate) fn advance_setup_by(&self, duration: Duration) {
        self.lock().setup_advance_ns = i64::try_from(duration.as_nanos()).unwrap();
    }

    #[cfg(test)]
    pub(crate) fn advance_create_by(&self, duration: Duration) {
        self.lock().create_advance_ns = i64::try_from(duration.as_nanos()).unwrap();
    }

    #[cfg(test)]
    pub(crate) fn setup_elapsed_ns(&self) -> i64 {
        self.lock().setup_elapsed_ns
    }

    /// Overrides daemon architecture for image preflight tests.
    #[cfg(any(test, feature = "test-util"))]
    pub fn set_image_platform(&self, os: &str, architecture: &str) {
        self.lock().script.platform = Some((os.into(), architecture.into()));
    }

    /// Models docker info's uname architecture versus the helper's OCI architecture.
    #[cfg(any(test, feature = "test-util"))]
    pub fn set_storage_probe(&self, daemon_arch: &str, helper_arch: &str, driver: &str) {
        self.lock().storage_probe = Some((daemon_arch.into(), helper_arch.into(), driver.into()));
    }

    /// Supplies daemon free-byte observations in probe order.
    #[cfg(any(test, feature = "test-util"))]
    pub fn set_storage_readings(&self, bytes: &[u64]) {
        self.lock().storage_readings = bytes.iter().copied().collect();
    }

    /// Seeds a daemon-resident image with an inspected logical size, as if it
    /// were pulled before preparation started (a base that needs no new
    /// allocation).
    #[cfg(any(test, feature = "test-util"))]
    pub fn seed_resident_image(&self, id: &str, size_bytes: u64) {
        let mut inner = self.lock();
        inner
            .store
            .images
            .insert(id.to_owned(), ("base".into(), Default::default()));
        inner.seeded_sizes.insert(id.to_owned(), size_bytes);
        inner.persist();
    }

    /// [`Self::seed_resident_image`] for an image whose inspection reports
    /// `os/architecture`, such as an image override built for another
    /// platform.
    #[cfg(any(test, feature = "test-util"))]
    pub fn seed_resident_image_on(&self, id: &str, size_bytes: u64, os: &str, architecture: &str) {
        self.seed_resident_image(id, size_bytes);
        self.lock()
            .image_platforms
            .insert(id.to_owned(), (os.into(), architecture.into()));
    }

    /// Removes only one fake image to model a pruned cache entry.
    #[cfg(any(test, feature = "test-util"))]
    pub fn remove_image(&self, id: &str) {
        let mut inner = self.lock();
        inner.store.images.remove(id);
        inner.store.tags.retain(|_, image_id| image_id != id);
    }

    /// Releases every blocked agent command.
    pub fn release_blocked(&self) {
        self.lock().is_released = true;
        self.released.notify_all();
    }

    /// Sets the environment probe's verdict.
    pub fn set_healthy(&self, healthy: bool) {
        self.lock().script.healthy = healthy;
    }

    /// The environment probe's verdict.
    pub fn is_healthy(&self) -> bool {
        self.lock().script.healthy
    }

    /// The operation log: `create:<task>:<network>`, `agent:<task>`, `freeze:<task>`,
    /// `verify:<task>`, each in provider order.
    pub fn log(&self) -> Vec<String> {
        self.lock().log.clone()
    }

    /// Exact caller execution contexts observed at task admission, before any
    /// random physical identity is created (sibling-crate regression fixture).
    #[cfg(any(test, feature = "test-util"))]
    pub fn execution_identities(
        &self,
    ) -> Vec<(
        crate::model::wire::task::runtime::TrialExecutionContext,
        crate::model::wire::task::runtime::TaskRole,
    )> {
        self.lock().executions.clone()
    }

    /// Read-only actual modeled file observation, never runtime authority.
    #[cfg(all(test, unix))]
    pub(crate) fn file_contents(&self, resource: &str, path: &str) -> Option<String> {
        self.lock()
            .containers
            .get(resource)?
            .files
            .get(path)
            .cloned()
    }

    /// Actual held binary replay bytes on the named fake resource, DATA only.
    #[cfg(all(test, unix))]
    pub(crate) fn fresh_baseline_pack(&self, resource: &str) -> Option<Arc<std::fs::File>> {
        self.lock()
            .containers
            .get(resource)?
            .fresh_baseline_pack
            .clone()
    }

    /// Live (created, not removed) containers.
    pub fn live_containers(&self) -> usize {
        self.lock().containers.len()
    }

    /// A provider handle for one worker.
    pub fn runtime(self: &Arc<Self>) -> FakeContainerRuntime {
        FakeContainerRuntime(self.clone())
    }
}

impl Inner {
    /// Writes the image store to [`FakeScript::image_store`], when set.
    ///
    /// # Panics
    ///
    /// When the store cannot be written: a later process would silently
    /// miss an image.
    fn persist(&self) {
        if let Some(path) = &self.script.image_store {
            let bytes = serde_json::to_vec(&self.store).expect("the image store serializes");
            std::fs::write(path, bytes).expect("the fake image store is writable");
        }
    }

    /// Counts one occurrence of `op` for `task` and reports whether a fault
    /// fails it.
    fn faulted(&mut self, task: &str, op: FakeOperation) -> bool {
        let count = self.occurrences.entry((task.to_owned(), op)).or_insert(0);
        *count += 1;
        let occurrence = *count;
        self.script
            .faults
            .iter()
            .any(|fault| fault.task == task && fault.op == op && occurrence <= fault.times)
    }

    fn container(&mut self, name: &str) -> Result<&mut FakeContainer, EvalExecutionError> {
        self.containers
            .get_mut(name)
            .ok_or_else(|| EvalExecutionError::ProcessFailure(format!("fake: no container {name}")))
    }
}

/// Whether the fake verifier's expected file contents hold. Every key
/// resolving to an expected path — its verbatim spelling plus every alias
/// the workdir normalization maps there — is answered by provenance, never
/// by spelling: state that is fresh (absent from the baseline image or
/// changed since it) is the write's own evidence and must all match the
/// expectation; only when nothing is fresh does the image's unchanged
/// state answer, and then every spelling must agree. No resolution at all
/// holds only when the expectation declares the path absent.
fn expectation_matches(
    files: &BTreeMap<String, String>,
    base: &BTreeMap<String, String>,
    expected: &BTreeMap<String, Option<String>>,
    workdir: &str,
) -> bool {
    let normalized = |path: &str| {
        artifact_collect::absolute(workdir, path)
            .map(|absolute| absolute.to_string_lossy().into_owned())
    };
    expected.iter().all(|(path, content)| {
        let expected_key = normalized(path);
        let mut any = false;
        let mut any_fresh = false;
        let mut fresh_agrees = true;
        let mut all_agree = true;
        for (state_path, state_content) in files {
            let is_alias = *state_path == *path
                || (expected_key.is_some()
                    && normalized(state_path).is_some()
                    && normalized(state_path) == expected_key);
            if !is_alias {
                continue;
            }
            any = true;
            let matches_content = Some(state_content) == content.as_ref();
            all_agree &= matches_content;
            // Fresh = absent from the baseline or changed since it; a
            // baseline file the agent removed simply never aliases.
            if base.get(state_path) != Some(state_content) {
                any_fresh = true;
                fresh_agrees &= matches_content;
            }
        }
        if !any {
            return content.is_none();
        }
        if any_fresh { fresh_agrees } else { all_agree }
    })
}

/// One worker's handle on the shared fake provider.
pub struct FakeContainerRuntime(Arc<FakeContainerState>);

fn process_failure(reason: &str) -> EvalExecutionError {
    EvalExecutionError::ProcessFailure(format!("fake provider fault: {reason}"))
}

fn tar_one(name: &str, content: &[u8]) -> Box<dyn Read> {
    let mut builder = tar::Builder::new(Vec::new());
    let mut header = tar::Header::new_gnu();
    header.set_size(content.len() as u64);
    header.set_mode(0o600);
    header.set_cksum();
    // Appending to an in-memory builder cannot fail for a valid name.
    let _ = builder.append_data(&mut header, name, content);
    Box::new(std::io::Cursor::new(
        builder.into_inner().unwrap_or_default(),
    ))
}

/// The fake patch of `files` against `base`: one `<path>\t<hex>` row per
/// changed or added file, sorted; deletions are not modeled.
fn fake_patch(base: &BTreeMap<String, String>, files: &BTreeMap<String, String>) -> Vec<u8> {
    let rows: Vec<String> = files
        .iter()
        .filter(|(path, content)| base.get(*path) != Some(content))
        .map(|(path, content)| format!("{path}\t{}\n", hex(content.as_bytes())))
        .collect();
    if rows.is_empty() {
        return Vec::new();
    }
    let mut patch = PATCH_HEADER.as_bytes().to_vec();
    for row in rows {
        patch.extend_from_slice(row.as_bytes());
    }
    patch
}

fn apply_fake_patch(patch: &[u8], files: &mut BTreeMap<String, String>) -> bool {
    let Ok(text) = std::str::from_utf8(patch) else {
        return false;
    };
    let Some(body) = text.strip_prefix(PATCH_HEADER) else {
        return false;
    };
    for row in body.lines() {
        let Some((path, content)) = row.split_once('\t') else {
            return false;
        };
        let Some(content) = unhex(content) else {
            return false;
        };
        files.insert(path.to_owned(), content);
    }
    true
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn unhex(text: &str) -> Option<String> {
    if !text.len().is_multiple_of(2) {
        return None;
    }
    let bytes: Option<Vec<u8>> = (0..text.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&text[at..at + 2], 16).ok())
        .collect();
    String::from_utf8(bytes?).ok()
}

/// The build context of a `docker build` argv (its last argument).
fn build_context(request: &DockerBuildRequest) -> Option<&str> {
    request.public_arguments().last().map(String::as_str)
}

fn argument_after<'a>(arguments: &'a [String], flag: &str) -> Option<&'a str> {
    arguments
        .windows(2)
        .find(|pair| pair[0] == flag)
        .map(|pair| pair[1].as_str())
}

impl DockerRuntime for FakeContainerRuntime {
    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities::none()
    }

    fn build_platform(&self) -> Result<(String, String), EvalExecutionError> {
        Ok(self
            .0
            .lock()
            .script
            .platform
            .clone()
            .unwrap_or_else(|| ("linux".to_owned(), "amd64".to_owned())))
    }

    fn material_visibility(&self, _: Duration) -> Result<(), EvalExecutionError> {
        let mut inner = self.0.lock();
        inner.log.push("material_visibility".into());
        if inner.script.invisible_material {
            // What a daemon without the share reports for the probe's bind.
            return Err(crate::docker::runtime::classify_invisible_bind_source(
                process_failure(
                    "Error response from daemon: invalid mount config for type \"bind\": \
                         bind source path does not exist: /private/var/folders/fake/aiperf-material-probe",
                ),
            ));
        }
        Ok(())
    }

    fn image_storage(
        &self,
        _: Duration,
        _: bool,
    ) -> Result<crate::execution::contracts::execution::DockerImageStorage, EvalExecutionError>
    {
        let mut inner = self.0.lock();
        inner.log.push("image_storage".into());
        let available_bytes = inner.script.available_kib.saturating_mul(1024);
        #[cfg(any(test, feature = "test-util"))]
        let available_bytes = inner
            .storage_readings
            .pop_front()
            .unwrap_or(available_bytes);
        let probe = (
            "amd64".to_owned(),
            "amd64".to_owned(),
            "overlay2".to_owned(),
        );
        #[cfg(any(test, feature = "test-util"))]
        let probe = inner.storage_probe.clone().unwrap_or(probe);
        if !crate::execution::contracts::execution::DockerImageStorage::probe_platform_matches(
            "linux", &probe.0, "linux", &probe.1,
        ) {
            return Err(EvalExecutionError::UnsupportedEnforcement(
                "fake storage helper platform",
            ));
        }
        Ok(crate::execution::contracts::execution::DockerImageStorage {
            data_root: "/fake/docker".into(),
            server_version: "fake".into(),
            measurement_warning:
                crate::execution::contracts::execution::DockerImageStorage::measurement_warning(
                    &probe.2,
                ),
            driver: probe.2,
            available_bytes,
            probe_image: "fake:storage".into(),
            helper_pulled: false,
        })
    }

    fn image_repo_digests(&self, _: &str, _: Duration) -> Result<Vec<String>, EvalExecutionError> {
        Ok(vec![format!("fake@sha256:{}", "d".repeat(64))])
    }

    fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        Err(process_failure(
            "the fake builds only through build_image_id",
        ))
    }

    fn build_image_id(&self, request: &DockerBuildRequest) -> Result<String, EvalExecutionError> {
        let context = build_context(request).ok_or_else(|| process_failure("build context"))?;
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Image {
            task: String,
            #[serde(default)]
            files: BTreeMap<String, String>,
            #[serde(default)]
            workdir: Option<String>,
        }
        #[cfg(any(test, feature = "test-util"))]
        let scripted = {
            let mut inner = self.0.lock();
            if let Some(outputs) = &inner.scripted_image_builds {
                let next = outputs.front().cloned();
                inner
                    .image_build_requests
                    .push(request.public_arguments().to_vec());
                let (expected, id) = next
                    .ok_or_else(|| process_failure("scripted image build outputs are exhausted"))?;
                if argument_after(request.public_arguments(), "--tag") != Some(expected.as_str())
                    || !Path::new(context).is_dir()
                {
                    return Err(process_failure(
                        "scripted image build request differs from its registration",
                    ));
                }
                let (task, files) =
                    inner.store.images.get(&id).ok_or_else(|| {
                        process_failure("scripted image build output is unavailable")
                    })?;
                let workdir = inner.store.workdirs.get(&id).ok_or_else(|| {
                    process_failure("scripted image build workdir is unavailable")
                })?;
                Some((
                    Image {
                        task: task.clone(),
                        files: files.clone(),
                        workdir: Some(workdir.clone()),
                    },
                    id,
                ))
            } else {
                None
            }
        };
        #[cfg(not(any(test, feature = "test-util")))]
        let scripted: Option<(Image, String)> = None;
        #[cfg(any(test, feature = "test-util"))]
        let is_scripted = scripted.is_some();
        let (image, id) = if let Some(selected) = scripted {
            selected
        } else {
            let bytes = std::fs::read(Path::new(context).join("fake-image.json"))
                .map_err(|_| process_failure("environment/fake-image.json is missing"))?;
            let image: Image = serde_json::from_slice(&bytes)
                .map_err(|_| process_failure("environment/fake-image.json is malformed"))?;
            let id = format!("sha256:{:x}", Sha256::digest(&bytes));
            (image, id)
        };
        {
            let mut inner = self.0.lock();
            inner.log.push(format!("image_build:{}", image.task));
            if inner.faulted(&image.task, FakeOperation::ImageRateLimit) {
                return Err(EvalExecutionError::RegistryRateLimited {
                    retry_after_seconds: inner.script.registry_retry_after_seconds,
                });
            }
            if inner.faulted(&image.task, FakeOperation::ImageBuild) {
                return Err(process_failure("injected image build failure"));
            }
        }
        #[cfg(any(test, feature = "test-util"))]
        {
            let gate = self.0.lock().image_build_gate.clone();
            if let Some(gate) = gate {
                gate.wait()?;
            }
        }
        let tag = argument_after(request.public_arguments(), "--tag")
            .ok_or_else(|| process_failure("build tag"))?
            .to_owned();
        let mut inner = self.0.lock();
        #[cfg(any(test, feature = "test-util"))]
        if is_scripted
            && (inner
                .scripted_image_builds
                .as_ref()
                .and_then(|outputs| outputs.front())
                .is_none_or(|(expected, output)| expected != &tag || output != &id)
                || inner
                    .store
                    .images
                    .get(&id)
                    .is_none_or(|(task, files)| task != &image.task || files != &image.files)
                || inner.store.workdirs.get(&id) != image.workdir.as_ref())
        {
            return Err(process_failure(
                "scripted image build output changed before publication",
            ));
        }
        inner
            .store
            .images
            .insert(id.clone(), (image.task, image.files));
        inner.store.tags.insert(tag, id.clone());
        inner.store.workdirs.insert(
            id.clone(),
            image.workdir.unwrap_or_else(|| "/testbed".to_owned()),
        );
        inner.persist();
        #[cfg(any(test, feature = "test-util"))]
        if is_scripted {
            inner
                .scripted_image_builds
                .as_mut()
                .and_then(|outputs| outputs.pop_front())
                .ok_or_else(|| process_failure("scripted image build registration changed"))?;
        }
        Ok(id)
    }

    fn lookup_local_image(
        &self,
        image: &str,
        deadline: Duration,
    ) -> Result<Option<DockerLocalImageIdentity>, EvalExecutionError> {
        let inner = self.0.lock();
        let present =
            inner.store.tags.contains_key(image) || inner.store.images.contains_key(image);
        drop(inner);
        if present {
            self.inspect_local_image(image, deadline).map(Some)
        } else {
            Ok(None)
        }
    }

    fn inspect_local_image(
        &self,
        tag: &str,
        _: Duration,
    ) -> Result<DockerLocalImageIdentity, EvalExecutionError> {
        let inner = self.0.lock();
        let id = inner
            .store
            .tags
            .get(tag)
            .cloned()
            .or_else(|| inner.store.images.contains_key(tag).then(|| tag.to_owned()))
            .ok_or_else(|| process_failure("no such image"))?;
        #[cfg(any(test, feature = "test-util"))]
        if let Some((os, architecture)) = inner.image_platforms.get(&id) {
            return Ok(DockerLocalImageIdentity::new(
                id,
                os.clone(),
                architecture.clone(),
            ));
        }
        Ok(DockerLocalImageIdentity::new(
            id,
            "linux".to_owned(),
            "amd64".to_owned(),
        ))
    }

    fn image_workdir_bounded(
        &self,
        image: &str,
        _: Duration,
    ) -> Result<String, EvalExecutionError> {
        let mut inner = self.0.lock();
        let id = inner.store.tags.get(image).map_or(image, String::as_str);
        if !inner.store.images.contains_key(id) {
            return Err(process_failure("no such image"));
        }
        let workdir = inner
            .store
            .workdirs
            .get(id)
            .cloned()
            .unwrap_or_else(|| "/testbed".to_owned());
        inner.log.push(format!("image_workdir:{image}"));
        Ok(workdir)
    }

    fn inspect_image_facts(
        &self,
        image: &str,
        _: Duration,
    ) -> Result<crate::execution::contracts::execution::DockerImageFacts, EvalExecutionError> {
        let inner = self.0.lock();
        if !inner.store.images.contains_key(image) {
            return Err(process_failure("no such image"));
        }
        Ok(
            crate::execution::contracts::execution::DockerImageFacts::new(
                image.to_owned(),
                inner.seeded_sizes.get(image).copied().unwrap_or(1024),
            ),
        )
    }

    fn create(&self, request: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        let arguments = request.public_arguments();
        let name = argument_after(arguments, "--name")
            .ok_or_else(|| process_failure("container name"))?
            .to_owned();
        // The image precedes the fixed `sleep infinity` command.
        let image = arguments
            .iter()
            .rev()
            .nth(2)
            .ok_or_else(|| process_failure("image"))?
            .clone();
        let network = argument_after(arguments, "--network")
            .ok_or_else(|| process_failure("container network"))?
            .to_owned();
        let mut inner = self.0.lock();
        let (task, files) = inner
            .store
            .images
            .get(&image)
            .cloned()
            .ok_or_else(|| process_failure("create from an unbuilt image"))?;
        inner.log.push(format!("create:{task}:{network}"));
        if inner.faulted(&task, FakeOperation::Create) {
            return Err(process_failure("injected create fault"));
        }
        #[cfg(test)]
        let artifact_links = inner
            .artifact_link_fixtures
            .get(&task)
            .cloned()
            .unwrap_or_default();
        #[cfg(test)]
        let expected_artifact_links = inner.verifier_link_expectations.get(&task).cloned();
        inner.containers.insert(
            name,
            FakeContainer {
                #[cfg(test)]
                artifact_links,
                #[cfg(test)]
                expected_artifact_links,
                task,
                network,
                base: files.clone(),
                #[cfg(unix)]
                image_files: files.clone(),
                expected: files
                    .get("/tests/fake-expect.json")
                    .and_then(|bytes| serde_json::from_str(bytes).ok()),
                files,
                ..FakeContainer::default()
            },
        );
        Ok(())
    }

    fn start(&self, request: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        self.0.lock().container(request.container()).map(|_| ())
    }

    fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        Err(process_failure("uncaptured exec is not modeled"))
    }

    fn exec_captured(
        &self,
        request: &DockerExecRequest,
    ) -> Result<DockerExecOutput, EvalExecutionError> {
        self.harness(request)
    }

    fn exec_verifier_captured(
        &self,
        request: &DockerExecRequest,
    ) -> Result<DockerExecOutput, EvalExecutionError> {
        self.harness(request)
    }

    fn exec_live_command_async<'a>(
        &'a self,
        request: &'a DockerExecRequest,
        _is_command_deadline: bool,
        _cleanup: &'a mut Option<Arc<DockerCommandCleanupFence>>,
    ) -> Pin<Box<dyn Future<Output = Result<DockerExecOutput, EvalExecutionError>> + 'a>> {
        let result = self.agent_command(request);
        Box::pin(async move { result })
    }

    fn start_command_session_async<'a>(
        &'a self,
        request: &'a DockerExecRequest,
        _cleanup: &'a mut Option<Arc<DockerCommandCleanupFence>>,
    ) -> Pin<
        Box<
            dyn Future<
                    Output = Result<
                        Box<dyn crate::execution::contracts::execution::DockerCommandSession>,
                        EvalExecutionError,
                    >,
                > + 'a,
        >,
    > {
        let result = self.agent_command(request);
        Box::pin(async move {
            let output = result?;
            Ok(Box::new(FakeCompletedCommand(output))
                as Box<
                    dyn crate::execution::contracts::execution::DockerCommandSession,
                >)
        })
    }

    fn install_verifier_tests(
        &self,
        container: &str,
        tests: &Path,
        _: Option<Duration>,
    ) -> Result<(), EvalExecutionError> {
        let expected: BTreeMap<String, Option<String>> =
            std::fs::read(tests.join("fake-expect.json"))
                .ok()
                .and_then(|bytes| serde_json::from_slice(&bytes).ok())
                .ok_or_else(|| process_failure("tests/fake-expect.json is missing or malformed"))?;
        self.0.lock().container(container)?.expected = Some(expected);
        Ok(())
    }

    fn copy(&self, request: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        let arguments = request.public_arguments();
        let (Some(host), Some(target)) = (arguments.get(1), arguments.get(2)) else {
            return Err(process_failure("copy arguments"));
        };
        let (container, destination) = target
            .split_once(':')
            .ok_or_else(|| process_failure("copy target"))?;
        if destination == "/solution" {
            let solve = std::fs::read_to_string(Path::new(host).join("solve.sh"))
                .map_err(|_| process_failure("solution/solve.sh"))?;
            self.0.lock().container(container)?.solution = Some(solve);
            return Ok(());
        }
        let bytes = std::fs::read(host).map_err(|_| process_failure("copy source"))?;
        // The dispatcher's per-call payload handoff is not the
        // verify leg's patch staging; route by the exact destination.
        if is_staged_command_payload_path(destination) {
            self.0
                .lock()
                .container(container)?
                .command_payloads
                .insert(destination.to_owned(), bytes);
            return Ok(());
        }
        self.0.lock().container(container)?.staged_patch = Some(bytes);
        Ok(())
    }

    fn copy_archive_bounded(
        &self,
        container: &str,
        source: &str,
        _: Duration,
    ) -> Result<Box<dyn Read>, EvalExecutionError> {
        let mut inner = self.0.lock();
        let state = inner.container(container)?;
        if source.ends_with("/patch.diff") {
            let patch = state
                .frozen_patch
                .clone()
                .ok_or_else(|| EvalExecutionError::ArtifactNotFound(source.to_owned()))?;
            return Ok(tar_one("patch.diff", &patch));
        }
        if source == "/logs/verifier/reward.json"
            && let Some(reward) = &state.reward
        {
            return Ok(tar_one("reward.json", reward));
        }
        if let Some(bytes) = state.files.get(source) {
            let name = Path::new(source)
                .file_name()
                .and_then(|name| name.to_str())
                .ok_or_else(|| EvalExecutionError::ArtifactNotFound(source.to_owned()))?;
            return Ok(tar_one(name, bytes.as_bytes()));
        }
        Err(EvalExecutionError::ArtifactNotFound(source.to_owned()))
    }

    fn remove(&self, request: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        if let Some(name) = request.public_arguments().last() {
            self.0.lock().containers.remove(name);
        }
        Ok(())
    }
}

struct FakeCompletedCommand(DockerExecOutput);

#[async_trait::async_trait(?Send)]
impl crate::execution::contracts::execution::DockerCommandSession for FakeCompletedCommand {
    async fn observe(
        &mut self,
        _: Duration,
    ) -> Result<crate::execution::contracts::execution::DockerCommandObservation, EvalExecutionError>
    {
        let mut stdout = crate::execution::contracts::execution::RetainedOutputStream::default();
        let mut stderr = crate::execution::contracts::execution::RetainedOutputStream::default();
        stdout.push(self.0.stdout());
        stderr.push(self.0.stderr());
        Ok(
            crate::execution::contracts::execution::DockerCommandObservation::Exited {
                exit_code: self.0.exit_code(),
                stdout,
                stderr,
            },
        )
    }

    async fn settle(&mut self) -> Result<(), EvalExecutionError> {
        Ok(())
    }
}

/// The dispatcher's staged command payload destinations (file
/// handoff): the fixed path for a sequential manual caller, or the
/// invocation's own `-{u64}` path when concurrent calls share one container.
fn is_staged_command_payload_path(path: &str) -> bool {
    const FIXED: &str = crate::execution::environment::sandbox_commands::STAGED_PAYLOAD_PATH;
    path == FIXED
        || path.strip_prefix(FIXED).is_some_and(|suffix| {
            suffix
                .strip_prefix('-')
                .is_some_and(|seq| !seq.is_empty() && seq.bytes().all(|byte| byte.is_ascii_digit()))
        })
}

impl FakeContainerRuntime {
    /// An agent command through the sandbox dispatcher's
    /// `["/bin/sh", "-lc", <command>]`.
    fn agent_command(
        &self,
        request: &DockerExecRequest,
    ) -> Result<DockerExecOutput, EvalExecutionError> {
        let command = request
            .public_arguments()
            .get(2)
            .cloned()
            .unwrap_or_default();
        let mut inner = self.0.lock();
        // The dispatcher stages every payload by file handoff and
        // runs a fixed bootstrap naming the staged path; interpret the staged
        // bytes as the command (the editor's fixed program is not emulated —
        // like any other unrecognized command it exits 0).
        let staged_prefix = format!(
            "{}; . ",
            crate::execution::environment::sandbox_commands::TASK_TESTBED_ACTIVATION
        );
        let staged_payload = match command.trim().strip_prefix(&staged_prefix) {
            Some(path) if is_staged_command_payload_path(path) => Some(
                inner
                    .container(request.container())?
                    .command_payloads
                    .get(path)
                    .cloned()
                    .unwrap_or_default(),
            ),
            _ => None,
        };
        let command = match staged_payload {
            Some(payload) => String::from_utf8_lossy(&payload).into_owned(),
            None => command,
        };
        let task = inner.container(request.container())?.task.clone();
        inner.log.push(format!("agent:{task}"));
        if inner.script.blocked_tasks.contains(&task) {
            while !inner.is_released {
                inner = self
                    .0
                    .released
                    .wait(inner)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        }
        if inner.faulted(&task, FakeOperation::AgentCommand) {
            inner.containers.remove(request.container());
            return Err(EvalExecutionError::TerminalUncertainty {
                phase: request.phase(),
                container: request.container().to_owned(),
                reason: "injected agent command fault".to_owned(),
            });
        }
        if (command.contains("claude --verbose")
            || command.contains("codex exec")
            || command.contains("pi --print"))
            && inner.faulted(&task, FakeOperation::ProviderCommandNotFound)
        {
            return Ok(DockerExecOutput::new(
                127,
                Vec::new(),
                b"CLI: command not found".to_vec(),
            ));
        }
        let state = inner.container(request.container())?;
        let commands: Vec<String> = if command.contains("/solution/solve.sh") {
            let Some(solution) = &state.solution else {
                return Ok(DockerExecOutput::new(127, Vec::new(), Vec::new()));
            };
            solution.lines().map(str::to_owned).collect()
        } else {
            vec![command]
        };
        for command in commands {
            if let Some(status) = command.trim().strip_prefix("exit ") {
                let status = status
                    .parse::<i32>()
                    .map_err(|_| process_failure("invalid fake exit fixture"))?;
                return Ok(DockerExecOutput::new(
                    status.rem_euclid(256),
                    Vec::new(),
                    Vec::new(),
                ));
            }
            // A bounded fake-only binary producer; never shell execution or a
            // lossy String projection of captured file bytes.
            if let Some(encoded) = command.strip_prefix("write-hex /work/native.bin ") {
                if encoded.len() > 128 * 1024
                    || !encoded.len().is_multiple_of(2)
                    || !encoded.bytes().all(|byte| byte.is_ascii_hexdigit())
                {
                    return Err(process_failure("invalid fake binary fixture"));
                }
                let bytes = (0..encoded.len())
                    .step_by(2)
                    .map(|at| u8::from_str_radix(&encoded[at..at + 2], 16))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| process_failure("invalid fake binary fixture"))?;
                state.files.remove("/work/native.bin");
                state.binary_files.insert("/work/native.bin".into(), bytes);
            }
            if let Some(rest) = command.strip_prefix("write ")
                && let Some((path, content)) = rest.split_once(' ')
            {
                state.binary_files.remove(path);
                state.files.insert(path.to_owned(), content.to_owned());
            }
        }
        #[cfg(test)]
        if let Some(stdout) = &inner.agent_stdout {
            return Ok(DockerExecOutput::new(0, stdout.clone(), Vec::new()));
        }
        Ok(DockerExecOutput::new(0, b"ok".to_vec(), Vec::new()))
    }

    /// Exact fake-lifecycle collector fixture, not a shell/tar interpreter.
    fn artifact_fixture(
        &self,
        request: &DockerExecRequest,
        stdin: &[u8],
    ) -> Result<DockerExecOutput, EvalExecutionError> {
        let arguments = request.public_arguments();
        if !arguments.iter().map(String::as_str).eq(["/bin/sh", "-s"]) {
            return self.harness(request);
        }
        let mut inner = self.0.lock();
        let task = inner.container(request.container())?.task.clone();
        if artifact_collect::is_agent_artifact(request.workdir().unwrap_or("/"), stdin) {
            if inner.faulted(&task, FakeOperation::ArtifactExportRefused) {
                inner.log.push(format!("artifact-export-refused:{task}"));
                return Ok(DockerExecOutput::new(2, Vec::new(), Vec::new()));
            }
            if inner.faulted(&task, FakeOperation::ArtifactExport) {
                inner.log.push(format!("artifact-export-fault:{task}"));
                // serve has already sent Started and consumed StdinEof. Losing
                // the terminal here must fence the real runtime, not look like
                // an early start rejection or a settled utility exit.
                return Err(EvalExecutionError::TerminalUncertainty {
                    phase: request.phase(),
                    container: request.container().to_owned(),
                    reason: "injected artifact terminal ambiguity".into(),
                });
            }
        }
        let result = artifact_collect::collect(
            inner.container(request.container())?,
            request.workdir().unwrap_or("/"),
            stdin,
        )?;
        if result.exit_code() == 0 && stdin == b"exec tar cf - '-C' '/work' './native.bin'\n" {
            inner.log.push(format!("artifact:{task}:/work/native.bin"));
        }
        Ok(result)
    }

    /// The lifecycle's harness commands (base read, freeze, apply, verifier
    /// preparation and the verifier itself).
    fn harness(&self, request: &DockerExecRequest) -> Result<DockerExecOutput, EvalExecutionError> {
        let arguments = request.public_arguments();
        let script = arguments.join(" ");
        let mut inner = self.0.lock();
        let task = inner.container(request.container())?.task.clone();
        let ok = |stdout: &str| {
            Ok(DockerExecOutput::new(
                0,
                stdout.as_bytes().to_vec(),
                Vec::new(),
            ))
        };
        // An authored step `setup.sh` runs under the Harness lane as
        // `bash <path>` (pinned Harbor `_run_step_setup`); the fake interprets
        // the uploaded script's `write` commands exactly like a solution
        // script.
        if let [shell, flag, probe] = arguments
            && (*shell == "/bin/bash" || *shell == "bash")
            && flag == "-c"
            && let Some(path) = probe.strip_prefix("test -f ")
        {
            let exists = inner
                .container(request.container())?
                .files
                .contains_key(path);
            inner.log.push(format!("step-health:{task}:{path}"));
            return Ok(DockerExecOutput::new(
                i32::from(!exists),
                Vec::new(),
                Vec::new(),
            ));
        }
        if let [program, path] = arguments
            && (*program == "bash" || *program == "/bin/bash")
        {
            let script_text = inner
                .container(request.container())?
                .files
                .get(path)
                .cloned();
            if let Some(script_text) = script_text {
                inner.log.push(format!("step-setup:{task}"));
                let state = inner.container(request.container())?;
                if script_text == FRESH_SETUP_FIXTURE {
                    let count = state
                        .files
                        .get("/work/setup-count")
                        .map(|count| count.parse::<u64>())
                        .transpose()
                        .map_err(|_| process_failure("invalid setup counter fixture"))?
                        .unwrap_or(0);
                    let count = count
                        .checked_add(1)
                        .ok_or_else(|| process_failure("setup counter overflow"))?;
                    state
                        .files
                        .insert("/work/setup-count".into(), count.to_string());
                }
                for line in script_text.lines() {
                    if let Some(rest) = line.strip_prefix("write ")
                        && let Some((path, content)) = rest.split_once(' ')
                    {
                        state.files.insert(path.to_owned(), content.to_owned());
                    }
                }
                return ok("");
            }
        }
        if arguments
            .get(3)
            .is_some_and(|argument| argument == "aiperf-artifact-kind")
        {
            let source = arguments
                .get(4)
                .ok_or_else(|| process_failure("fake artifact probe"))?;
            let directory = artifact_collect::is_directory(
                inner.container(request.container())?,
                request.workdir().unwrap_or("/"),
                source,
            );
            return Ok(DockerExecOutput::new(
                i32::from(!directory),
                Vec::new(),
                Vec::new(),
            ));
        }
        if arguments
            .get(3)
            .is_some_and(|argument| argument == "aiperf-empty-directory")
        {
            let directory = arguments
                .get(4)
                .ok_or_else(|| process_failure("fake directory reset"))?;
            if directory == "/logs/verifier" {
                inner.log.push(format!("prepare-verifier:{task}"));
            }
            let container = inner
                .containers
                .get_mut(request.container())
                .ok_or_else(|| {
                    EvalExecutionError::ProcessFailure("unknown fake container".into())
                })?;
            let prefix = format!("{}/", directory.trim_end_matches('/'));
            container
                .files
                .retain(|path, _| path != directory && !path.starts_with(&prefix));
            container
                .binary_files
                .retain(|path, _| path != directory && !path.starts_with(&prefix));
            container
                .artifact_links
                .retain(|path, _| path != directory && !path.starts_with(&prefix));
            container
                .artifact_directories
                .retain(|path| !path.starts_with(&prefix));
            container.artifact_directories.insert(directory.clone());
            if directory == "/logs/verifier" {
                container.reward = None;
            }
            return ok("");
        }
        if script.contains("rm -f -- /logs/verifier/reward.json /logs/verifier/reward.txt") {
            let container = inner
                .containers
                .get_mut(request.container())
                .ok_or_else(|| {
                    EvalExecutionError::ProcessFailure("unknown fake container".into())
                })?;
            container.files.remove("/logs/verifier/reward.json");
            container.files.remove("/logs/verifier/reward.txt");
            container.reward = None;
            return ok("");
        }
        if script.contains("aiperf-provider-setup:") {
            let name = request
                .public_arguments()
                .get(2)
                .and_then(|script| script.lines().next())
                .and_then(|line| line.strip_prefix("# aiperf-provider-setup:"))
                .unwrap_or("unknown");
            inner.log.push(format!(
                "setup:{task}:{name}:{}:{}",
                request.user().unwrap_or("image-user"),
                request.network_lease()
            ));
            #[cfg(test)]
            if name == "install" {
                inner.setup_elapsed_ns += inner.setup_advance_ns;
            }
            let failure = match name {
                "version_check" => true,
                "install" => inner.faulted(&task, FakeOperation::ProviderInstall),
                "version_probe" => inner.faulted(&task, FakeOperation::ProviderMissing),
                _ => false,
            };
            if failure {
                return Ok(DockerExecOutput::new(
                    if name == "install" { 1 } else { 127 },
                    Vec::new(),
                    b"injected setup failure".to_vec(),
                ));
            }
            return ok(match name {
                "version_probe" => {
                    if script.contains("pi --version") {
                        "0.85.1\n"
                    } else if script.contains("codex --version") {
                        "codex-cli 0.46.0\n"
                    } else {
                        "2.1.0 (Claude Code)\n"
                    }
                }
                "binary_paths" => "/usr/bin/node\n/home/agent/.nvm/bin/codex\n",
                _ => "",
            });
        }
        if script.contains("aiperf-facts:") {
            inner.log.push(format!("facts:{task}"));
            let mut facts = String::new();
            if let Some(version) = inner.script.uv_versions.get(&task) {
                facts.push_str(&format!(
                    "aiperf-facts:uv_path=/root/.local/bin/uv\naiperf-facts:uv_version=uv {version}\n"
                ));
            }
            facts.push_str(&format!(
                "aiperf-facts:available_kib={}\naiperf-facts:done\n",
                inner.script.available_kib
            ));
            return ok(&facts);
        }
        #[cfg(unix)]
        if (script.contains("index-pack --stdin --strict") || script.contains("aiperf-apply:"))
            && let Some(result) =
                git_replay::harness(inner.container(request.container())?, request)
        {
            if script.contains("index-pack --stdin --strict")
                && result.as_ref().is_ok_and(|output| output.exit_code() == 0)
            {
                inner.log.push(format!(
                    "fresh-baseline-restored:{task}:{}",
                    request.container()
                ));
            }
            return result;
        }
        if script.contains("rev-parse --verify HEAD") {
            return if script.contains("write-tree") {
                let state = inner.container(request.container())?;
                state.base = state.files.clone();
                ok(&format!("{FAKE_BASE_COMMIT} {FAKE_BASE_TREE}"))
            } else {
                ok(FAKE_BASE_COMMIT)
            };
        }
        if script.contains("diff --cached --binary") {
            inner.log.push(format!("freeze:{task}"));
            if inner.faulted(&task, FakeOperation::Freeze) {
                return Err(process_failure("injected freeze fault"));
            }
            let state = inner.container(request.container())?;
            #[cfg(unix)]
            if let Some(result) = git_replay::harness(state, request) {
                return result;
            }
            let patch = fake_patch(&state.base, &state.files);
            let size = patch.len();
            state.frozen_patch = Some(patch);
            return ok(&size.to_string());
        }
        if script.contains("aiperf-apply:empty") {
            // An empty patch's baseline check: the fake tree is always the
            // baseline.
            return ok("aiperf-apply:empty\n");
        }
        if script.contains("aiperf-apply") {
            let state = inner.container(request.container())?;
            let patch = state.staged_patch.clone().unwrap_or_default();
            let mut files = state.files.clone();
            if apply_fake_patch(&patch, &mut files) {
                state.files = files;
                return ok("aiperf-apply:index\n");
            }
            return ok("aiperf-apply:failed\n");
        }
        if arguments
            .iter()
            .map(String::as_str)
            .eq(["chmod", "+x", "/tests/test.sh"])
        {
            if inner.faulted(&task, FakeOperation::VerifierScriptPermissionsTransport) {
                return Err(process_failure(
                    "injected verifier permission transport fault",
                ));
            }
            if inner.faulted(&task, FakeOperation::VerifierScriptPermissions) {
                inner
                    .log
                    .push(format!("verifier-script-permissions-failed:{task}"));
                return Ok(DockerExecOutput::new(1, Vec::new(), Vec::new()));
            }
        }
        if script.contains("/tests/test.sh") && !script.starts_with("chmod") {
            inner.log.push(format!("verify:{task}"));
            if inner.faulted(&task, FakeOperation::Verifier) {
                return Err(process_failure("injected verifier fault"));
            }
            {
                let state = inner.container(request.container())?;
                state.files.insert(
                    "/logs/verifier/output.json".into(),
                    "{\"fixture\":true}".into(),
                );
                state.files.insert(
                    "/logs/verifier/nested/runner.log".into(),
                    "fixture runner".into(),
                );
            }
            if inner.faulted(&task, FakeOperation::VerifierNoReward) {
                return ok("no reward written");
            }
            if inner.faulted(&task, FakeOperation::VerifierEmptyReward) {
                let state = inner.container(request.container())?;
                state.reward = Some(b"{}".to_vec());
                state
                    .files
                    .insert("/logs/verifier/reward.json".into(), "{}".into());
                return ok("empty reward metrics written");
            }
            if inner.faulted(&task, FakeOperation::VerifierInvalidReward) {
                let state = inner.container(request.container())?;
                state.reward = Some(b"not-json".to_vec());
                state
                    .files
                    .insert("/logs/verifier/reward.json".into(), "not-json".into());
                return ok("invalid reward written");
            }
            #[cfg(test)]
            let echo_artifact = inner.verifier_echo_artifact.clone();
            let state = inner.container(request.container())?;
            if state
                .files
                .get("/tests/test.sh")
                .is_some_and(|script| script.lines().any(|line| line == FRESH_GRADER_WRITE))
            {
                state
                    .files
                    .insert("/work/grader-only".into(), "grader".into());
            }
            // The Git replay writes container files under their absolute
            // in-image paths (for example /testbed/command-result.txt) while
            // fake-expect keys stay workdir-relative, so a literal lookup
            // misses and manufactures a zero reward for an accepted write.
            let passed = state.expected.as_ref().is_some_and(|expected| {
                expectation_matches(
                    &state.files,
                    &state.base,
                    expected,
                    request.workdir().unwrap_or("/"),
                )
            });
            #[cfg(test)]
            let passed = passed
                && state
                    .expected_artifact_links
                    .as_ref()
                    .is_none_or(|expected| state.artifact_links == *expected);
            let reward = format!("{{\"reward\":{}}}", u8::from(passed));
            state.reward = Some(reward.as_bytes().to_vec());
            state
                .files
                .insert("/logs/verifier/reward.json".into(), reward);
            #[cfg(test)]
            if let Some(path) = echo_artifact {
                let bytes = state
                    .files
                    .get(&path)
                    .cloned()
                    .unwrap_or_default()
                    .into_bytes();
                return Ok(DockerExecOutput::new(0, bytes.clone(), bytes));
            }
            return ok("verified");
        }
        // Verifier preparation and the script permission step.
        ok("")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn container_files(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(path, content)| (path.to_string(), content.to_string()))
            .collect()
    }

    fn expected_files(pairs: &[(&str, Option<&str>)]) -> BTreeMap<String, Option<String>> {
        pairs
            .iter()
            .map(|(path, content)| (path.to_string(), content.map(str::to_owned)))
            .collect()
    }

    /// The Git replay writes absolute in-image keys while fake-expect keys
    /// stay workdir-relative: normalization must find the replayed write.
    #[test]
    fn expectation_matches_a_replayed_absolute_write_from_a_relative_key() {
        let files = container_files(&[("/testbed/command-result.txt", "accepted")]);
        let base = container_files(&[]);
        let expected = expected_files(&[("command-result.txt", Some("accepted"))]);
        assert!(expectation_matches(&files, &base, &expected, "/testbed"));
    }

    /// The descriptor-pin shape itself: the image seeds a relative stale key
    /// and the artifact upload writes the absolute fresh key. The fresh
    /// upload must win — and a bare stale image must still reject.
    #[test]
    fn a_fresh_upload_wins_over_a_stale_relative_image_seed() {
        let base = container_files(&[("command-result.txt", "rejected")]);
        let files = container_files(&[
            ("command-result.txt", "rejected"),
            ("/testbed/command-result.txt", "accepted"),
        ]);
        let expected = expected_files(&[("command-result.txt", Some("accepted"))]);
        assert!(expectation_matches(&files, &base, &expected, "/testbed"));

        let files = base.clone();
        assert!(!expectation_matches(&files, &base, &expected, "/testbed"));
    }

    /// A verbatim write must never be shadowed by an absolute image file that
    /// shares its basename, and the reverse cannot manufacture a pass.
    #[test]
    fn a_verbatim_write_is_not_shadowed_by_an_absolute_image_alias() {
        let files =
            container_files(&[("/work/result.txt", "rejected"), ("result.txt", "accepted")]);
        let base = container_files(&[("/work/result.txt", "rejected")]);
        let expected = expected_files(&[("result.txt", Some("accepted"))]);
        assert!(expectation_matches(&files, &base, &expected, "/work"));

        let files =
            container_files(&[("/work/result.txt", "accepted"), ("result.txt", "rejected")]);
        let base = container_files(&[("/work/result.txt", "accepted")]);
        let expected = expected_files(&[("result.txt", Some("accepted"))]);
        assert!(!expectation_matches(&files, &base, &expected, "/work"));
    }

    /// A missing key is not a match, and a wrong replayed value is rejected.
    #[test]
    fn expectation_rejects_a_missing_key_and_a_wrong_replayed_value() {
        let files = container_files(&[("/testbed/command-result.txt", "rejected")]);
        let base = container_files(&[]);
        let expected = expected_files(&[("command-result.txt", Some("accepted"))]);
        assert!(!expectation_matches(&files, &base, &expected, "/testbed"));
        let expected = expected_files(&[("absent.txt", Some("accepted"))]);
        assert!(!expectation_matches(&files, &base, &expected, "/testbed"));
    }

    /// Aliases that normalize to one path with different contents are an
    /// ambiguous container view and fail closed; agreeing duplicates pass.
    #[test]
    fn conflicting_normalized_aliases_fail_closed() {
        let files =
            container_files(&[("/work/result.txt", "accepted"), ("result.txt", "rejected")]);
        let base = container_files(&[]);
        let expected = expected_files(&[("./result.txt", Some("accepted"))]);
        assert!(!expectation_matches(&files, &base, &expected, "/work"));

        let files =
            container_files(&[("/work/result.txt", "accepted"), ("result.txt", "accepted")]);
        assert!(expectation_matches(&files, &base, &expected, "/work"));
    }

    #[test]
    fn the_fake_patch_round_trips_and_reports_only_changes() {
        let base = BTreeMap::from([("a".to_owned(), "1".to_owned())]);
        let mut files = base.clone();
        assert!(fake_patch(&base, &files).is_empty());
        files.insert("a".to_owned(), "2".to_owned());
        files.insert("b c".to_owned(), "x y".to_owned());
        let patch = fake_patch(&base, &files);
        let mut applied = base.clone();
        assert!(apply_fake_patch(&patch, &mut applied));
        assert_eq!(applied, files);
        assert!(!apply_fake_patch(b"garbage", &mut applied));
    }

    #[test]
    fn faults_fail_the_first_occurrences_only() {
        let state = FakeContainerState::new(FakeScript {
            faults: vec![FakeFault {
                task: "t".to_owned(),
                op: FakeOperation::Verifier,
                times: 2,
            }],
            ..FakeScript::default()
        });
        let mut inner = state.lock();
        assert!(inner.faulted("t", FakeOperation::Verifier));
        assert!(inner.faulted("t", FakeOperation::Verifier));
        assert!(!inner.faulted("t", FakeOperation::Verifier));
        assert!(!inner.faulted("u", FakeOperation::Verifier));
    }

    #[test]
    fn armed_faults_start_after_prior_occurrences_and_keep_task_operation_scope() {
        let state = FakeContainerState::new(FakeScript::default());
        {
            let mut inner = state.lock();
            assert!(!inner.faulted("t", FakeOperation::Verifier));
            assert!(!inner.faulted("t", FakeOperation::Verifier));
            assert!(!inner.faulted("t", FakeOperation::VerifierNoReward));
        }
        state.arm_fault(FakeFault {
            task: "t".into(),
            op: FakeOperation::Verifier,
            times: 2,
        });
        {
            let mut inner = state.lock();
            assert!(!inner.faulted("u", FakeOperation::Verifier));
            assert!(!inner.faulted("t", FakeOperation::VerifierNoReward));
            assert!(inner.faulted("t", FakeOperation::Verifier));
            assert!(inner.faulted("t", FakeOperation::Verifier));
            assert!(!inner.faulted("t", FakeOperation::Verifier));
        }
        state.arm_fault(FakeFault {
            task: "t".into(),
            op: FakeOperation::Verifier,
            times: 0,
        });
        let mut inner = state.lock();
        assert_eq!(inner.script.faults.len(), 1);
        assert!(!inner.faulted("t", FakeOperation::Verifier));
    }

    #[test]
    fn arming_does_not_replace_prior_script_faults_or_reset_occurrences() {
        let state = FakeContainerState::new(FakeScript {
            faults: vec![FakeFault {
                task: "t".into(),
                op: FakeOperation::Verifier,
                times: 4,
            }],
            ..FakeScript::default()
        });
        assert!(state.lock().faulted("t", FakeOperation::Verifier));
        state.arm_fault(FakeFault {
            task: "t".into(),
            op: FakeOperation::Verifier,
            times: 1,
        });
        let mut inner = state.lock();
        assert_eq!(inner.script.faults[0].times, 4);
        assert_eq!(inner.script.faults[1].times, 2);
        for _ in 0..3 {
            assert!(inner.faulted("t", FakeOperation::Verifier));
        }
        assert!(!inner.faulted("t", FakeOperation::Verifier));
    }

    fn build_request(context: &Path, tag: &str) -> DockerBuildRequest {
        DockerBuildRequest::new([
            "build",
            "--network",
            "none",
            "--platform",
            "linux/amd64",
            "--label",
            "aiperf.trial=scripted-build-fixture",
            "--tag",
            tag,
            context.to_str().unwrap(),
        ])
    }

    fn seeded_build_state(faults: Vec<FakeFault>) -> (Arc<FakeContainerState>, String, String) {
        let state = FakeContainerState::new(FakeScript {
            faults,
            ..Default::default()
        });
        let agent = format!("sha256:{}", "b".repeat(64));
        let verifier = format!("sha256:{}", "c".repeat(64));
        {
            let mut inner = state.lock();
            inner.store.images.insert(
                agent.clone(),
                (
                    "agent".into(),
                    BTreeMap::from([("/work/answer".into(), "42".into())]),
                ),
            );
            inner.store.images.insert(
                verifier.clone(),
                (
                    "grader".into(),
                    BTreeMap::from([(
                        "/tests/fake-expect.json".into(),
                        "independent verifier fixture".into(),
                    )]),
                ),
            );
            inner.store.workdirs.insert(agent.clone(), "/".into());
            inner
                .store
                .workdirs
                .insert(verifier.clone(), "/grader".into());
        }
        (state, agent, verifier)
    }

    #[test]
    fn unregistered_image_builds_keep_the_original_file_recipe() {
        let context = tempfile::tempdir().unwrap();
        let state = FakeContainerState::new(FakeScript::default());
        let runtime = state.runtime();
        let request = build_request(context.path(), "fixture:ordinary");
        let error = runtime.build_image_id(&request).unwrap_err();
        assert!(error.to_string().contains("fake-image.json is missing"));
        let bytes = serde_json::to_vec(&serde_json::json!({"task":"ordinary", "files":{"/result":"original"}, "workdir":"/ordinary"})).unwrap();
        std::fs::write(context.path().join("fake-image.json"), &bytes).unwrap();
        let expected = format!("sha256:{:x}", Sha256::digest(&bytes));
        assert_eq!(runtime.build_image_id(&request).unwrap(), expected);
        let inner = state.lock();
        assert_eq!(inner.store.tags["fixture:ordinary"], expected);
        assert_eq!(inner.store.images[&expected].1["/result"], "original");
        assert_eq!(inner.store.workdirs[&expected], "/ordinary");
        assert!(inner.image_build_requests.is_empty());
        assert!(inner.scripted_image_builds.is_none());
    }

    #[test]
    fn scripted_image_builds_preserve_requests_faults_and_retry_order() {
        let context = tempfile::tempdir().unwrap();
        let (state, agent, verifier) = seeded_build_state(vec![
            FakeFault {
                task: "agent".into(),
                op: FakeOperation::ImageRateLimit,
                times: 1,
            },
            FakeFault {
                task: "agent".into(),
                op: FakeOperation::ImageBuild,
                times: 1,
            },
        ]);
        let outputs = vec![
            ("fixture:agent".into(), agent.clone()),
            ("fixture:verifier".into(), verifier.clone()),
        ];
        state.set_image_build_outputs(outputs.clone()).unwrap();
        assert!(state.set_image_build_outputs(outputs).is_err());
        assert!(!state.supports_agent_protocol());
        let runtime = state.runtime();
        let agent_request = build_request(context.path(), "fixture:agent");
        let verifier_request = build_request(context.path(), "fixture:verifier");
        let wrong = build_request(context.path(), "fixture:wrong");
        assert!(
            runtime
                .build_image_id(&wrong)
                .unwrap_err()
                .to_string()
                .contains("differs from its registration")
        );
        assert!(matches!(
            runtime.build_image_id(&agent_request),
            Err(EvalExecutionError::RegistryRateLimited { .. })
        ));
        assert_eq!(
            state
                .lock()
                .scripted_image_builds
                .as_ref()
                .unwrap()
                .front()
                .unwrap()
                .1,
            agent
        );
        assert!(
            runtime
                .build_image_id(&agent_request)
                .unwrap_err()
                .to_string()
                .contains("injected image build failure")
        );
        assert_eq!(
            state
                .lock()
                .scripted_image_builds
                .as_ref()
                .unwrap()
                .front()
                .unwrap()
                .1,
            agent
        );
        assert_eq!(runtime.build_image_id(&agent_request).unwrap(), agent);
        assert_eq!(runtime.build_image_id(&verifier_request).unwrap(), verifier);
        assert!(!context.path().join("fake-image.json").exists());
        std::fs::write(
            context.path().join("fake-image.json"),
            br#"{"task":"must-not-fall-back"}"#,
        )
        .unwrap();
        assert!(
            runtime
                .build_image_id(&agent_request)
                .unwrap_err()
                .to_string()
                .contains("exhausted")
        );
        assert_eq!(
            state.image_build_requests(),
            vec![
                wrong.public_arguments().to_vec(),
                agent_request.public_arguments().to_vec(),
                agent_request.public_arguments().to_vec(),
                agent_request.public_arguments().to_vec(),
                verifier_request.public_arguments().to_vec(),
                agent_request.public_arguments().to_vec(),
            ]
        );
        assert_eq!(
            state.log(),
            vec![
                "image_build:agent",
                "image_build:agent",
                "image_build:agent",
                "image_build:grader"
            ]
        );
        let inner = state.lock();
        assert_eq!(inner.store.tags["fixture:agent"], agent);
        assert_eq!(inner.store.tags["fixture:verifier"], verifier);
        assert_eq!(inner.store.images[&agent].1["/work/answer"], "42");
        assert_eq!(inner.store.workdirs[&verifier], "/grader");
        assert!(inner.scripted_image_builds.as_ref().unwrap().is_empty());
        drop(inner);
        assert!(!state.supports_agent_protocol());
    }

    #[test]
    fn scripted_image_registration_refuses_missing_and_changed_store_without_replacing_queue() {
        let context = tempfile::tempdir().unwrap();
        let (state, agent, _) = seeded_build_state(Vec::new());
        assert!(state.set_image_build_outputs(Vec::new()).is_err());
        assert!(
            state
                .set_image_build_outputs(vec![(String::new(), agent.clone())])
                .is_err()
        );
        assert!(
            state
                .set_image_build_outputs(vec![("fixture:agent".into(), "sha256:short".into())])
                .is_err()
        );
        assert!(
            state
                .set_image_build_outputs(vec![(
                    "fixture:agent".into(),
                    format!("sha256:{}", "d".repeat(64))
                )])
                .is_err()
        );
        state.lock().store.workdirs.remove(&agent);
        assert!(
            state
                .set_image_build_outputs(vec![("fixture:agent".into(), agent.clone())])
                .is_err()
        );
        state
            .lock()
            .store
            .workdirs
            .insert(agent.clone(), "relative".into());
        assert!(
            state
                .set_image_build_outputs(vec![("fixture:agent".into(), agent.clone())])
                .is_err()
        );
        assert!(state.lock().scripted_image_builds.is_none());
        state
            .lock()
            .store
            .workdirs
            .insert(agent.clone(), "/".into());
        state
            .set_image_build_outputs(vec![("fixture:agent".into(), agent.clone())])
            .unwrap();
        state.remove_image(&agent);
        let error = state
            .runtime()
            .build_image_id(&build_request(context.path(), "fixture:agent"))
            .unwrap_err();
        assert!(error.to_string().contains("output is unavailable"));
        assert_eq!(
            state
                .lock()
                .scripted_image_builds
                .as_ref()
                .unwrap()
                .front()
                .unwrap()
                .1,
            agent
        );
        assert!(!state.supports_agent_protocol());
    }
}
