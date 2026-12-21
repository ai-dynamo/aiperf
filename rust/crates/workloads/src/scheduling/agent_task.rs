// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `aiperf profile` agent task plan (`CanonicalDatasetPlan::Agent`).
//!
//! A `WorkloadKind::Agent` run lowers its `agent:` block and its one
//! `type: agent_tasks` dataset into an [`AgentTaskPlan`]: the position-addressed
//! task corpus every worker admits sessions from, the authored agent policy,
//! and the composition-root-injected environment source (the Docker
//! opt-in). The plan is plain `Send + Sync` data; each worker builds its own
//! worker-local services from it.
//!
//! The task corpus is read once at plan time through a bounded, no-follow
//! regular-file read: a pre-open metadata check refuses a symlinked or
//! otherwise non-regular task path on every platform ("symlinked" names the
//! final component; a symlinked parent directory is followed, as in the
//! read-path precedents). Unix additionally opens `O_NOFOLLOW|O_NONBLOCK`, so
//! a path swapped after the check fails at the open (symlink) or is refused
//! by the post-open regular-file check instead of hanging (FIFO); on
//! non-unix that check→open window remains for both — the best-effort window
//! the read-path precedents also carry. One JSON object per line,
//! `{"instruction": …}` with an optional `task_id`. A task without one is
//! named `task-<n>`, `n` its zero-based position among the non-blank lines;
//! an authored id that repeats any other, generated ones included, is
//! refused.

use std::collections::BTreeSet;
use std::fmt;
use std::io::Read;
use std::num::{NonZeroU32, NonZeroU64};
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::Deserialize;

use crate::agent::api::environment::{AgentEnvironmentFactorySource, ResolvedEnvironmentSpec};
use crate::agent::presets;
use aiperf_core::config::model::agent::{Agent, AgentEnvironmentKind};
use aiperf_core::model::agent::limits::ChildLimits;
use aiperf_core::model::agent::spec::AgentProgram;
use aiperf_core::model::agent::spec::AgentSpec;
use aiperf_core::model::agent::spec::DelegationSpec;
use aiperf_core::model::agent::spec::SamplingSpec;

/// Upper bound on the agent task file (bytes).
const MAX_AGENT_TASK_FILE_BYTES: u64 = 64 * 1024 * 1024;
/// Upper bound on the number of tasks one corpus may carry.
const MAX_AGENT_TASKS: usize = 1_000_000;
/// The working directory a Docker session's commands start in when the
/// authored environment names none (the aiperf-shell presets' prompt anchor).
pub const DEFAULT_SANDBOX_WORKDIR: &str = "/testbed";
/// The sealed network lease every profile sandbox runs under: no credential
/// enters a profile container and it reaches no network.
pub const SEALED_NETWORK_LEASE: &str = "none";
/// One agent task: a stable identity and the instruction the session runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentTaskEntry {
    /// Stable task identity (authored, or `task-<n>` from its position among
    /// the non-blank lines).
    pub task_id: String,
    /// The task instruction (the session's user prompt).
    pub instruction: String,
}

/// Immutable bytes and task identities acquired through the agent source boundary.
/// Distributed workers receive these admitted bytes, never a reopened authored path.
#[derive(Clone, Eq, PartialEq)]
pub struct AgentTaskSourceSnapshot {
    bytes: Arc<[u8]>,
    tasks: Arc<[AgentTaskEntry]>,
}

impl fmt::Debug for AgentTaskSourceSnapshot {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AgentTaskSourceSnapshot")
            .field("bytes", &self.bytes.len())
            .field("tasks", &self.tasks.len())
            .finish()
    }
}

impl AgentTaskSourceSnapshot {
    /// Acquire through the bounded regular-file source boundary (Unix no-follow;
    /// other platforms retain its documented pre-open-check race). The original
    /// bytes remain owned after the file closes.
    pub fn acquire(path: &Path) -> Result<Self> {
        let bytes = read_task_file(path)?;
        let tasks = parse_agent_tasks(&bytes)
            .with_context(|| format!("agent task file {}", path.display()))?;
        Ok(Self {
            bytes: bytes.into(),
            tasks: tasks.into(),
        })
    }

    /// Copy the admitted bytes into a controller-owned delivery file.
    pub fn write_to(&self, destination: &mut impl std::io::Write) -> std::io::Result<()> {
        destination.write_all(&self.bytes)
    }

    /// Number of validated task positions in the admitted source.
    #[must_use]
    pub fn task_count(&self) -> usize {
        self.tasks.len()
    }
}

/// The lowered `aiperf profile` agent workload input.
#[derive(Clone)]
pub struct AgentTaskPlan {
    /// Position-addressed task corpus; worker `w` of `W` admits task
    /// `(n·W + w) mod len` for its `n`-th session.
    pub tasks: Arc<[AgentTaskEntry]>,
    source_snapshot: Option<AgentTaskSourceSnapshot>,
    /// The authored agent policy (preset, limits, sampling, environment).
    pub agent: Arc<Agent>,
    pub retry_seed: u64,
    /// The composition root's environment source; required (and only
    /// consulted) when `agent.environment.kind` is `docker`.
    pub environments: Option<Arc<dyn AgentEnvironmentFactorySource>>,
}

impl fmt::Debug for AgentTaskPlan {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AgentTaskPlan")
            .field("tasks", &self.tasks.len())
            .field("preset", &self.agent.preset)
            .field("environment", &self.agent.environment.kind)
            .field("has_environment_source", &self.environments.is_some())
            .finish()
    }
}

impl AgentTaskPlan {
    /// Construct source-free task fixtures for request-plane tests.
    #[cfg(any(test, feature = "test-util"))]
    pub fn new(
        agent: Agent,
        tasks: Vec<AgentTaskEntry>,
        environments: Option<Arc<dyn AgentEnvironmentFactorySource>>,
    ) -> Result<Self> {
        Self::with_tasks(agent, tasks.into(), environments, None)
    }

    pub fn from_source(
        agent: Agent,
        source: AgentTaskSourceSnapshot,
        environments: Option<Arc<dyn AgentEnvironmentFactorySource>>,
    ) -> Result<Self> {
        Self::with_tasks(agent, source.tasks.clone(), environments, Some(source))
    }

    pub fn with_tasks(
        agent: Agent,
        tasks: Arc<[AgentTaskEntry]>,
        environments: Option<Arc<dyn AgentEnvironmentFactorySource>>,
        source_snapshot: Option<AgentTaskSourceSnapshot>,
    ) -> Result<Self> {
        ensure!(!tasks.is_empty(), "the agent task corpus contains no tasks");
        if agent.environment.kind == AgentEnvironmentKind::Docker {
            ensure!(
                environments.is_some(),
                "agent.environment.kind: docker needs the Docker agent environment, which this \
                 runner distribution does not provide"
            );
        }
        let plan = Self {
            tasks,
            source_snapshot,
            agent: Arc::new(agent),
            retry_seed: 0,
            environments,
        };
        // Resolve one spec now so a preset/limit mismatch fails at plan time,
        // not inside the first admitted session.
        plan.resolve_spec(&plan.tasks[0].instruction, 0, 0)?;
        Ok(plan)
    }

    /// Bind retry jitter to the authored run seed independently of request identities.
    pub fn with_retry_seed(mut self, seed: u64) -> Self {
        self.retry_seed = seed;
        self
    }

    /// The number of tasks in the corpus.
    #[must_use]
    pub fn task_count(&self) -> usize {
        self.tasks.len()
    }

    /// The immutable source whose task positions this plan admitted.
    #[must_use]
    pub fn source_snapshot(&self) -> Option<AgentTaskSourceSnapshot> {
        self.source_snapshot.clone()
    }

    /// The authored agent policy.
    #[must_use]
    pub fn agent(&self) -> &Agent {
        &self.agent
    }

    /// The task a worker's `ordinal`-th session runs: worker `worker` of
    /// `workers` walks the corpus positions `worker, worker + workers, …`
    /// (mod the corpus length), so the grid partitions positions
    /// deterministically.
    pub fn task_for(&self, worker: usize, workers: usize, ordinal: u64) -> &AgentTaskEntry {
        let len = self.tasks.len() as u64;
        let workers = workers.max(1) as u64;
        let position = ordinal
            .saturating_mul(workers)
            .saturating_add(worker as u64 % workers)
            % len;
        &self.tasks[position as usize]
    }

    /// Resolve an absolute task position named by a controller session credit.
    pub fn task_at(&self, position: u64) -> Result<&AgentTaskEntry> {
        let position = usize::try_from(position)
            .map_err(|_| anyhow!("agent task position is out of range"))?;
        self.tasks.get(position).ok_or_else(|| {
            anyhow!("controller named agent task position {position} outside the corpus")
        })
    }

    /// Resolve the session spec for one task instruction: the preset, its
    /// model-call plan, and the authored sampling, limits and delegation.
    ///
    /// This mirrors eval's preset application (`resolve_agent_spec`, owned by
    /// `aiperf-eval-run-plan`, which this crate does not depend on) for the
    /// shared authored vocabulary; the duplication is deliberate, so a change to either must be mirrored.
    /// The profile has no per-trial wall budget: the session task narrows the
    /// wall limit to what remains of its live deadline after the environment
    /// opens.
    ///
    /// `(worker, session_ordinal)` is the session's position in the worker
    /// grid; it joins the retry seed so concurrent sessions of one task draw
    /// independent backoff schedules instead of re-issuing in lockstep on a
    /// shared 429. The derivation stays a pure function of the run seed and
    /// the deterministic spawn order, so an identical run reproduces it.
    pub fn resolve_spec(
        &self,
        instruction: &str,
        worker: usize,
        session_ordinal: u64,
    ) -> Result<Arc<AgentSpec>> {
        let agent = self.agent.as_ref();
        let mut spec = presets::resolve(
            agent.preset,
            agent.limits.model_calls,
            instruction,
            agent.delegation.is_some(),
        )
        .map_err(|error| anyhow!("resolving agent preset {:?}: {error}", agent.preset))?;
        let spec_mut = Arc::make_mut(&mut spec);
        spec_mut.sampling = SamplingSpec {
            temperature: Some(agent.sampling.temperature),
            max_output_tokens: Some(agent.sampling.max_output_tokens),
        };
        spec_mut.trajectory = agent.trajectory;
        spec_mut.model_retry = aiperf_core::model::agent::spec::ModelRetryPolicy {
            max_attempts: agent
                .retry
                .as_ref()
                .map_or(NonZeroU32::MIN, |retry| retry.max_attempts),
            // The session identity joins the run seed and instruction (the
            // design's "independently of request identities" stands: request
            // UUIDs remain random and unmixed).
            seed: aiperf_core::rng::derive_seed_parts(&[
                b"agent.model_retry\0",
                &self.retry_seed.to_be_bytes(),
                instruction.as_bytes(),
                &(worker as u64).to_be_bytes(),
                &session_ordinal.to_be_bytes(),
            ]),
        };
        if let Some(wall_seconds) = agent.limits.wall_time_seconds {
            spec_mut.limits.wall_time_ns = NonZeroU64::new(seconds_to_ns(wall_seconds)?.max(1));
        }
        if let Some(timeout_seconds) = agent.limits.command_timeout_seconds {
            spec_mut.limits.command_timeout_ns =
                NonZeroU64::new(seconds_to_ns(timeout_seconds)?.max(1)).ok_or_else(|| {
                    anyhow!("agent.limits.command_timeout_seconds is out of range")
                })?;
        }
        if let Some(context_tokens) = agent.limits.context_tokens {
            spec_mut.limits.context_tokens = NonZeroU32::new(context_tokens);
            // Context projection is an explicit policy, never an implicit
            // byte/history narrowing. The provider receives full history.
        }
        // Harbor terminus_2's summarization policy knobs (enable_summarize /
        // proactive_summarization_threshold): authored values override the
        // preset defaults; 0 disables the proactive trigger, which the
        // nonzero core type expresses as absent.
        if let Some(enable) = agent.limits.enable_summarize {
            spec_mut.limits.enable_summarize = enable;
        }
        if let Some(threshold) = agent.limits.proactive_summarization_threshold {
            spec_mut.limits.proactive_summarization_threshold = NonZeroU32::new(threshold);
        }
        if let Some(consecutive) = agent.limits.consecutive_format_errors {
            spec_mut.limits.consecutive_format_errors = Some(
                u8::try_from(consecutive)
                    .ok()
                    .and_then(std::num::NonZeroU8::new)
                    .ok_or_else(|| {
                        anyhow!("agent.limits.consecutive_format_errors must be in 1..=255")
                    })?,
            );
        }
        // Concurrency is an authored capability, not a free knob: the value
        // reaches the comparability key through the limits, so it is validated
        // against the harness's ceiling rather than silently clamped.
        if let Some(parallel) = agent.limits.max_parallel_tool_calls {
            let ceiling = aiperf_core::model::agent::spec::MAX_PARALLEL_TOOL_CALLS;
            spec_mut.limits.max_parallel_tool_calls = u8::try_from(parallel)
                .ok()
                .and_then(std::num::NonZeroU8::new)
                .filter(|value| usize::from(value.get()) <= ceiling)
                .ok_or_else(|| {
                    anyhow!("agent.limits.max_parallel_tool_calls must be between 1 and {ceiling}")
                })?;
        }
        if let Some(delegation) = &agent.delegation {
            spec_mut.limits.children = ChildLimits {
                max_live: delegation.max_live,
                max_total: delegation.max_total,
                max_depth: delegation.max_depth,
            };
            let mut child_limits = spec_mut.limits.clone();
            child_limits.model_calls = NonZeroU32::new(delegation.child_model_calls)
                .ok_or_else(|| anyhow!("agent.delegation.child_model_calls must be positive"))?;
            let AgentProgram::ToolLoop(program) = &mut spec_mut.program;
            program.delegation = Some(DelegationSpec { child_limits });
        }
        Ok(spec)
    }

    /// The sandbox every Docker session opens, or `None` for `kind: none`.
    pub fn environment_spec(&self) -> Option<ResolvedEnvironmentSpec> {
        let environment = &self.agent.environment;
        if environment.kind != AgentEnvironmentKind::Docker {
            return None;
        }
        Some(ResolvedEnvironmentSpec {
            image_platform: None,
            accelerators: Default::default(),
            image: environment.image.clone().unwrap_or_default(),
            workdir: environment
                .workdir
                .clone()
                .unwrap_or_else(|| DEFAULT_SANDBOX_WORKDIR.to_owned()),
            environment: Default::default(),
            secret_environment: Default::default(),
            network_lease: SEALED_NETWORK_LEASE.to_owned(),
            user: environment.user.clone(),
            // A zero Docker CPU value means no cap; positive quantities stay exact.
            cpus: environment
                .cpus_millis
                .and_then(std::num::NonZeroU32::new)
                .map(aiperf_core::host_probe::cpu::CpuLimit::from_millicores),
            memory_bytes: environment.memory_bytes,
            workspace: None,
        })
    }
}

/// Convert finite non-negative seconds to nanoseconds, refusing overflow.
pub fn seconds_to_ns(seconds: f64) -> Result<u64> {
    ensure!(
        seconds.is_finite() && seconds >= 0.0,
        "agent durations must be finite and non-negative, got {seconds}"
    );
    let nanos = (seconds * 1e9).round();
    ensure!(
        nanos <= u64::MAX as f64,
        "agent duration {seconds}s overflows the nanosecond clock"
    );
    Ok(nanos as u64)
}

/// One authored task line.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AuthoredTask {
    #[serde(default)]
    task_id: Option<String>,
    instruction: String,
}

/// Open the task file no-follow, refuse a non-regular target, and hand back
/// the opened file's metadata so the caller's size bound reads the opened
/// file rather than the pre-open stat (a swap-race oversized replacement is
/// refused before the read). The unix open holds `O_NOFOLLOW|O_NONBLOCK`, so
/// a path swapped after the caller's pre-open check fails at the open (a
/// symlink swap hits ELOOP) or is refused by the post-open regular-file check
/// instead of hanging (a FIFO swap opens nonblocking; `O_NONBLOCK` is a no-op
/// on a regular file). On non-unix that check→open swap window stays open for
/// both — the best-effort window the read-path precedents
/// (`open_regular_file`, `read_bounded_regular`) also carry.
fn open_task_file(path: &Path) -> Result<(std::fs::File, std::fs::Metadata)> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = options
        .open(path)
        .with_context(|| format!("opening agent task file {}", path.display()))?;
    let metadata = file
        .metadata()
        .with_context(|| format!("inspecting opened agent task file {}", path.display()))?;
    ensure!(
        metadata.is_file(),
        "agent task file {} is not a regular file",
        path.display()
    );
    Ok((file, metadata))
}

fn read_task_file(path: &Path) -> Result<Vec<u8>> {
    // Refuse a symlinked or otherwise non-regular path before the open, on
    // every platform ("symlinked" names the final component; a symlinked
    // parent directory is followed, as in the read-path precedents): without
    // this check the non-unix open follows a final-component symlink, and on
    // unix a FIFO at the task path blocks the open before the post-open
    // check could run.
    let metadata = std::fs::symlink_metadata(path)
        .with_context(|| format!("inspecting agent task file {}", path.display()))?;
    ensure!(
        metadata.file_type().is_file(),
        "agent task file {} is not a regular file",
        path.display()
    );
    let (file, metadata) = open_task_file(path)?;
    ensure!(
        metadata.len() <= MAX_AGENT_TASK_FILE_BYTES,
        "agent task file {} exceeds {MAX_AGENT_TASK_FILE_BYTES} bytes",
        path.display()
    );
    let mut bytes = Vec::new();
    file.take(MAX_AGENT_TASK_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .with_context(|| format!("reading agent task file {}", path.display()))?;
    ensure!(
        bytes.len() as u64 <= MAX_AGENT_TASK_FILE_BYTES,
        "agent task file {} exceeds {MAX_AGENT_TASK_FILE_BYTES} bytes",
        path.display()
    );
    Ok(bytes)
}

fn parse_agent_tasks(bytes: &[u8]) -> Result<Vec<AgentTaskEntry>> {
    let text = std::str::from_utf8(bytes).context("the task file is not UTF-8")?;
    let mut tasks = Vec::new();
    let mut ids = BTreeSet::new();
    for (index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let authored: AuthoredTask = serde_json::from_str(line)
            .with_context(|| format!("line {}: not an agent task object", index + 1))?;
        ensure!(
            !authored.instruction.trim().is_empty(),
            "line {}: the instruction is empty",
            index + 1
        );
        let task_id = authored
            .task_id
            .unwrap_or_else(|| format!("task-{}", tasks.len()));
        ensure!(
            !task_id.is_empty(),
            "line {}: the task_id is empty",
            index + 1
        );
        if !ids.insert(task_id.clone()) {
            bail!("line {}: duplicate task_id {task_id:?}", index + 1);
        }
        ensure!(
            tasks.len() < MAX_AGENT_TASKS,
            "the task file carries more than {MAX_AGENT_TASKS} tasks"
        );
        tasks.push(AgentTaskEntry {
            task_id,
            instruction: authored.instruction,
        });
    }
    ensure!(!tasks.is_empty(), "the task file contains no tasks");
    Ok(tasks)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn echo_agent() -> Agent {
        serde_json::from_value(serde_json::json!({
            "kind": "native",
            "preset": "echo",
            "limits": { "model_calls": 4, "wall_time_seconds": 30.0 },
            "sampling": { "temperature": 0.25, "max_output_tokens": 64 },
            "environment": { "kind": "none", "allow_docker": false },
            "trajectory": "off",
            "delegation": null
        }))
        .expect("the echo agent block decodes")
    }

    #[test]
    fn task_lines_parse_with_positional_ids_and_refuse_duplicates() {
        let tasks = parse_agent_tasks(
            b"{\"instruction\":\"a\"}\n\n{\"task_id\":\"x\",\"instruction\":\"b\"}\n",
        )
        .expect("two tasks parse");
        assert_eq!(
            tasks,
            vec![
                AgentTaskEntry {
                    task_id: "task-0".into(),
                    instruction: "a".into()
                },
                AgentTaskEntry {
                    task_id: "x".into(),
                    instruction: "b".into()
                },
            ]
        );
        parse_agent_tasks(b"{\"task_id\":\"x\",\"instruction\":\"a\"}\n{\"task_id\":\"x\",\"instruction\":\"b\"}\n")
            .expect_err("duplicate ids are refused");
        parse_agent_tasks(b"{\"instruction\":\"a\",\"extra\":1}\n")
            .expect_err("unknown task fields are refused");
        parse_agent_tasks(b"\n\n").expect_err("an empty corpus is refused");
        parse_agent_tasks(b"{\"instruction\":\"  \"}\n")
            .expect_err("blank instructions are refused");
    }

    #[test]
    fn task_positions_partition_the_worker_grid() {
        let plan = AgentTaskPlan::new(
            echo_agent(),
            (0..5)
                .map(|index| AgentTaskEntry {
                    task_id: format!("t{index}"),
                    instruction: "do".into(),
                })
                .collect(),
            None,
        )
        .expect("the plan builds");
        let walk = |worker| {
            (0..3)
                .map(|ordinal| plan.task_for(worker, 2, ordinal).task_id.clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(walk(0), ["t0", "t2", "t4"]);
        assert_eq!(walk(1), ["t1", "t3", "t0"]);
    }

    #[test]
    fn spec_resolution_applies_the_authored_policy() {
        let plan = AgentTaskPlan::new(
            echo_agent(),
            vec![AgentTaskEntry {
                task_id: "t".into(),
                instruction: "do".into(),
            }],
            None,
        )
        .expect("the plan builds");
        let spec = plan.resolve_spec("do", 0, 0).expect("the spec resolves");
        assert_eq!(spec.limits.model_calls.get(), 4);
        assert_eq!(spec.sampling.max_output_tokens, Some(64));
        assert_eq!(
            spec.trajectory,
            aiperf_core::model::agent::spec::TrajectoryMode::Off
        );
        assert_eq!(
            spec.limits.wall_time_ns.map(NonZeroU64::get),
            Some(30_000_000_000)
        );
        assert!(plan.environment_spec().is_none());
    }

    #[test]
    fn retry_seed_spreads_across_sessions_of_one_task_and_stays_deterministic() {
        let plan = AgentTaskPlan::new(
            echo_agent(),
            vec![AgentTaskEntry {
                task_id: "t".into(),
                instruction: "do".into(),
            }],
            None,
        )
        .expect("the plan builds");
        let seed_of = |worker, ordinal| {
            plan.resolve_spec("do", worker, ordinal)
                .expect("the spec resolves")
                .model_retry
                .seed
        };
        // Identical inputs reproduce the same schedule.
        assert_eq!(seed_of(0, 3), seed_of(0, 3));
        // Concurrent sessions of one task — distinct grid positions — draw
        // distinct jitter seeds.
        let distinct: std::collections::BTreeSet<u64> = [(0_usize, 0_u64), (1, 0), (0, 1), (1, 1)]
            .into_iter()
            .map(|(worker, ordinal)| seed_of(worker, ordinal))
            .collect();
        assert_eq!(distinct.len(), 4, "session identities must spread the seed");
    }

    #[test]
    fn docker_without_an_environment_source_is_refused() {
        let mut agent = echo_agent();
        agent.preset = aiperf_core::model::agent::spec::AgentPresetId::AiperfShellV1;
        agent.environment.kind = AgentEnvironmentKind::Docker;
        agent.environment.allow_docker = true;
        agent.environment.image = Some("swe:test".into());
        let error = AgentTaskPlan::new(
            agent,
            vec![AgentTaskEntry {
                task_id: "t".into(),
                instruction: "do".into(),
            }],
            None,
        )
        .expect_err("docker needs the injected environment source");
        assert!(error.to_string().contains("Docker agent environment"));
    }

    fn write_task_file(dir: &Path, name: &str) -> std::path::PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, "{\"instruction\":\"a\"}\n").expect("write the task file");
        path
    }

    #[test]
    fn task_file_read_loads_the_honest_regular_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_task_file(dir.path(), "tasks.jsonl");
        let tasks = AgentTaskSourceSnapshot::acquire(&path)
            .expect("a regular task file loads")
            .tasks
            .to_vec();
        assert_eq!(
            tasks,
            vec![AgentTaskEntry {
                task_id: "task-0".into(),
                instruction: "a".into()
            }]
        );
    }

    #[test]
    fn admitted_task_snapshot_keeps_exact_bytes_and_redacts_debug() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tasks.jsonl");
        let original = b"{\"instruction\":\"sensitive-source-instruction\"}\n\n";
        std::fs::write(&path, original).unwrap();
        let snapshot = AgentTaskSourceSnapshot::acquire(&path).unwrap();
        std::fs::write(&path, b"{\"instruction\":\"replacement\"}\n").unwrap();
        let mut copied = Vec::new();
        snapshot.write_to(&mut copied).unwrap();
        assert_eq!(copied, original);
        assert_eq!(snapshot.task_count(), 1);
        assert!(!format!("{snapshot:?}").contains("sensitive-source-instruction"));
        let plan = AgentTaskPlan::from_source(echo_agent(), snapshot, None).unwrap();
        assert_eq!(
            plan.task_for(0, 1, 0).instruction,
            "sensitive-source-instruction"
        );
        assert!(plan.source_snapshot().is_some());
    }

    #[cfg(unix)]
    #[test]
    fn task_file_open_refuses_a_symlink_swap_after_regular_precheck() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_task_file(dir.path(), "tasks.jsonl");
        let other = write_task_file(dir.path(), "other.jsonl");
        assert!(
            std::fs::symlink_metadata(&path)
                .unwrap()
                .file_type()
                .is_file()
        );
        std::fs::remove_file(&path).unwrap();
        std::os::unix::fs::symlink(&other, &path).unwrap();
        let error = open_task_file(&path).expect_err("no-follow open refuses the swapped source");
        assert_eq!(
            error
                .root_cause()
                .downcast_ref::<std::io::Error>()
                .and_then(|error| error.raw_os_error()),
            Some(libc::ELOOP)
        );
    }

    #[test]
    fn task_file_read_refuses_a_missing_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        let error = AgentTaskSourceSnapshot::acquire(&dir.path().join("absent.jsonl"))
            .expect_err("a missing task file is refused");
        assert!(
            format!("{error:#}").contains("inspecting agent task file"),
            "the refusal names the pre-open inspection: {error:#}"
        );
    }

    // Pins the refusal class on every platform. On unix the post-open
    // metadata check would refuse a directory even without the pre-open
    // check; the missing-path, symlinked-path and FIFO tests are what pin
    // the pre-open phase there.
    #[test]
    fn task_file_read_refuses_a_directory() {
        let dir = tempfile::tempdir().expect("tempdir");
        let error =
            AgentTaskSourceSnapshot::acquire(dir.path()).expect_err("a directory is refused");
        assert!(
            format!("{error:#}").contains("is not a regular file"),
            "the refusal names the regular-file rule: {error:#}"
        );
    }

    // Windows cannot create a symlink without privilege, so the no-follow
    // proofs run on unix; the pre-open check they exercise is shared code.
    #[cfg(unix)]
    #[test]
    fn task_file_read_refuses_a_symlinked_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = write_task_file(dir.path(), "real.jsonl");
        let link = dir.path().join("linked.jsonl");
        std::os::unix::fs::symlink(&target, &link).expect("symlink");
        let error =
            AgentTaskSourceSnapshot::acquire(&link).expect_err("a symlinked task file is refused");
        assert!(
            format!("{error:#}").contains("is not a regular file"),
            "the refusal names the regular-file rule: {error:#}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn task_file_read_refuses_a_fifo_without_hanging() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let dir = tempfile::tempdir().expect("tempdir");
        let fifo = dir.path().join("fifo.jsonl");
        let path = CString::new(fifo.as_os_str().as_bytes()).expect("the fifo path");
        // SAFETY: `path` is a borrowed NUL-terminated path that outlives the
        // call; 0o600 keeps the node owner-only.
        let status = unsafe { libc::mkfifo(path.as_ptr(), 0o600) };
        assert_eq!(status, 0, "mkfifo: {}", std::io::Error::last_os_error());
        let (sender, receiver) = std::sync::mpsc::channel();
        let reading = fifo.clone();
        std::thread::spawn(move || {
            let _ = sender.send(AgentTaskSourceSnapshot::acquire(&reading).map(|_| ()));
        });
        let outcome = receiver
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("a FIFO at the task path fails before the open can block");
        let error = outcome.expect_err("a FIFO is refused");
        assert!(
            format!("{error:#}").contains("is not a regular file"),
            "the refusal names the regular-file rule: {error:#}"
        );
    }

    // The pre-open check refuses a planted FIFO; a regular→FIFO swap after
    // the check reaches the production open, which is what this pins: a FIFO
    // opens without blocking under the unix flags and the post-open
    // regular-file check refuses it. Dropping O_NONBLOCK from open_task_file
    // hangs this test's recv_timeout; dropping the pre-open check is pinned
    // by the task-file FIFO test above.
    #[cfg(unix)]
    #[test]
    fn unix_open_flags_refuse_a_swapped_fifo_without_blocking() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let dir = tempfile::tempdir().expect("tempdir");
        let fifo = dir.path().join("fifo.jsonl");
        let path = CString::new(fifo.as_os_str().as_bytes()).expect("the fifo path");
        // SAFETY: `path` is a borrowed NUL-terminated path that outlives the
        // call; 0o600 keeps the node owner-only.
        let status = unsafe { libc::mkfifo(path.as_ptr(), 0o600) };
        assert_eq!(status, 0, "mkfifo: {}", std::io::Error::last_os_error());
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = sender.send(open_task_file(&fifo).map(|_| ()));
        });
        let outcome = receiver
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the production open never blocks on a swapped-in FIFO");
        let error = outcome.expect_err("the opened FIFO is refused");
        assert!(
            format!("{error:#}").contains("is not a regular file"),
            "the refusal names the regular-file rule: {error:#}"
        );
    }
}
