// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Measurement non-interference harness for suite observation: the deterministic
//! fake-runtime suite runs three ways over identical inputs, in-process
//! through `run_eval_run` —
//!
//! 1. `off`: no observers (`progress`/`live` stay `None`, the status quo);
//! 2. `drained`: an [`ObservationAdapter`] over a [`BoundedObservationQueue`]
//!    a helper thread drains continuously (the realistic serving shape minus
//!    the network);
//! 3. `stalled`: the same adapter over a queue that is never drained, so the
//!    run pushes the 4096-capacity queue into its coalesce/drop overflow path
//!    (the "disconnect slow clients rather than backpressure execution"
//!    worst case). The fixture's per-session model-call count is
//!    sized so total emissions exceed capacity.
//!
//! Hard gates:
//!
//! - `results.jsonl` bytes are identical across every arm and repetition
//!   (result rows carry outcomes only — no timestamps or digests).
//! - `journal.jsonl` is identical across every arm and repetition once the
//!   `trajectory_sha256` fields are redacted. Raw journal bytes cannot be
//!   identical across *any* two executions — even observer-off versus
//!   observer-off — because each trial worker seals its trajectory with
//!   real-clock timestamps (`HarborWorker` builds its own `RealClock`), and
//!   the journal embeds that digest. The harness proves the divergence is
//!   *exactly* those fields and nothing else, so observation provably adds
//!   zero divergence beyond inherent run-to-run nondeterminism.
//!
//! Determinism scaffolding: the suite's injected scheduler clock is a frozen
//! `SimClock` (the pattern `eval-scheduler`'s own observer byte-identity test
//! establishes), trials run at concurrency 1 so journal order cannot depend
//! on host scheduling, one shared mock server gives every arm the same
//! endpoint URL, and all arms share ONE built plan — `plan_document` draws a
//! fresh OS-RNG `report_hash_key` per call, so a rebuilt plan would diverge
//! for observer-independent reasons.
//!
//! Wall time, process CPU, RSS and per-trial record latencies are *recorded*
//! per arm-repetition, never asserted against absolute bounds: this is not a
//! real-clock gate, so it does not need the quiet-host serial timing tier;
//! arms run interleaved and serially inside one test to decorrelate drift.
//!
//! The stalled arm asserts the overflow path actually fired (full queue plus
//! coalesced or dropped observations), so non-interference under pressure is
//! proven, not assumed.

#![cfg(all(target_os = "linux", feature = "fake-container-runtime"))]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use aiperf_eval::capture::run_config::EvalRunConfig;
use aiperf_eval::execution::task::harbor::{BoundHarborTask, TaskManifest};
use aiperf_eval::model::observe::bounds::PROJECTION_QUEUE_CAPACITY;
use aiperf_eval::model::observe::identity::ObservationEpoch;
use aiperf_eval::model::observe::sink::BoundedObservationQueue;
use aiperf_eval::model::wire::policy::PhaseNetwork;
use aiperf_eval::runs::scheduler::driver::EvalRunHooks;
use aiperf_eval::runs::scheduler::observe::ObservationAdapter;
use aiperf_eval::runs::scheduler::trial_worker::{DriverSelection, ProviderSelection};
use aiperf_eval::runs::scheduler::{EvalRunServices, HostCapacity, plan_document, run_eval_run};
use aiperf_eval::runs::trial::fake::{FakeContainerState, FakeScript};
use aiperf_workloads::agent::admission::{AdmissionPolicy, AdmissionProbe};
use serde_json::{Value, json};
use sha2::Digest as _;

use crate::common::{AIPerfHarness, MockServerConfig};

/// The scripted agent's command: the fake image starts with
/// `answer.txt = 41`; writing 42 satisfies every member's verifier.
const GOLD: &str = "write answer.txt 42";

/// Members × profiles = 4 trials; with [`COMMANDS_PER_SESSION`] model calls
/// per trial the suite emits ~26.5k observation envelopes at full payload
/// richness (measured 26,491 per run, ~6 per settled call), well past the
/// 4096 queue capacity the stalled arm must overflow. Envelope volume is
/// model-call dominated, so the sizing favors few trials with many calls:
/// measured per-call cost (~20 ms streaming against the fast mock) sets the
/// gate's floor.
const MEMBERS: usize = 2;
const PROFILES: [&str; 2] = ["a", "b"];
/// Scripted bash commands per agent session (one model call each, plus the
/// closing call): the live observer emits several envelopes per call, which
/// is what overflows the stalled queue.
const COMMANDS_PER_SESSION: usize = 1100;
/// Interleaved repetitions per arm (rep-major round-robin decorrelates host
/// drift across arms).
const REPS_PER_ARM: usize = 3;

/// The fixture sizing: the committed constants, overridable by environment
/// only for local development iterations (the anchored gate runs the
/// defaults).
fn sizing() -> (usize, usize, usize) {
    let knob = |key: &str, default: usize| {
        std::env::var(key)
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(default)
    };
    (
        knob("AIPERF_EVAL_INTERFERENCE_MEMBERS", MEMBERS),
        knob("AIPERF_EVAL_INTERFERENCE_COMMANDS", COMMANDS_PER_SESSION),
        knob("AIPERF_EVAL_INTERFERENCE_REPS", REPS_PER_ARM),
    )
}

/// The observation arm under test.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Observer {
    /// No observers attached (status quo).
    Off,
    /// Adapter over a continuously drained queue.
    Drained,
    /// Adapter over a queue that is never drained (overflow path).
    Stalled,
}

impl Observer {
    const ALL: [Observer; 3] = [Observer::Off, Observer::Drained, Observer::Stalled];

    fn label(self) -> &'static str {
        match self {
            Observer::Off => "off",
            Observer::Drained => "drained",
            Observer::Stalled => "stalled",
        }
    }
}

/// Builds the eval config: a native shell-preset agent over the endpoint
/// driver against the shared mock, frozen scheduling (concurrency 1),
/// pinned seed, and a model-call limit above the scripted call count.
fn config(mock_url: &str, members: &[String], commands: usize) -> EvalRunConfig {
    let profiles: serde_json::Map<String, Value> = PROFILES
        .iter()
        .map(|id| {
            (
                (*id).to_owned(),
                json!({ "urls": [format!("{mock_url}/v1")], "model": "fixture-model", "streaming": true }),
            )
        })
        .collect();
    let config: EvalRunConfig = serde_json::from_value(json!({
        "schema": "aiperf.eval/1",
        "dataset": {
            "kind": "harbor", "lock": "/unused/lock.json",
            "max_source_bytes": 1048576, "max_source_entries": 2048, "tasks": members
        },
        "endpoint_profiles": profiles,
        "agent": {
            "kind": "native", "preset": "aiperf-shell-v1",
            "limits": { "model_calls": (commands + 16) as u32, "wall_time_seconds": 600.0 },
            "sampling": { "temperature": 0.0, "max_output_tokens": 64 }
        },
        "sandbox": { "verify": "fresh", "verifier_egress": "none" },
        "run": { "seed": 7, "concurrency": { "trials": 1 } }
    }))
    .expect("config parses");
    config.validate().expect("config validates");
    config
}

/// One synthetic member whose verifier expects `answer.txt` = 42, carrying
/// the fixture lock's digest (mirrors `eval-scheduler`'s fault-matrix fixture).
fn task_with_lock(name: &str, lock_sha256: &str) -> BoundHarborTask {
    let root = tempfile::tempdir().expect("tempdir");
    fs::create_dir(root.path().join("environment")).unwrap();
    fs::create_dir(root.path().join("tests")).unwrap();
    fs::write(
        root.path().join("environment/fake-image.json"),
        serde_json::to_vec(&json!({ "task": name, "files": { "answer.txt": "41" } })).unwrap(),
    )
    .unwrap();
    fs::write(root.path().join("tests/test.sh"), "#!/bin/sh\n").unwrap();
    fs::write(
        root.path().join("tests/fake-expect.json"),
        br#"{"answer.txt":"42"}"#,
    )
    .unwrap();
    let digest = ArtifactDigest::from_bytes(name.as_bytes());
    BoundHarborTask::synthetic(
        TaskManifest {
            name: name.to_owned(),
            ordinal: 0,
            dataset_name: "fake-dataset".to_owned(),
            lock_sha256: lock_sha256.to_owned(),
            selection_sha256: "2".repeat(64),
            harbor_sha256: "3".repeat(64),
            source_digest: digest.clone(),
            normalized_package_digest: digest,
            workdir: "/testbed".to_owned(),
            user: None,
            verifier_user: None,
            environment: BTreeMap::new(),
            verifier_environment: BTreeMap::new(),
            resources: None,
            agent_network: PhaseNetwork::NoNetwork,
            verifier_network: PhaseNetwork::NoNetwork,
            agent_timeout: None,
            verifier_timeout: None,
        },
        &format!("fix {name}"),
        root,
    )
}

/// A minimal valid Harbor dataset lock covering `names` (suite runs publish
/// `dataset.lock.json` unconditionally; the parsed digest must match the
/// plan's declared lock digest). Written once per fixture so every arm and
/// repetition shares one lock path and the plan digest is stable.
fn write_fixture_lock(root: &Path, names: &[String]) -> (PathBuf, String) {
    let tasks: Vec<Value> = names
        .iter()
        .map(|name| {
            json!({
                "name": name,
                "git_url": "https://example.invalid/observe-interference/tasks.git",
                "git_commit_id": "b".repeat(40),
                "path": format!("tasks/{name}"),
            })
        })
        .collect();
    let registry = serde_json::to_vec(&json!([{
        "name": "observe-interference",
        "version": "1.0",
        "description": "observation non-interference fixture",
        "tasks": tasks,
    }]))
    .unwrap();
    let metadata = aiperf_eval::source::import::resolve_metadata_lock(
        &registry,
        "https://example.invalid/observe-interference/registry.git",
        &"a".repeat(40),
        "observe-interference",
        "1.0",
    )
    .expect("fixture registry metadata resolves");
    let members: Vec<aiperf_eval::model::wire::import::HarborDatasetMemberV1> = names
        .iter()
        .enumerate()
        .map(|(ordinal, name)| {
            let digest = ArtifactDigest::from_bytes(name.as_bytes());
            aiperf_eval::model::wire::import::HarborDatasetMemberV1 {
                ordinal: ordinal as u32,
                name: name.clone(),
                harbor_sha256: "3".repeat(64),
                source_digest: digest.clone(),
                normalized_package_digest: digest,
            }
        })
        .collect();
    let members_bytes = serde_json::to_vec(&members).unwrap();
    let mut hash = sha2::Sha256::new();
    hash.update(b"aiperf:harbor-dataset-lock-v1\0");
    hash.update(metadata.digest_sha256().as_bytes());
    // The lock digest frames the serialized members' byte length, not the
    // member count (`compute_digest` hashes the encoded vector's length).
    hash.update((members_bytes.len() as u64).to_be_bytes());
    hash.update(&members_bytes);
    let lock_digest = format!("{:x}", hash.finalize());
    let lock_json = serde_json::to_vec_pretty(&json!({
        "schema": "harbor-dataset-lock-v1",
        "metadata": metadata,
        "members": members,
        "digest_sha256": lock_digest,
    }))
    .unwrap();
    // The fixture lock must pass the same offline validation the run path uses.
    let parsed = aiperf_eval::model::wire::import::HarborDatasetLockV1::from_json_bytes(&lock_json)
        .expect("fixture lock validates offline");
    assert_eq!(parsed.digest_sha256(), lock_digest);
    let path = root.join("dataset.lock.json");
    fs::write(&path, &lock_json).unwrap();
    (path, lock_digest)
}

/// Binds every member as a synthetic task keyed by its canonical execution id.
fn bound_tasks(
    names_and_ordinals: &[(String, u32)],
    lock_sha256: &str,
) -> BTreeMap<String, BoundHarborTask> {
    let tasks = names_and_ordinals
        .iter()
        .map(|(name, ordinal)| {
            let mut task = task_with_lock(name, lock_sha256);
            task.manifest.ordinal = *ordinal;
            task
        })
        .collect::<Vec<_>>();
    let ids = aiperf_eval::model::wire::task::identity::execution_task_ids(
        tasks
            .iter()
            .map(|task| (task.manifest.name.as_str(), task.manifest.ordinal)),
    );
    let count = ids.len();
    let keyed = ids.into_iter().zip(tasks).collect::<BTreeMap<_, _>>();
    assert_eq!(keyed.len(), count, "execution ids are distinct");
    keyed
}

/// The shared fixture: one mock URL, one lock path and ONE plan shared by
/// every arm and repetition. A rebuilt plan would differ without any
/// observation: `EvalRunPlanDocument.report_hash_key` is 32 OS-RNG bytes per
/// `plan_document` call. Tasks are rebuilt per run (a run consumes them;
/// member content digests are name-derived, so rebuilt task sets satisfy the
/// shared plan's validation).
struct Fixture {
    root: tempfile::TempDir,
    names: Vec<String>,
    lock_sha256: String,
    plan: aiperf_eval::runs::scheduler::plan::EvalRunPlanDocument,
}

impl Fixture {
    fn new(mut config: EvalRunConfig) -> Self {
        let names = match &config.dataset {
            aiperf_eval::capture::run_config::DatasetConfig::Harbor { tasks, .. } => tasks.clone(),
            _ => unreachable!("the fixture config is Harbor"),
        };
        let root = tempfile::tempdir().expect("tempdir");
        let (path, digest) = write_fixture_lock(root.path(), &names);
        let aiperf_eval::capture::run_config::DatasetConfig::Harbor { lock, .. } =
            &mut config.dataset
        else {
            unreachable!()
        };
        *lock = path;
        let names_and_ordinals: Vec<(String, u32)> = names
            .iter()
            .enumerate()
            .map(|(ordinal, name)| (name.clone(), u32::try_from(ordinal).unwrap()))
            .collect();
        let tasks = bound_tasks(&names_and_ordinals, &digest);
        let ordered: Vec<&BoundHarborTask> = tasks.values().collect();
        let plan = plan_document(config, &ordered).expect("plan");
        Self {
            root,
            names,
            lock_sha256: digest,
            plan,
        }
    }

    fn tasks(&self) -> BTreeMap<String, BoundHarborTask> {
        let names_and_ordinals: Vec<(String, u32)> = self
            .names
            .iter()
            .enumerate()
            .map(|(ordinal, name)| (name.clone(), u32::try_from(ordinal).unwrap()))
            .collect();
        bound_tasks(&names_and_ordinals, &self.lock_sha256)
    }

    fn plan(&self) -> aiperf_eval::runs::scheduler::plan::EvalRunPlanDocument {
        self.plan.clone()
    }

    fn run_dir(&self, name: &str) -> PathBuf {
        self.root.path().join(name)
    }
}

/// Fake-provider services over the endpoint driver, with a frozen scheduler
/// clock (deterministic journal `at_ns`), fixed host capacity
/// (host-independent pool resolution) and a breaker that never trips (no
/// faults are injected).
fn endpoint_services(state: &Arc<FakeContainerState>) -> EvalRunServices {
    let probe_state = state.clone();
    let probe: AdmissionProbe = Box::new(move || {
        let state = probe_state.clone();
        Box::pin(async move { state.is_healthy() })
    });
    EvalRunServices {
        node_records: None,
        provider: ProviderSelection::Fake(state.clone()),
        driver: DriverSelection::Endpoint,
        probes: vec![probe],
        breaker: AdmissionPolicy {
            failure_threshold: 1000,
            window_ns: 60_000_000_000,
            probe_interval_ns: 20_000_000,
        },
        host: HostCapacity {
            cpu_millis: 64_000,
            memory_bytes: 1 << 40,
            max_trial_slots: None,
        },
        sweeper: None,
        clock: Rc::new(SimClock::new()) as Rc<dyn Clock>,
        admission: None,
        budget_pauses: None,
        endpoint_secrets: None,
        hooks: EvalRunHooks::default(),
        progress: None,
        live: None,
        capture_playback: false,
    }
}

/// Process RSS (VmRSS) and high-water mark (VmHWM), in KiB.
fn rss_kib() -> (u64, u64) {
    let status = fs::read_to_string("/proc/self/status").expect("/proc/self/status");
    let field = |key: &str| {
        status
            .lines()
            .find(|line| line.starts_with(key))
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|value| value.parse().ok())
            .unwrap_or(0)
    };
    (field("VmRSS:"), field("VmHWM:"))
}

/// Process CPU (utime + stime) in clock ticks.
fn cpu_ticks() -> u64 {
    let stat = fs::read_to_string("/proc/self/stat").expect("/proc/self/stat");
    // Fields after the closing parenthesis of comm start at field 3.
    let after = stat.rsplit_once(')').expect("stat comm").1;
    let fields: Vec<&str> = after.split_whitespace().collect();
    fields[11].parse::<u64>().expect("utime") + fields[12].parse::<u64>().expect("stime")
}

/// Per-trial latency from the run's own records: each augmented
/// `records/<profile>.jsonl` row carries `task_id`/`repetition`; the trial's
/// latency is the sum of its rows' `metrics.request_latency` values.
fn trial_latencies_ms(run_dir: &Path) -> BTreeMap<String, f64> {
    let mut trials: BTreeMap<String, f64> = BTreeMap::new();
    for profile in PROFILES {
        let path = run_dir.join(format!("records/{profile}.jsonl"));
        let raw = fs::read_to_string(&path).expect("profile records");
        for line in raw.lines() {
            let row: Value = serde_json::from_str(line).expect("a record row");
            let key = format!(
                "{}/{}/rep-{}",
                profile,
                row["task_id"].as_str().unwrap(),
                row["repetition_index"]
            );
            *trials.entry(key).or_default() += row["metrics"]["request_latency"]["value"]
                .as_f64()
                .unwrap_or(0.0);
        }
    }
    trials
}

/// Logical bytes by artifact kind, sampled after execution and before cleanup.
///
/// Keyed on the path relative to the run root rather than the bare filename:
/// the split this test depends on is retired (`trials/`) versus retained
/// (everything else), and a filename-only key cannot show it. It also cannot
/// match the eval records, which are written as `records/<profile>.jsonl`.
fn artifact_bytes(run_dir: &Path) -> BTreeMap<String, u64> {
    let mut bytes = BTreeMap::new();
    let mut pending = vec![run_dir.to_owned()];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(dir).expect("artifact directory") {
            let entry = entry.expect("artifact entry");
            let metadata = entry.metadata().expect("artifact metadata");
            if metadata.is_dir() {
                pending.push(entry.path());
            } else if metadata.is_file() {
                // Content-addressed blobs have thousands of distinct names;
                // count their bytes without turning this report into an inventory.
                let relative = entry
                    .path()
                    .strip_prefix(run_dir)
                    .expect("artifact under run root")
                    .to_owned();
                let kind = relative
                    .to_str()
                    .map(|relative| {
                        // `trials/` is the retired set; `records/<profile>.jsonl`
                        // and the run-root journals are what survives.
                        if relative.starts_with("trials/") {
                            "trials".to_owned()
                        } else if relative.starts_with("records/") {
                            "records".to_owned()
                        } else if matches!(
                            relative,
                            "journal.jsonl" | "results.jsonl" | "trajectory.jsonl"
                        ) {
                            relative.to_owned()
                        } else {
                            "other".to_owned()
                        }
                    })
                    .unwrap_or_else(|| "non-utf8".to_owned());
                *bytes.entry(kind).or_default() += metadata.len();
            }
        }
    }
    bytes
}

/// One arm-repetition's recorded measurements (recorded, never gated).
struct ArmSample {
    arm: &'static str,
    rep: usize,
    wall_ns: u128,
    cpu_ticks: u64,
    rss_before_kib: u64,
    rss_after_kib: u64,
    vmhwm_kib: u64,
    journal_sha256: String,
    results_sha256: String,
    plan_digest: String,
    /// Includes full trial captures, before they are retired between arms.
    artifact_bytes: BTreeMap<String, u64>,
    /// Per-trial total model-call latency from the run's records.
    trial_latency_ms: BTreeMap<String, f64>,
    /// Envelopes the adapter emitted into the queue (drained arm: drained
    /// total; stalled arm: queued + dropped + coalesced at run end).
    envelopes: u64,
    queue_len_end: u64,
    queue_dropped: u64,
    queue_coalesced: u64,
}

impl ArmSample {
    fn to_json(&self) -> Value {
        json!({
            "arm": self.arm,
            "rep": self.rep,
            "wall_ms": self.wall_ns as f64 / 1e6,
            "cpu_ticks": self.cpu_ticks,
            "rss_before_kib": self.rss_before_kib,
            "rss_after_kib": self.rss_after_kib,
            "rss_delta_kib": self.rss_after_kib as i64 - self.rss_before_kib as i64,
            "vmhwm_kib": self.vmhwm_kib,
            "journal_sha256": self.journal_sha256,
            "results_sha256": self.results_sha256,
            "plan_digest": self.plan_digest,
            "artifact_bytes": self.artifact_bytes,
            "trial_latency_ms": self.trial_latency_ms,
            "envelopes": self.envelopes,
            "queue_len_end": self.queue_len_end,
            "queue_dropped": self.queue_dropped,
            "queue_coalesced": self.queue_coalesced,
        })
    }
}

/// Runs the fixture suite once under `observer`, recording measurements.
async fn run_once(fixture: &Fixture, observer: Observer, rep: usize, run_dir: &Path) -> ArmSample {
    let state = FakeContainerState::new(FakeScript::default());
    let mut services = endpoint_services(&state);
    let tasks = fixture.tasks();
    let plan = fixture.plan();
    let plan_digest = plan.digest().expect("plan digest");
    // The observation arms attach the production adapter over a bounded queue,
    // exactly as the serving edge does (minus the network).
    let queue = match observer {
        Observer::Off => None,
        Observer::Drained | Observer::Stalled => {
            let queue = Arc::new(BoundedObservationQueue::new());
            let adapter = Arc::new(ObservationAdapter::new(
                queue.clone(),
                format!("run-{plan_digest}"),
                ObservationEpoch(0),
            ));
            services.progress = Some(adapter.clone());
            services.live = Some(adapter);
            Some(queue)
        }
    };
    // The drained arm's helper: drain the queue on a helper thread (the
    // projection's role) until told to stop; counts every drained envelope.
    let stop = Arc::new(AtomicBool::new(false));
    let drained = Arc::new(AtomicU64::new(0));
    let drainer = match (observer, &queue) {
        (Observer::Drained, Some(queue)) => {
            let queue = queue.clone();
            let stop = stop.clone();
            let drained = drained.clone();
            Some(std::thread::spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    let batch = queue.drain();
                    drained.fetch_add(batch.len() as u64, Ordering::Relaxed);
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
            }))
        }
        _ => None,
    };
    let (rss_before, _) = rss_kib();
    let cpu_before = cpu_ticks();
    let start = Instant::now();
    let outcome = tokio::task::LocalSet::new()
        .run_until(run_eval_run(run_dir, plan, tasks, services))
        .await
        .expect("suite runs");
    let wall_ns = start.elapsed().as_nanos();
    let cpu_delta = cpu_ticks() - cpu_before;
    let (rss_after, vmhwm) = rss_kib();
    assert!(outcome.complete, "{:?}", outcome.counts);
    assert_eq!(state.live_containers(), 0, "every environment closed");
    stop.store(true, Ordering::Release);
    if let Some(drainer) = drainer {
        drainer.join().expect("drainer joins");
    }
    let (envelopes, queue_len_end, queue_dropped, queue_coalesced) = match &queue {
        Some(queue) => {
            // Read the depth first: `drain` empties the queue.
            let queued = queue.len() as u64;
            let dropped = queue.dropped_count();
            let coalesced = queue.coalesced_count();
            let emitted = match observer {
                Observer::Drained => drained.load(Ordering::Relaxed) + queued,
                _ => queued + dropped + coalesced,
            };
            (emitted, queued, dropped, coalesced)
        }
        None => (0, 0, 0, 0),
    };
    let journal = fs::read(run_dir.join("journal.jsonl")).expect("journal");
    let results = fs::read(run_dir.join("results.jsonl")).expect("results");
    ArmSample {
        arm: observer.label(),
        rep,
        wall_ns,
        cpu_ticks: cpu_delta,
        rss_before_kib: rss_before,
        rss_after_kib: rss_after,
        vmhwm_kib: vmhwm,
        journal_sha256: format!("{:x}", sha2::Sha256::digest(&journal)),
        results_sha256: format!("{:x}", sha2::Sha256::digest(&results)),
        plan_digest,
        artifact_bytes: artifact_bytes(run_dir),
        trial_latency_ms: trial_latencies_ms(run_dir),
        envelopes,
        queue_len_end,
        queue_dropped,
        queue_coalesced,
    }
}

/// Journal lines parsed in file order.
fn journal_lines(run_dir: &Path) -> Vec<Value> {
    fs::read_to_string(run_dir.join("journal.jsonl"))
        .expect("journal")
        .lines()
        .map(|line| serde_json::from_str(line).expect("a complete journal line"))
        .collect()
}

/// Collects the field paths where two JSON values differ (terminal fields
/// only; structural differences surface as their root path).
fn diff_paths(a: &Value, b: &Value, path: &str, out: &mut BTreeSet<String>) {
    if a == b {
        return;
    }
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            for key in x.keys().chain(y.keys()).collect::<BTreeSet<_>>() {
                match (x.get(key), y.get(key)) {
                    (Some(a), Some(b)) => diff_paths(a, b, &format!("{path}.{key}"), out),
                    _ => {
                        out.insert(format!("{path}.{key}"));
                    }
                }
            }
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
            for (index, (a, b)) in x.iter().zip(y).enumerate() {
                diff_paths(a, b, &format!("{path}[{index}]"), out);
            }
        }
        _ => {
            out.insert(path.to_owned());
        }
    }
}

/// A journal's canonical bytes with every `trajectory_sha256` value redacted:
/// the identity comparison that factors out real-clock trajectory sealing.
fn redacted_journal_bytes(run_dir: &Path) -> Vec<u8> {
    fn redact(value: &mut Value) {
        match value {
            Value::Object(map) => {
                for (key, value) in map.iter_mut() {
                    if key == "trajectory_sha256" {
                        *value = Value::Null;
                    } else {
                        redact(value);
                    }
                }
            }
            Value::Array(values) => values.iter_mut().for_each(redact),
            _ => {}
        }
    }
    let mut bytes = Vec::new();
    for mut line in journal_lines(run_dir) {
        redact(&mut line);
        bytes.extend_from_slice(&serde_json::to_vec(&line).unwrap());
        bytes.push(b'\n');
    }
    bytes
}

/// The measurement report's destination: `$AIPERF_EVAL_INTERFERENCE_REPORT_DIR`
/// when set (the owning run's reports directory), else the system temp dir.
fn report_path(name: &str) -> PathBuf {
    let dir = std::env::var_os("AIPERF_EVAL_INTERFERENCE_REPORT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

/// The three observation arms over the deterministic fake-runtime suite.
#[tokio::test]
async fn observer_arms_do_not_change_execution_artifacts() {
    let (members, commands, reps) = sizing();
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        chat_bash_script: true,
        chat_bash_script_commands: (0..commands).map(|_| GOLD.to_owned()).collect(),
        ..MockServerConfig::default()
    })
    .await;
    let names: Vec<String> = (0..members).map(|index| format!("m{index:02}")).collect();
    let fixture = Fixture::new(config(&harness.mock.url, &names, commands));

    let mut samples = Vec::new();
    for rep in 0..reps {
        for observer in Observer::ALL {
            let run_dir = fixture.run_dir(&format!("{}-{}", observer.label(), rep));
            let sample = run_once(&fixture, observer, rep, &run_dir).await;
            // Emit before retiring, not only in the final report. The report is
            // written after all nine arms; if the footprint grows again the run
            // dies on the quota inside an early arm and the report never
            // appears, leaving the same unexplained QuotaExceeded this change
            // exists to explain.
            let arm = sample.arm;
            eprintln!(
                "OBSERVE_ARTIFACT_BYTES arm={arm} rep={rep} bytes={:?}",
                sample.artifact_bytes
            );
            samples.push(sample);
            // Every arm still produces the full native capture inside its measured
            // window. Once sampled, the comparisons below only reread the journal
            // and results; retaining all nine trials/ trees also retains nine
            // copies of raw.jsonl's quadratic, full-history request payloads. Retire
            // those completed trees outside the measurement before the next arm.
            fs::remove_dir_all(run_dir.join("trials")).expect("retire completed trial artifacts");
            // Bound what survives retirement. Without this the reduction is
            // incidental: a new large artifact outside trials/ would grow the
            // retained set silently until the quota kills the run, which is the
            // failure this change removes. Generous against the ~13 MB per arm
            // measured after retirement, and far below the ~1.47 GB before it.
            const RETAINED_BYTES_BOUND: u64 = 100 * 1024 * 1024;
            let retained: u64 = artifact_bytes(&run_dir).values().sum();
            assert!(
                retained < RETAINED_BYTES_BOUND,
                "arm {arm} rep {rep} retains {retained} bytes after retiring trials/, \
                 over the {RETAINED_BYTES_BOUND}-byte bound; a large artifact is \
                 accumulating outside trials/ and will exhaust the runner"
            );
        }
    }

    // Artifact non-interference, computed first and reported before the
    // asserts fire so a gate failure still leaves the full measurements.
    let reference = &samples[0];
    assert_eq!(reference.arm, "off");
    let results_identical = samples
        .iter()
        .all(|sample| sample.results_sha256 == reference.results_sha256);
    let plans_identical = samples
        .iter()
        .all(|sample| sample.plan_digest == reference.plan_digest);
    // The journal's raw bytes may differ only in real-clock trajectory
    // digests — the same fields that differ between two observer-off runs.
    let reference_dir = fixture.run_dir("off-0");
    let reference_lines = journal_lines(&reference_dir);
    let reference_redacted = redacted_journal_bytes(&reference_dir);
    let mut divergent_fields = BTreeSet::new();
    let mut journal_counts_match = true;
    let mut redacted_identical = true;
    for sample in &samples {
        let run_dir = fixture.run_dir(&format!("{}-{}", sample.arm, sample.rep));
        let lines = journal_lines(&run_dir);
        journal_counts_match &= lines.len() == reference_lines.len();
        for (index, (a, b)) in reference_lines.iter().zip(&lines).enumerate() {
            diff_paths(a, b, &format!("[{index}]"), &mut divergent_fields);
        }
        redacted_identical &= redacted_journal_bytes(&run_dir) == reference_redacted;
    }
    let divergent_leaf_fields: BTreeSet<String> = divergent_fields
        .iter()
        .map(|path| path.rsplit('.').next().unwrap_or(path).to_owned())
        .collect();
    let divergence_is_trajectory_only = divergent_leaf_fields
        .iter()
        .all(|field| field == "trajectory_sha256");

    let report = json!({
        "suite": "fake-runtime endpoint driver, scripted mock bash",
        "arms": Observer::ALL.map(Observer::label),
        "reps_per_arm": reps,
        "members": members,
        "profiles": PROFILES,
        "commands_per_session": commands,
        "trials": members * PROFILES.len(),
        "queue_capacity": PROJECTION_QUEUE_CAPACITY,
        "identity": {
            "results_jsonl_identical_all_arms_reps": results_identical,
            "results_jsonl_sha256_all_arms_reps": reference.results_sha256,
            "plan_digest": reference.plan_digest,
            "plan_digest_stable": plans_identical,
            "journal_raw_sha256_by_arm_rep": samples
                .iter()
                .map(|sample| json!({"arm": sample.arm, "rep": sample.rep, "journal_sha256": sample.journal_sha256}))
                .collect::<Vec<_>>(),
            "journal_event_counts_match": journal_counts_match,
            "journal_divergent_field_count": divergent_fields.len(),
            "journal_divergent_fields": divergent_fields.clone(),
            "journal_divergence_is_trajectory_sha256_only": divergence_is_trajectory_only,
            "journal_identical_modulo_trajectory_sha256": redacted_identical,
        },
        "samples": samples.iter().map(ArmSample::to_json).collect::<Vec<_>>(),
    });
    let path = report_path("eval-observe-interference.json");
    let rendered = serde_json::to_string_pretty(&report).unwrap();
    fs::write(&path, &rendered).unwrap();
    // The full report also goes to stderr: on the remote cargo gate the job
    // log is the durable record (`--nocapture` surfaces it there).
    eprintln!("observation non-interference report: {}", path.display());
    eprintln!("{rendered}");

    // The hard gates.
    for sample in &samples {
        assert_eq!(
            sample.results_sha256, reference.results_sha256,
            "{} rep {}: results.jsonl bytes diverge under observation",
            sample.arm, sample.rep
        );
        assert_eq!(
            sample.plan_digest, reference.plan_digest,
            "the plan digest must be stable across arms and repetitions"
        );
    }
    assert!(
        journal_counts_match,
        "journal event count diverges under observation"
    );
    assert!(
        redacted_identical,
        "journal content diverges under observation beyond real-clock trajectory digests"
    );
    assert!(
        divergence_is_trajectory_only,
        "journal divergence must be real-clock trajectory digests alone: {divergent_fields:?}"
    );

    // The stalled arm provably exercised the bounded queue's overflow path:
    // full queue, and coalescing or drops recorded (typed gaps, never silent).
    for sample in samples.iter().filter(|sample| sample.arm == "stalled") {
        assert_eq!(
            sample.queue_len_end, PROJECTION_QUEUE_CAPACITY as u64,
            "the stalled queue filled to capacity"
        );
        assert!(
            sample.queue_dropped + sample.queue_coalesced > 0,
            "the stalled run exercised coalesce/drop (rep {})",
            sample.rep
        );
        assert!(
            sample.envelopes > PROJECTION_QUEUE_CAPACITY as u64,
            "the run emitted more envelopes than the queue holds: {}",
            sample.envelopes
        );
    }
    // The drained arm saw envelopes flow and the queue recovered by run end.
    // Its drop/coalesce counters are recorded, not gated: a helper thread on a
    // contended host can fall behind a burst past capacity, in which case the
    // bounded queue drops with typed gaps — the designed behavior — while the
    // artifact gates above still prove execution did not change.
    for sample in samples.iter().filter(|sample| sample.arm == "drained") {
        assert!(sample.envelopes > 0, "the drained arm observed envelopes");
        assert!(
            sample.queue_len_end < PROJECTION_QUEUE_CAPACITY as u64,
            "the drained queue recovered by run end (rep {})",
            sample.rep
        );
    }
}
