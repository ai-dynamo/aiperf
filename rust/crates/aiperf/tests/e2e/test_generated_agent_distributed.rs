// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `generated_agent` streams profile across worker groups, end to end
//! through `aiperf profile --worker-groups 2`.
//!
//! The profile has six trees on three stream slots with a fixed restart delay.
//! Worker group `g` of `G = 2` owns slots `s ≡ g (mod 2)` and with them the
//! trees `i` with `(i mod 3) ≡ g (mod 2)`. The tests read the merged
//! per-request export and assert:
//!
//! - the union of the groups' requests is exactly the single-group run's
//!   request set, each request once;
//! - every tree runs on one reactor, and the ownership key is the stream slot:
//!   each slot's chain keeps the profile's restart delay, and a fourth group
//!   over three slots is refused promptly at admission rather than left idle. `metadata.worker_id` is
//!   a reactor slot local to each group, so it cannot name the owner — see the
//!   comment on the partition assertions;
//! - each group paces its own stream slots from the profile: a slot's next
//!   tree starts no earlier than the restart delay after its previous tree
//!   ended (a lower bound, so not load-sensitive);
//! - a failed request releases its successors on whichever group owned it
//!   (`OnFailure::Continue`), so the run still sends every other planned
//!   request and exits 0, while `--plan-fidelity-gate` fails the same run on
//!   the controller's merged tally (exit 1, `plan_fidelity_gate_failed`);
//! - the merged report's `sessions_started` sums the groups' sessions;
//! - an arrival-scheduled profile partitions by tree index (`i mod G`) with the
//!   planned offsets kept global: the groups' union is the single-group request
//!   set, every tree starts no earlier than its planned offset, and a group
//!   count above the planned tree count is refused promptly at admission.

use std::collections::{BTreeMap, BTreeSet};

use aiperf_workloads::graph::generated_agent::{GeneratorConfig, TreePlanner};

use crate::common::*;

/// Six trees on three stream slots, two turns each, a 500 ms restart delay.
const PROFILE: &str = r#"schema_version = 5
seed = 42
[load]
num_sessions = 6
concurrent_sessions = 3
restart_delay_ms = { kind = "fixed", value = 500 }
[trajectory]
turns = { kind = "fixed", value = 2 }
think_time_ms = { kind = "fixed", value = 0 }
output_tokens = { kind = "fixed", value = 8 }
[tokens]
block_size = 4
system_prefix_tokens = { kind = "fixed", value = 8 }
tool_catalog_tokens = { kind = "fixed", value = 8 }
repository_tokens = { kind = "fixed", value = 8 }
session_tokens = { kind = "fixed", value = 8 }
user_tokens = { kind = "fixed", value = 8 }
tool_result_tokens = { kind = "fixed", value = 8 }
context_window_tokens = 4096
"#;

const CONCURRENT_SESSIONS: u64 = 3;
const RESTART_DELAY_NS: i64 = 500_000_000;

fn write_profile() -> (tempfile::TempDir, std::path::PathBuf) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("streams.toml");
    std::fs::write(&path, PROFILE).unwrap();
    (directory, path)
}

/// The documented journey verbatim: no phase kind, no stop bound and no
/// `--request-count`. A `source_paced` phase is bounded by the graph source's
/// own finite plan, so the profile's `[load]` tree count is what ends the run —
/// and the run stays reachable across worker groups, which refuse a `sessions`
/// or `requests` bound (the groups partition the tree count by stream slot).
fn run(h: &AIPerfHarness, profile: &std::path::Path, groups: u32, extra: &str) -> RunResult {
    h.run_without_tokenizer(&format!(
        "--model generated-model --url {} --endpoint-type chat --streaming \
         --input-file {} --custom-dataset-type generated_agent --tokenizer builtin \
         --worker-groups {groups} --ui simple {extra}",
        h.mock.url,
        profile.display()
    ))
}

/// An unowned-group refusal must fail the run at the controller's admission,
/// before any worker group launches, so it exits non-zero well inside the
/// 300 s a launched group could hold its exit for the controller's terminal
/// seal. The bound is a generous ceiling over a run that sends no request, not
/// a pacing assertion.
const PROMPT_REFUSAL_BOUND: std::time::Duration = std::time::Duration::from_secs(60);

fn refused_promptly(refused_run: impl FnOnce() -> RunResult) -> RunResult {
    let started = std::time::Instant::now();
    let refused = refused_run();
    let elapsed = started.elapsed();
    assert_ne!(refused.exit_code, 0, "{}", refused.output());
    assert!(
        elapsed < PROMPT_REFUSAL_BOUND,
        "the refusal took {elapsed:?}, not under {PROMPT_REFUSAL_BOUND:?}: {}",
        refused.output()
    );
    refused
}

/// One merged per-request record, keyed by its plan position.
#[derive(Debug)]
struct Request {
    tree: u64,
    /// `(lineage session, turn index)`. The correlation id is
    /// `{trace_id}:{lineage_session}` and lineage ids contain no `:`, so the
    /// tail is the session.
    key: (String, u64),
    worker: String,
    start_ns: Option<i64>,
    end_ns: Option<i64>,
    failed: bool,
}

fn requests(run: &RunResult) -> Vec<Request> {
    run.artifacts
        .jsonl()
        .iter()
        .map(|record| {
            let metadata = &record["metadata"];
            let correlation = metadata["x_correlation_id"]
                .as_str()
                .unwrap_or_else(|| panic!("a graph record carries its correlation: {record}"));
            let (_, tail) = correlation
                .split_once("generated-agent-tree-")
                .unwrap_or_else(|| {
                    panic!("a generated_agent correlation names its tree: {correlation}")
                });
            let tree = tail[..8].parse().unwrap();
            let session = correlation
                .rsplit_once(':')
                .expect("trace-scoped correlation id")
                .1
                .to_owned();
            Request {
                tree,
                key: (session, metadata["turn_index"].as_u64().unwrap()),
                worker: metadata["worker_id"]
                    .as_str()
                    .unwrap_or_else(|| panic!("a record names its worker: {record}"))
                    .to_owned(),
                start_ns: metadata["request_start_monotonic_ns"].as_i64(),
                end_ns: metadata["request_end_monotonic_ns"].as_i64(),
                failed: record.get("error").is_some_and(|error| !error.is_null()),
            }
        })
        .collect()
}

fn keys(requests: &[Request]) -> BTreeSet<(String, u64)> {
    let keys: BTreeSet<_> = requests.iter().map(|request| request.key.clone()).collect();
    assert_eq!(
        keys.len(),
        requests.len(),
        "every planned request is sent exactly once: {requests:#?}"
    );
    keys
}

/// Every current-run file named `name` under the run's artifact directory.
fn published(run: &RunResult, name: &str) -> Vec<std::path::PathBuf> {
    let root = &run.artifacts.dir;
    let history = root.join(".aiperf-history");
    let pattern = root.join("**").join(name);
    glob::glob(&pattern.to_string_lossy())
        .unwrap()
        .filter_map(Result::ok)
        .filter(|path| !path.starts_with(&history) && path.is_file())
        .collect()
}

/// The controller publishes the plan summary and plan context once, at the
/// artifact root, before sending; worker groups publish neither. The summary
/// is the profile's own plan, so it is byte-equal to the single-group run's;
/// the context carries the run's nonce, salt, stop, truncation and failure
/// policy disclosures.
fn assert_plan_artifacts_published_once(single: &RunResult, distributed: &RunResult) {
    let root = std::fs::canonicalize(&distributed.artifacts.dir).unwrap();
    for name in [
        "generated_agent_plan_summary.json",
        "generated_agent_plan_context.json",
    ] {
        let found = published(distributed, name);
        assert_eq!(
            found.len(),
            1,
            "the controller publishes {name} exactly once: {found:?}"
        );
        let parent = std::fs::canonicalize(found[0].parent().unwrap()).unwrap();
        assert_eq!(parent, root, "{name} lands at the run's artifact root");
    }
    let single_summary = published(single, "generated_agent_plan_summary.json");
    assert_eq!(single_summary.len(), 1, "{single_summary:?}");
    assert_eq!(
        std::fs::read(&published(distributed, "generated_agent_plan_summary.json")[0]).unwrap(),
        std::fs::read(&single_summary[0]).unwrap(),
        "the distributed plan summary is the profile's own plan"
    );
    let context = distributed
        .artifacts
        .read_json_file("generated_agent_plan_context.json");
    let nonce = context["execution_nonce"]
        .as_str()
        .unwrap_or_else(|| panic!("the context records the nonce: {context}"));
    uuid::Uuid::parse_str(nonce).expect("the run's nonce is a UUID");
    assert_eq!(context["execution_nonce_origin"], "minted", "{context}");
    assert!(context["replayed_identity"].is_null(), "{context}");
    assert_eq!(context["salt"], "run", "{context}");
    assert!(
        context["effective_salt"].is_u64(),
        "a run salt is derived from the nonce: {context}"
    );
    assert!(
        context["stop_conditions"]["phases"]
            .as_array()
            .is_some_and(|phases| !phases.is_empty()),
        "the stop conditions are recorded: {context}"
    );
    assert_eq!(context["truncated_trees"]["evaluated"], true, "{context}");
    assert_eq!(context["failure_policy"], "continue", "{context}");
    assert_eq!(
        context["weaker_conditions"],
        serde_json::json!([
            "benchmark_id-derived execution_nonce: reusing an authored or pinned benchmark_id replays wire session ids and the default run salt; benchmark_id origin is unavailable, so freshness is not established"
        ]),
        "{context}"
    );
}

#[tokio::test]
async fn generated_agent_partitions_stream_slots_across_worker_groups() {
    let (_directory, profile) = write_profile();

    let h_single = AIPerfHarness::new().await;
    let single = run(&h_single, &profile, 1, "");
    assert!(
        single.success(),
        "single-group baseline: {}",
        single.output()
    );
    let baseline = keys(&requests(&single));
    assert!(!baseline.is_empty());

    let h = AIPerfHarness::new().await;
    let distributed = run(&h, &profile, 2, "");
    assert!(
        distributed.success(),
        "two-group run: {}",
        distributed.output()
    );
    assert!(
        distributed
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "--worker-groups 2 must go through the controller"
    );
    assert_plan_artifacts_published_once(&single, &distributed);
    let rows = requests(&distributed);
    assert_eq!(
        keys(&rows),
        baseline,
        "the groups' union is exactly the single-group request set"
    );

    // Every tree runs on one reactor: a tree's chain of turns is never split.
    //
    // `metadata.worker_id` cannot name a worker group. The graph runtime
    // registers it from the group's own reactor identity
    // (`aiperf_engine::graph::execution`:
    // `worker_id: retain_dimensions.then(|| self.worker_id.to_string().into())`),
    // so it is a slot index local to each group — "One reactor slot in EACH
    // group: this field is intentionally local, and cannot distinguish the two
    // independently observed group owners"
    // (`test_graph_current_media.rs`). The controller
    // concatenates the groups' exports and keeps no group identity, so the
    // partition is proved by what a wrong one would break, not by naming the
    // owner.
    let mut tree_worker: BTreeMap<u64, BTreeSet<&str>> = BTreeMap::new();
    for row in &rows {
        tree_worker.entry(row.tree).or_default().insert(&row.worker);
    }
    assert_eq!(tree_worker.len(), 6, "six trees ran: {tree_worker:?}");
    for (tree, reactors) in &tree_worker {
        assert_eq!(
            reactors.len(),
            1,
            "tree {tree} ran on one reactor: {reactors:?}"
        );
    }

    // Each group paces its own slots from the profile's restart delay.
    for slot in 0..CONCURRENT_SESSIONS {
        let trees: Vec<u64> = (0..6)
            .filter(|tree| tree % CONCURRENT_SESSIONS == slot)
            .collect();
        for pair in trees.windows(2) {
            let ended = rows
                .iter()
                .filter(|row| row.tree == pair[0])
                .map(|row| row.end_ns.expect("a successful record has its end"))
                .max()
                .unwrap();
            let started = rows
                .iter()
                .filter(|row| row.tree == pair[1])
                .map(|row| row.start_ns.expect("a successful record has its start"))
                .min()
                .unwrap();
            assert!(
                started - ended >= RESTART_DELAY_NS,
                "slot {slot}: tree {} started {} ns after tree {} ended, before the {RESTART_DELAY_NS} ns restart delay",
                pair[1],
                started - ended,
                pair[0]
            );
        }
    }

    // The ownership key is the stream slot, not the tree index. Worker group
    // `g` of `G` owns slots `s ≡ g (mod G)`, so over three slots `G = 4` leaves
    // group 3 with no slot at all — `(i mod 3) mod 4` is never 3 — and the run
    // is refused rather than idling a group. A tree-index partition (`i mod G`)
    // would hand group 3 the trees 3, so this separates the two rules. The
    // pacing above separates them too: a tree-index partition puts tree 0 and
    // tree 3 in different groups, and neither group then holds a whole slot-0
    // chain to pace.
    let h = AIPerfHarness::new().await;
    let too_many = refused_promptly(|| run(&h, &profile, 4, ""));
    assert!(
        too_many.output().contains(
            "generated_agent worker group index 3 (0-based, of 4) owns no trees: this profile has 3 \
             stream slots; use at most 3 worker groups"
        ),
        "four groups over three slots leaves group 3 unowned: {}",
        too_many.output()
    );

    // Three groups is the bound the profile supports — one per slot — and the
    // union is still exactly the plan.
    let h = AIPerfHarness::new().await;
    let three = run(&h, &profile, 3, "");
    assert!(three.success(), "three-group run: {}", three.output());
    assert_eq!(
        keys(&requests(&three)),
        baseline,
        "three groups still send exactly the single-group request set"
    );

    // The merged report's `sessions_started` is the tally the controller sums
    // from the groups' shipped stores. A session starts when its `turn_index` 0
    // request is sent (`PlanFidelityTally::observe`,
    // `aiperf_core::model::metrics::ingest`), and a tree is not a session: the
    // profile's default `subagent_probability` opens a lineage of its own, so
    // the count is checked against the merged evidence and against the
    // single-group baseline the merge must reproduce — not against the tree
    // count.
    let native = distributed.artifacts.native_json();
    let reported = native["run"]["graph"]["sessions_started"]
        .as_u64()
        .unwrap_or_else(|| {
            panic!(
                "a generated_agent report carries sessions_started: {}",
                native["run"]["graph"]
            )
        });
    let started: BTreeSet<&str> = rows
        .iter()
        .filter(|row| row.key.1 == 0)
        .map(|row| row.key.0.as_str())
        .collect();
    assert_eq!(
        reported as usize,
        started.len(),
        "the merged report's sessions_started is the merged evidence's started sessions: {}",
        native["run"]["graph"]
    );
    assert!(
        started.len() >= 6,
        "every tree starts a session: {} started, 6 trees",
        started.len()
    );
    assert_eq!(
        reported,
        single.artifacts.native_json()["run"]["graph"]["sessions_started"]
            .as_u64()
            .expect("the single-group baseline reports sessions_started"),
        "the groups' tallies sum to the single-group tally"
    );

    // The merged report carries the plan-derived prefix-cache ratio, folded
    // from the block totals each group ships in its terminal graph supplement.
    // The trace set is identical across topologies, so the merged
    // integer block totals — not an average of per-group percentages — equal
    // the single-group run's exactly.
    let metric = &distributed.artifacts.json()["theoretical_prefix_cache_hit"];
    assert!(
        !metric.is_null(),
        "the merged report carries the theoretical prefix-cache metric: {}",
        distributed.artifacts.json()
    );
    let baseline_metric = &single.artifacts.json()["theoretical_prefix_cache_hit"];
    assert!(
        !baseline_metric.is_null(),
        "the single-group baseline carries the metric: {}",
        single.artifacts.json()
    );
    assert_eq!(
        (metric["sum"].as_i64(), metric["count"].as_i64()),
        (
            baseline_metric["sum"].as_i64(),
            baseline_metric["count"].as_i64()
        ),
        "the merged block totals equal the single-group run's: {metric} vs {baseline_metric}"
    );

    // A clean two-group shutdown attempts no dead connections: worker groups
    // hold their Velo hosts until the controller's terminal phaser seal, which
    // the controller publishes right after its finalization barrier.
    assert!(
        !distributed.output().contains("Transport error"),
        "no velo transport errors after both groups finished: {}",
        distributed.output()
    );
}

/// An authored `--concurrency` is the `source_paced` phase's stream-count
/// override, not a competing phase kind: it lowers into the phase and reaches
/// the source, replacing the profile's `concurrent_sessions` — which is also
/// the worker-group partition key. Four groups over the profile's own three
/// slots leaves group 3 unowned and is refused (the test above); with
/// `--concurrency 4` the same four groups each own a slot, so the run is
/// admitted and its union is still exactly the plan.
#[tokio::test]
async fn an_authored_concurrency_reaches_the_source_and_moves_the_partition() {
    let (_directory, profile) = write_profile();

    // The un-overridden baseline: the plan does not depend on the stream count.
    let h_single = AIPerfHarness::new().await;
    let plain = run(&h_single, &profile, 1, "");
    assert!(plain.success(), "single-group baseline: {}", plain.output());
    let baseline = keys(&requests(&plain));

    let h = AIPerfHarness::new().await;
    let four = run(&h, &profile, 4, "--concurrency 4");
    assert!(
        four.success(),
        "four groups over four slots: {}",
        four.output()
    );
    assert!(
        !four.output().contains("owns no trees"),
        "the override gives group 3 slot 3: {}",
        four.output()
    );
    assert_eq!(
        keys(&requests(&four)),
        baseline,
        "the override moves the partition, not the plan"
    );
}

fn failing_mock() -> aiperf_mock_server::config::MockServerConfig {
    aiperf_mock_server::config::MockServerConfig {
        fast: true,
        workers: 8,
        no_tokenizer: true,
        fail_request: Some(2),
        ..Default::default()
    }
}

#[tokio::test]
async fn generated_agent_continues_after_a_failure_and_the_gate_judges_the_merged_tally() {
    let (_directory, profile) = write_profile();

    let h_single = AIPerfHarness::new().await;
    let single = run(&h_single, &profile, 1, "");
    assert!(
        single.success(),
        "single-group baseline: {}",
        single.output()
    );
    let baseline = keys(&requests(&single));

    // Ungated: the failed request releases its successors and the run exits 0.
    let h = AIPerfHarness::new_with(failing_mock()).await;
    let ungated = run(&h, &profile, 2, "");
    assert_eq!(ungated.exit_code, 0, "{}", ungated.output());
    let rows = requests(&ungated);
    let succeeded: BTreeSet<_> = rows
        .iter()
        .filter(|row| !row.failed)
        .map(|row| row.key.clone())
        .collect();
    assert!(
        succeeded.is_subset(&baseline),
        "only planned requests are sent"
    );
    assert_eq!(
        succeeded.len(),
        baseline.len() - 1,
        "exactly one request failed and every other planned request, its successors \
         included, still ran: {rows:#?}"
    );

    // Gated: the controller judges the merged tally and fails the run.
    let h = AIPerfHarness::new_with(failing_mock()).await;
    let gated = run(&h, &profile, 2, "--plan-fidelity-gate");
    assert_eq!(gated.exit_code, 1, "{}", gated.output());
    assert!(
        gated.output().contains("plan_fidelity_gate_failed"),
        "the gate names its failure: {}",
        gated.output()
    );
}

/// The streams profile with its `[load]` replaced by an open-loop arrival
/// schedule of `rate` sessions per minute over one `bucket_minutes` bucket.
fn arrivals_profile(bucket_minutes: f64, rate: f64) -> String {
    let streams = "num_sessions = 6\nconcurrent_sessions = 3\n\
                   restart_delay_ms = { kind = \"fixed\", value = 500 }\n";
    assert!(
        PROFILE.contains(streams),
        "the streams [load] block changed"
    );
    PROFILE.replacen(
        streams,
        &format!(
            "\n[load.arrivals]\nbucket_minutes = {bucket_minutes}\n\
             sessions_per_minute = [{rate}]\n"
        ),
        1,
    )
}

/// The planner's own arrival offsets, in tree-index order: the global plan every
/// worker group derives from the same profile.
fn planned_arrival_ms(profile: &str) -> Vec<u64> {
    let config = GeneratorConfig::parse(profile).unwrap().resolve().unwrap();
    let planner = TreePlanner::new(config).unwrap();
    planner
        .arrivals()
        .expect("an arrivals profile plans an arrival schedule")
        .arrival_ms
        .clone()
}

/// Arrivals partition by tree index, not by stream slot, and keep their offsets.
///
/// Worker group `g` of `G` owns the trees `i ≡ g (mod G)`
/// (`aiperf_workloads::graph::generated_agent::plan`: `worker_group_owns`) and each
/// group paces its own trees locally with `ScheduledGraphArrival` — a
/// `source_paced` phase is exempt from the controller credit lane
/// (`aiperf_workloads::graph::phase_runtime`, `prepare_graph_phase`), so the
/// offsets are neither re-derived per group nor overridden. The merged export
/// carries no group identity (see the stream test), so the partition is proved
/// by what a wrong one would break:
///
/// - a group that re-planned its own share, or two groups owning one tree, would
///   break the exactly-once union against the single-group request set;
/// - a controller-paced (immediate) arrival would dispatch trees ahead of their
///   offsets, so each tree's first request is checked against the global planned
///   offset (a lower bound, so not load-sensitive). Record stamps share the
///   run's monotonic timeline, whose origin is no later than the group's run
///   start;
/// - the group count is bounded by the planned tree count, not by any stream
///   slot count, so `N + 1` groups over `N` trees leaves group `N` unowned.
#[tokio::test]
async fn generated_agent_partitions_arrival_trees_by_index_across_worker_groups() {
    // Roughly thirty trees over a three-second schedule.
    let profile_text = arrivals_profile(0.05, 600.0);
    let offsets = planned_arrival_ms(&profile_text);
    assert!(
        offsets.len() >= 6,
        "the arrival schedule plans enough trees for two groups: {offsets:?}"
    );
    let directory = tempfile::tempdir().unwrap();
    let profile = directory.path().join("arrivals.toml");
    std::fs::write(&profile, &profile_text).unwrap();

    let h_single = AIPerfHarness::new().await;
    let single = run(&h_single, &profile, 1, "");
    assert!(
        single.success(),
        "single-group baseline: {}",
        single.output()
    );
    let baseline = keys(&requests(&single));

    let h = AIPerfHarness::new().await;
    let distributed = run(&h, &profile, 2, "");
    assert!(
        distributed.success(),
        "two-group run: {}",
        distributed.output()
    );
    assert!(
        distributed
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "--worker-groups 2 must go through the controller"
    );
    assert_plan_artifacts_published_once(&single, &distributed);
    let rows = requests(&distributed);
    assert_eq!(
        keys(&rows),
        baseline,
        "the groups' union is exactly the single-group request set"
    );

    let mut first_start: BTreeMap<u64, i64> = BTreeMap::new();
    for row in &rows {
        let start = row.start_ns.expect("a successful record has its start");
        first_start
            .entry(row.tree)
            .and_modify(|first| *first = (*first).min(start))
            .or_insert(start);
    }
    assert_eq!(
        first_start.keys().copied().collect::<Vec<_>>(),
        (0..offsets.len() as u64).collect::<Vec<_>>(),
        "every planned arrival tree ran"
    );
    for (tree, start) in &first_start {
        let floor = i64::try_from(offsets[*tree as usize]).unwrap() * 1_000_000;
        assert!(
            *start >= floor,
            "tree {tree} dispatched at {start} ns, before its planned offset {floor} ns"
        );
    }

    // One tree per group is the bound: `N + 1` groups over `N` trees leaves
    // group `N` with no tree (`i mod (N + 1)` is never `N` for `i < N`). The
    // schedule is small so the refusal is cheap; it precedes any request.
    let small_text = arrivals_profile(0.25, 16.0);
    let trees = planned_arrival_ms(&small_text).len();
    assert!(
        (1..=8).contains(&trees),
        "the refusal profile plans a handful of trees: {trees}"
    );
    let small = directory.path().join("small-arrivals.toml");
    std::fs::write(&small, &small_text).unwrap();
    let groups = trees as u32 + 1;
    let h = AIPerfHarness::new().await;
    let too_many = refused_promptly(|| run(&h, &small, groups, ""));
    let worker_groups = if trees == 1 {
        "worker group"
    } else {
        "worker groups"
    };
    let arrivals = if trees == 1 {
        "planned arrival"
    } else {
        "planned arrivals"
    };
    assert!(
        too_many.output().contains(&format!(
            "generated_agent worker group index {trees} (0-based, of {groups}) owns no trees: this profile \
             has {trees} {arrivals}; use at most {trees} {worker_groups}"
        )),
        "{groups} groups over {trees} trees leaves group {trees} unowned: {}",
        too_many.output()
    );
}
