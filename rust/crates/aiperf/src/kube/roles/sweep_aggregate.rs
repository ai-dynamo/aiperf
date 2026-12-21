// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controller-owned sweep bundle production and temporary status publication.

use super::*;
use crate::sweep::trials::{ProfileRunOutcome, ProfileRunResult, aggregate_confidence};
use aiperf_core::model::report::aggregate_output::RunSummaryObservation;
use aiperf_core::model::report::aggregate_output::SummaryMetricObservation;
use aiperf_core::model::report::aggregate_output::SummaryStat;
use aiperf_core::model::report::aggregate_output::SweepCellAggregate;
use serde::Deserialize as _;
use serde_json::{Value, json};

const MAX_BUNDLE_BYTES: usize = 64 * 1024 * 1024;

// The sweep controller reads these seven variables. Their colocated `@env`
// fields document the sweep-controller-role settings: nothing in `profile`
// reads them.
/// `AIPERF_K8S_JOBSET_SWEEP_AGGREGATE_INLINE_MAX_BYTES`.
///
/// @env type: integer (10000..=900000)
/// @env default: const
/// @env description: Largest encoded size, in bytes, of the aggregate bundle the sweep controller inlines into `status.aggregate`. The apiserver rejects status patches over about 1 MiB, so a larger bundle drops `confidence` (the largest part on big sweeps) and the disk-backed results sidecar serves the full document. A malformed or out-of-range value fails aggregation by name.
const INLINE_MAX_BYTES_ENV: &str = "AIPERF_K8S_JOBSET_SWEEP_AGGREGATE_INLINE_MAX_BYTES";
const DEFAULT_INLINE_MAX_BYTES: i64 = 600_000;

/// `AIPERF_SWEEP_CONTROLLER_SUMMARY_RACE_REFRESH_ATTEMPTS`.
///
/// @env type: integer (0..=200)
/// @env default: const
/// @env description: How many times the sweep controller re-reads a terminal child AIPerfJob whose summary and run epoch have not landed yet (the operator publishes them just after the terminal phase). 0 disables the settle. A malformed or out-of-range value fails aggregation by name.
const SUMMARY_RACE_REFRESH_ATTEMPTS_ENV: &str =
    "AIPERF_SWEEP_CONTROLLER_SUMMARY_RACE_REFRESH_ATTEMPTS";
const DEFAULT_SUMMARY_RACE_REFRESH_ATTEMPTS: i64 = 15;

/// `AIPERF_SWEEP_CONTROLLER_SUMMARY_RACE_REFRESH_SECONDS`.
///
/// @env type: f64 (> 0 and <= 60 seconds)
/// @env default: const
/// @env description: Seconds between the sweep controller's summary-race refresh reads of a terminal child. A malformed, non-finite or out-of-range value fails aggregation by name.
const SUMMARY_RACE_REFRESH_SECONDS_ENV: &str =
    "AIPERF_SWEEP_CONTROLLER_SUMMARY_RACE_REFRESH_SECONDS";
const DEFAULT_SUMMARY_RACE_REFRESH_SECONDS: f64 = 2.0;

/// `AIPERF_SWEEP_CONTROLLER_OPERATOR_API_MAX_ATTEMPTS`.
///
/// @env type: integer (1..=20)
/// @env default: const
/// @env description: Total attempts (including the first) the sweep controller makes to fetch a completed child's profile export from the operator's results API. At least 1: zero would make no request at all. A malformed or out-of-range value fails aggregation by name.
const OPERATOR_API_MAX_ATTEMPTS_ENV: &str = "AIPERF_SWEEP_CONTROLLER_OPERATOR_API_MAX_ATTEMPTS";
const DEFAULT_OPERATOR_API_MAX_ATTEMPTS: i64 = 3;

/// `AIPERF_SWEEP_CONTROLLER_OPERATOR_API_REQUEST_TIMEOUT_SECONDS`.
///
/// @env type: f64 (> 0 and <= 600 seconds)
/// @env default: const
/// @env description: Per-request timeout, in seconds, of the sweep controller's operator results-API fetch. A malformed, non-finite or out-of-range value fails aggregation by name.
const OPERATOR_API_REQUEST_TIMEOUT_SECONDS_ENV: &str =
    "AIPERF_SWEEP_CONTROLLER_OPERATOR_API_REQUEST_TIMEOUT_SECONDS";
const DEFAULT_OPERATOR_API_REQUEST_TIMEOUT_SECONDS: f64 = 30.0;

/// `AIPERF_SWEEP_CONTROLLER_OPERATOR_API_INITIAL_BACKOFF_SECONDS`.
///
/// @env type: f64 (0..=60 seconds)
/// @env default: const
/// @env description: Seconds the sweep controller waits before its second operator results-API attempt; each later wait is multiplied by the backoff multiplier. A malformed, non-finite or out-of-range value fails aggregation by name.
const OPERATOR_API_INITIAL_BACKOFF_SECONDS_ENV: &str =
    "AIPERF_SWEEP_CONTROLLER_OPERATOR_API_INITIAL_BACKOFF_SECONDS";
const DEFAULT_OPERATOR_API_INITIAL_BACKOFF_SECONDS: f64 = 1.0;

/// `AIPERF_SWEEP_CONTROLLER_OPERATOR_API_BACKOFF_MULTIPLIER`.
///
/// @env type: f64 (1..=10)
/// @env default: const
/// @env description: Factor by which the sweep controller grows its wait between operator results-API attempts. A malformed, non-finite or out-of-range value fails aggregation by name.
const OPERATOR_API_BACKOFF_MULTIPLIER_ENV: &str =
    "AIPERF_SWEEP_CONTROLLER_OPERATOR_API_BACKOFF_MULTIPLIER";
const DEFAULT_OPERATOR_API_BACKOFF_MULTIPLIER: f64 = 2.0;

fn terminal(phase: &str) -> bool {
    matches!(
        phase,
        "Succeeded" | "PartiallyFailed" | "Failed" | "Cancelled"
    )
}

/// `status.runEpoch` as the CRD's `int64`, not the environment's string form.
///
/// `AIPERF_SWEEP_EPOCH` arrives as a decimal string and the binding keeps it
/// that way, but the CRD types `status.runEpoch` as `integer`/`int64`. Writing
/// the string straight into a status patch is rejected by the apiserver with
/// `runEpoch in body must be of type integer: "string"` — a 422 that the bound
/// controller surfaces as its own crash, so the sweep never publishes a
/// terminal phase and the parent times out. The sweep status handler parses this the
/// same way.
fn run_epoch(binding: &SweepControllerBinding) -> Result<i64> {
    binding
        .epoch
        .parse::<i64>()
        .with_context(|| format!("parse AIPERF_SWEEP_EPOCH {:?} as int64", binding.epoch))
}

fn relative(binding: &SweepControllerBinding) -> PathBuf {
    Path::new(&binding.namespace)
        .join("sweeps")
        .join(&binding.name)
        .join(&binding.epoch)
}

fn read_json(root: &Path, path: &Path) -> Result<Option<Value>> {
    crate::sweep::publish::read_kube_sweep_artifact(root, path)?
        .map(|bytes| serde_json::from_slice(&bytes).context("decode controller sweep artifact"))
        .transpose()
}

/// Ready bundles are immutable; a restart only retries the fenced status patch.
pub(super) fn resume(resource: &Value, binding: &SweepControllerBinding) -> Result<bool> {
    if resource
        .pointer("/status/resultsAvailable")
        .and_then(Value::as_bool)
        == Some(true)
        && resource
            .pointer("/status/aggregateRef/url")
            .and_then(Value::as_str)
            .is_some_and(|url| !url.is_empty())
    {
        return Ok(true);
    }
    let root = results_dir("/results");
    if read_json(
        &root,
        Path::new(aiperf_results::results_layout::READY_MARKER_NAME),
    )?
    .is_none()
    {
        return Ok(false);
    }
    let bundle = load_bundle(&root, binding)?;
    let phase = bundle
        .pointer("/parent/phase")
        .and_then(Value::as_str)
        .context("ready sweep lacks terminal parent phase")?;
    anyhow::ensure!(terminal(phase), "ready sweep parent phase is not terminal");
    let status = recovered_status(resource, binding, bundle, |name| {
        aiperf_kube::client::get_opt("AIPerfJob", name, &binding.namespace)
    })?;
    publish_status(resource, binding, status)?;
    Ok(true)
}

fn load_bundle(root: &Path, binding: &SweepControllerBinding) -> Result<Value> {
    let dir = relative(binding);
    let parent = read_json(root, &dir.join("aggregate.json"))?
        .context("ready sweep lacks aggregate.json")?;
    let children =
        read_json(root, &dir.join("children.json"))?.context("ready sweep lacks children.json")?;
    let manifest = read_json(root, &dir.join("sweep_aggregate/manifest.json"))?
        .context("ready sweep lacks manifest provenance")?;
    recovery_require(
        manifest["sweep_uid"] == binding.uid
            && manifest["sweep_epoch"] == binding.epoch
            && manifest["sweep"] == binding.name
            && manifest["sweep_namespace"] == binding.namespace,
        "bundle UID/epoch/name/namespace provenance differs",
    )?;
    recovery_require(
        children["sweep_run_epoch"] == binding.epoch,
        "bundle children epoch differs",
    )?;
    let mut bundle = json!({"parent": parent, "children": children});
    for filename in [
        "profile_export_aiperf_sweep.json",
        "profile_export_aiperf_aggregate.json",
    ] {
        if let Some(confidence) = read_json(root, &dir.join("sweep_aggregate").join(filename))? {
            bundle["confidence"] = confidence;
            break;
        }
    }
    Ok(bundle)
}

fn inline_budget() -> Result<usize> {
    let name = INLINE_MAX_BYTES_ENV;
    let value = env_integer(name, DEFAULT_INLINE_MAX_BYTES, 10_000, 900_000)?;
    usize::try_from(value)
        .map_err(|_| aiperf_core::env::EnvError::new(name, "exceeds the platform's usize").into())
}

fn fit_bundle(bundle: &mut Value, budget: usize) -> Result<()> {
    let size = |value: &Value| serde_json::to_vec(value).map(|bytes| bytes.len());
    if size(bundle)? <= budget {
        return Ok(());
    }
    let object = bundle
        .as_object_mut()
        .context("aggregate bundle must be an object")?;
    object.remove("confidence");
    if size(bundle)? <= budget {
        return Ok(());
    }
    if let Some(children) = bundle
        .as_object_mut()
        .and_then(|object| object.remove("children"))
    {
        bundle["childrenTruncated"] = json!({
            "reason": "inline_status_budget_exceeded", "included": 0,
            "total": children.get("children").and_then(Value::as_array).map(Vec::len),
            "sweep_run_epoch": children.get("sweep_run_epoch").and_then(Value::as_str).unwrap_or("")
        });
    }
    let original_bytes = size(bundle)?;
    if original_bytes <= budget {
        return Ok(());
    }
    let mut keys = bundle
        .as_object()
        .context("aggregate bundle must be an object")?
        .keys()
        .cloned()
        .collect::<Vec<_>>();
    keys.sort();
    *bundle = json!({"aggregateTruncated": {
        "reason": "inline_status_budget_exceeded", "includedKeys": [], "omittedKeys": keys,
        "maxBytes": budget, "originalBytes": original_bytes
    }});
    if size(bundle)? > budget {
        *bundle = json!({});
    }
    Ok(())
}

fn add_complete_status(
    status: &mut Value,
    mut bundle: Value,
    binding: &SweepControllerBinding,
) -> Result<()> {
    let now = chrono::Utc::now().to_rfc3339();
    status["aggregation"] = json!({"phase": "Complete", "completedAt": now, "error": ""});
    status["aggregateRef"] = json!({
        "resultsServerHost": controller_dns_name(&format!("aiperf-{}", binding.name), &binding.namespace)
            .map_err(|_| anyhow::anyhow!("invalid sweep controller DNS identity"))?,
        "port": aiperf_kube::operator::objects::environment::ManifestEnvironment::from_env().ports.results_sidecar,
        "apiPath": format!("/api/results/files/{}/sweeps/{}/{}/aggregate.json", binding.namespace, binding.name, binding.epoch)
    });
    status["completionTime"] = json!(now);
    status["completedAt"] = json!(now);
    status["resultsAvailable"] = json!(false);
    // Every terminal publish clears the pointer explicitly: the status write
    // replaces whole top-level fields, so an omitted pointer would preserve
    // the last running child on a restart-driven `resume` publish.
    status["currentChildRef"] = Value::Null;
    status["runEpoch"] = json!(run_epoch(binding)?);
    status["phase"] = bundle
        .pointer("/parent/phase")
        .cloned()
        .context("sweep bundle lacks parent phase")?;
    // Inline-budget trimming may replace the entire bundle. The slim rollup and
    // its counters are independent CR status, so retain them before the
    // aggregate mirror is fit. `runs` is stripped from the in-memory parent
    // after capture: the on-disk bundle keeps it for resume, while the inline
    // mirror would otherwise duplicate the whole array inside the byte budget.
    let sealed_parent = bundle.get("parent").cloned();
    let sealed_runs = bundle.pointer("/parent/runs").cloned();
    let sealed_runs_truncated = bundle.pointer("/parent/runsTruncated").cloned();
    if let Some(parent) = bundle.get_mut("parent").and_then(Value::as_object_mut) {
        parent.remove("runs");
        parent.remove("runsTruncated");
        parent.remove("adaptiveTrials");
        parent.remove("adaptivePlanner");
    }
    fit_bundle(&mut bundle, inline_budget()?)?;
    if let Some(runs) = sealed_runs {
        status["runs"] = runs;
    }
    if let Some(truncated) = sealed_runs_truncated {
        status["runsTruncated"] = truncated;
    }
    if let Some(parent) = sealed_parent.as_ref() {
        for key in [
            "completedRuns",
            "failedRuns",
            "runStates",
            "adaptiveTrials",
            "adaptivePlanner",
        ] {
            if let Some(value) = parent.get(key) {
                if key == "runStates" {
                    // Sealed outcome buckets are disjoint, including native
                    // withholding when present. Retain additive peer fields.
                    let mut states = status
                        .get(key)
                        .and_then(Value::as_object)
                        .cloned()
                        .unwrap_or_default();
                    let outcomes = value
                        .as_object()
                        .context("sealed runStates is not an object")?;
                    for bucket in [
                        "pending",
                        "running",
                        "completed",
                        "failed",
                        "cancelled",
                        "notScheduled",
                    ] {
                        if let Some(count) = outcomes.get(bucket) {
                            states.insert(bucket.to_owned(), count.clone());
                        }
                    }
                    status[key] = Value::Object(states);
                } else {
                    status[key] = value.clone();
                }
            }
        }
    }
    status["aggregate"] = bundle;
    Ok(())
}

/// The terminal status published when aggregation itself fails.
///
/// The status write replaces whole top-level fields, so the pointer must be an
/// explicit `null`: the last non-terminal write left it on the running child,
/// and a failed aggregation never publishes another rollup.
fn aggregation_failure_status(error: &str, now: &str) -> Value {
    json!({
        "aggregation": {"phase": "Failed", "error": error, "completedAt": now},
        "phase": "Failed", "completionTime": now, "completedAt": now,
        "resultsAvailable": false,
        "currentChildRef": null,
    })
}

/// Ambiguous recovery or production is an integrity stop, not a terminal outcome.
#[derive(Debug, thiserror::Error)]
#[error(
    "aggregate integrity requires inspection: {0}; publication was stopped without replacing retained results; inspect the bound sweep and child results before retrying"
)]
struct AggregateRecoveryConflict(&'static str);

fn recovery_require(condition: bool, reason: &'static str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(AggregateRecoveryConflict(reason).into())
    }
}

fn without_metrics(row: &Value) -> Value {
    let mut row = row.clone();
    if let Some(fields) = row.as_object_mut() {
        fields.remove("metrics");
    }
    row
}

/// Acknowledgement timestamps can settle after a row was retained. They are
/// preserved display metadata, not proof of a different execution. UID/epoch
/// checks above this comparison still fence the immutable child incarnation.
fn row_execution_identity(row: &Value) -> Value {
    let mut row = without_metrics(row);
    if let Some(fields) = row.as_object_mut() {
        fields.remove("startedAt");
        fields.remove("completedAt");
    }
    row
}

fn nonempty_metrics(row: &Value) -> bool {
    row.get("metrics")
        .and_then(Value::as_object)
        .is_some_and(|metrics| !metrics.is_empty())
}

fn adaptive_run_policy(resource: &Value) -> Result<(u32, bool)> {
    (|| -> Result<(u32, bool)> {
        let sweep = AIPerfSweep::decode(&serde_json::to_vec(resource)?)?;
        let plan = resolve_adaptive_sweep_plan(&sweep)?;
        Ok((
            plan.num_runs,
            adaptive_trial_suffix_required(plan.multi_run.as_ref())?,
        ))
    })()
    .map_err(|error| {
        error.context(AggregateRecoveryConflict(
            "adaptive run policy cannot be resolved",
        ))
    })
}

fn adaptive_child_digests(resource: &Value, status: &Value) -> Result<BTreeMap<String, String>> {
    if resource.pointer("/spec/sweep/type").and_then(Value::as_str) != Some("adaptive_search") {
        return Ok(BTreeMap::new());
    }
    let trials: Vec<AdaptiveSweepRun> =
        serde_json::from_value(status.get("adaptiveTrials").cloned().ok_or(
            AggregateRecoveryConflict("adaptive producer lacks its trial journal"),
        )?)
        .map_err(|_| AggregateRecoveryConflict("adaptive producer trial journal is invalid"))?;
    let (_, suffix) = adaptive_run_policy(resource)?;
    let parent = resource
        .pointer("/metadata/name")
        .and_then(Value::as_str)
        .ok_or(AggregateRecoveryConflict(
            "adaptive producer lacks its parent name",
        ))?;
    let mut identities = BTreeMap::new();
    for trial in trials {
        let name = adaptive_child_name(parent, trial.index, trial.run_index, suffix);
        recovery_require(
            identities.insert(name, trial.content_identity).is_none(),
            "adaptive producer trial identity is duplicated",
        )?;
    }
    Ok(identities)
}

/// Validate the adaptive journal against live immutable trial identities and
/// its own planner digest before restoring mutable observations from disk.
fn adaptive_recovery_identities(
    resource: &Value,
    parent: &Value,
    records: &[Value],
) -> Result<BTreeMap<String, String>> {
    let sealed = parent.get("adaptiveTrials");
    let live = resource.pointer("/status/adaptiveTrials");
    if resource.pointer("/spec/sweep/type").and_then(Value::as_str) != Some("adaptive_search") {
        recovery_require(
            sealed.is_none()
                && live.is_none()
                && parent.get("adaptivePlanner").is_none()
                && resource.pointer("/status/adaptivePlanner").is_none(),
            "static sweep recovery contains an adaptive journal",
        )?;
        return Ok(BTreeMap::new());
    }
    // A bundle sealed before the journal was sealed alongside terminal runs
    // (an operator upgrade between sealing and a failed final publication)
    // cannot prove which observations it paired with its counters.
    recovery_require(
        sealed.is_some(),
        "the ready adaptive bundle predates sealed trial journals, so its trials cannot be verified; \
         keep the retained results bundle, then delete and resubmit the AIPerfSweep to publish a verified outcome",
    )?;
    let decode = |value: Option<&Value>| -> Result<Vec<AdaptiveSweepRun>> {
        Vec::<AdaptiveSweepRun>::deserialize(value.ok_or(AggregateRecoveryConflict(
            "adaptive recovery lacks its durable trial snapshot",
        ))?)
        .map_err(|_| AggregateRecoveryConflict("adaptive trial snapshot is invalid").into())
    };
    let sealed = decode(sealed)?;
    let live = decode(live)?;
    let identities = |trials: &[AdaptiveSweepRun]| -> Result<BTreeMap<(u32, u32), Value>> {
        let mut identities = BTreeMap::new();
        for trial in trials {
            let identity = json!({
                "trialId": trial.trial_id, "parameters": trial.parameters,
                "contentIdentity": trial.content_identity,
            });
            recovery_require(
                identities
                    .insert((trial.index, trial.run_index), identity)
                    .is_none(),
                "adaptive trial identity is duplicated",
            )?;
        }
        Ok(identities)
    };
    recovery_require(
        identities(&sealed)? == identities(&live)?,
        "live adaptive trial identities differ from the sealed journal",
    )?;
    let (runs, has_trial_suffix) = adaptive_run_policy(resource)?;
    let parent_name = resource
        .pointer("/metadata/name")
        .and_then(Value::as_str)
        .ok_or(AggregateRecoveryConflict(
            "adaptive recovery lacks its parent name",
        ))?;
    let decode_planner = |value: Option<&Value>| -> Result<Option<AdaptivePlannerStatus>> {
        value
            .map(AdaptivePlannerStatus::deserialize)
            .transpose()
            .map_err(|_| AggregateRecoveryConflict("adaptive planner snapshot is invalid").into())
    };
    match (
        decode_planner(parent.get("adaptivePlanner"))?,
        decode_planner(resource.pointer("/status/adaptivePlanner"))?,
    ) {
        (Some(sealed_planner), Some(live_planner)) => {
            recovery_require(
                sealed_planner.init == live_planner.init
                    && sealed_planner.helper_identity == live_planner.helper_identity
                    && sealed_planner.helper_dependencies == live_planner.helper_dependencies,
                "adaptive planner authority differs from the sealed journal",
            )?;
            let outcomes = adaptive_planner_outcomes(&sealed, runs)
                .map_err(|_| AggregateRecoveryConflict("sealed adaptive outcomes are invalid"))?;
            recovery_require(
                sealed_planner.history_digest == adaptive_planner_history_digest(&outcomes)?,
                "sealed adaptive planner digest disagrees with its trials",
            )?;
        }
        (None, None) if sealed.is_empty() => {}
        _ => {
            return Err(AggregateRecoveryConflict(
                "adaptive recovery lacks durable planner authority",
            )
            .into());
        }
    }
    let cancelling = resource.pointer("/spec/cancel").and_then(Value::as_bool) == Some(true);
    let mut children = BTreeMap::new();
    for trial in &sealed {
        let matching = records
            .iter()
            .filter(|record| {
                record["variation_index"].as_u64() == Some(u64::from(trial.index))
                    && match record.get("trial_index") {
                        Some(Value::Null) => !has_trial_suffix && trial.run_index == 0,
                        Some(value) if has_trial_suffix => {
                            value.as_u64() == Some(u64::from(trial.run_index))
                        }
                        _ => false,
                    }
            })
            .collect::<Vec<_>>();
        recovery_require(
            matching.len() == 1 || (cancelling && matching.is_empty()),
            "sealed adaptive trial membership differs from child outcomes",
        )?;
        if let Some(record) = matching.first() {
            // A terminal journal phase was observed from this same child, so it
            // must agree with the child's sealed outcome; a Completed child whose
            // summary reports failure is sealed as Failed. A non-terminal phase is
            // legitimate: cancellation and failure-budget completion seal the
            // journal before the remaining children settle.
            let outcome = record["status"].as_str();
            recovery_require(
                match trial.phase.as_str() {
                    "Completed" => matches!(outcome, Some("Succeeded" | "Failed")),
                    "Failed" | "Cancelled" => outcome == Some(trial.phase.as_str()),
                    _ => true,
                },
                "sealed adaptive trial phase disagrees with its child outcome",
            )?;
            let name = record["name"].as_str().ok_or(AggregateRecoveryConflict(
                "adaptive child lacks its exact name",
            ))?;
            recovery_require(
                name == adaptive_child_name(
                    parent_name,
                    trial.index,
                    trial.run_index,
                    has_trial_suffix,
                ),
                "sealed adaptive outcome has a noncanonical child name",
            )?;
            children.insert(name.to_owned(), trial.content_identity.clone());
        }
    }
    recovery_require(
        children.len() == records.len(),
        "sealed outcomes contain an unknown adaptive trial",
    )?;
    Ok(children)
}

/// Recompute the current CR projection, never use a newer RV to bless sealed
/// rows. The archive stays immutable. Current child evidence may refresh a
/// retained row; without it, differing nonempty projections have no ordering.
fn recovered_status(
    resource: &Value,
    binding: &SweepControllerBinding,
    bundle: Value,
    mut observe_child: impl FnMut(&str) -> Result<Option<Value>>,
) -> Result<Value> {
    binding.validate(resource)?;
    let parent = bundle.get("parent").context("ready sweep lacks parent")?;
    recovery_require(
        spec_snapshot(resource)? == parent["specSnapshot"],
        "current spec/cancel/failure policy differs from the sealed snapshot",
    )?;
    let phase = parent["phase"]
        .as_str()
        .context("sealed parent lacks phase")?;
    if let Some(current) = resource
        .pointer("/status/phase")
        .and_then(Value::as_str)
        .filter(|value| terminal(value))
    {
        recovery_require(
            current == phase,
            "live terminal phase differs from sealed outcome",
        )?;
    }
    let current_runs = resource
        .pointer("/status/runs")
        .cloned()
        .unwrap_or_else(|| json!([]));
    let live = current_runs
        .as_array()
        .context("live sweep runs is not an array")?;
    let sealed = parent
        .get("runs")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let records = bundle
        .pointer("/children/children")
        .and_then(Value::as_array)
        .context("ready sweep lacks child outcomes")?;
    let count = |phase: &str| {
        records
            .iter()
            .filter(|record| record["status"] == phase)
            .count() as u64
    };
    recovery_require(
        records.iter().all(|record| {
            matches!(
                record["status"].as_str(),
                Some("Succeeded" | "Failed" | "Cancelled")
            )
        }),
        "sealed child outcome is invalid",
    )?;
    let mut expected_states = json!({"pending":0,"running":0,"completed":count("Succeeded"),"failed":count("Failed"),"cancelled":count("Cancelled")});
    if let Some(withheld) = parent.pointer("/runStates/notScheduled") {
        recovery_require(
            withheld.as_u64().is_some(),
            "sealed withheld count is invalid",
        )?;
        expected_states["notScheduled"] = withheld.clone();
    }
    recovery_require(
        parent["completedRuns"] == count("Succeeded")
            && parent["failedRuns"] == count("Failed")
            && parent["runStates"] == expected_states,
        "sealed counters disagree with child outcomes",
    )?;
    let policy: FailurePolicy = parent
        .pointer("/specSnapshot/failurePolicy")
        .cloned()
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or_default();
    recovery_require(
        policy.resolve_terminal_phase(
            count("Succeeded"),
            count("Failed"),
            count("Cancelled"),
            resource
                .pointer("/spec/cancel")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        ) == phase,
        "sealed phase disagrees with current failure/cancel policy",
    )?;
    let adaptive_identities = adaptive_recovery_identities(resource, parent, records)?;
    let mut fresh = BTreeMap::new();
    let mut all_outcomes_current = !records.is_empty();
    let mut seen = BTreeSet::new();
    for record in records {
        let name = record["name"].as_str().context("sealed child lacks name")?;
        recovery_require(
            seen.insert(name.to_owned()),
            "sealed child identity is ambiguous",
        )?;
        let Some(child) = observe_child(name)? else {
            all_outcomes_current = false;
            continue;
        };
        // A foreign/replaced child cannot lend authority to archived metrics.
        if validate_private_sweep_child(
            &child,
            name,
            &binding.name,
            &binding.uid,
            binding.child_generation(),
            &binding.epoch,
            None,
        )
        .is_err()
            || child
                .pointer("/metadata/uid")
                .and_then(Value::as_str)
                .is_none_or(str::is_empty)
        {
            all_outcomes_current = false;
            continue;
        }
        let child_epoch = child
            .pointer("/status/runEpoch")
            .filter(|value| !value.is_null())
            .map(|value| {
                value
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| value.to_string())
            })
            .unwrap_or_default();
        let Some(sealed_uid) = record["child_uid"].as_str().filter(|uid| !uid.is_empty()) else {
            // Older records can prove equal retained projections, not the
            // incarnation of a current execution lending new metrics.
            all_outcomes_current = false;
            continue;
        };
        recovery_require(
            child.pointer("/metadata/uid").and_then(Value::as_str) == Some(sealed_uid),
            "current child UID does not prove the sealed incarnation",
        )?;
        let sealed_epoch = record["child_run_epoch"].as_str().unwrap_or("");
        recovery_require(
            sealed_epoch.is_empty() || child_epoch == sealed_epoch,
            "current child result epoch differs from the sealed execution",
        )?;
        // The sealed incarnation of the sweep's own private child is observed,
        // so a run digest differing from its sealed adaptive identity is an
        // observed conflict, not an absent child that retained evidence may
        // stand in for.
        if let Some(expected) = adaptive_identities.get(name) {
            recovery_require(
                child
                    .pointer("/metadata/annotations")
                    .and_then(|annotations| annotations.get(PRIVATE_RUN_DIGEST))
                    .and_then(Value::as_str)
                    == Some(expected.as_str()),
                "current adaptive child run digest differs from its sealed trial identity",
            )?;
        }
        let child_phase = private_child_phase(&child);
        recovery_require(
            matches!(child_phase.as_str(), "Completed" | "Failed" | "Cancelled"),
            "current bound child is no longer terminal",
        )?;
        let view = static_child_view(name, &[], Some(&child), child_phase.clone());
        let outcome = if child_phase == "Completed" {
            if view
                .summary
                .as_ref()
                .is_none_or(|summary| observation(summary).metrics.is_empty())
            {
                all_outcomes_current = false;
                None
            } else {
                Some(if summary_failure(view.summary.as_ref()).is_some() {
                    "Failed"
                } else {
                    "Succeeded"
                })
            }
        } else {
            Some(child_phase.as_str())
        };
        if let Some(outcome) = outcome {
            recovery_require(
                Some(outcome) == record["status"].as_str(),
                "current child outcome differs from sealed terminal counters",
            )?;
        }
        fresh.insert(name.to_owned(), view);
    }
    // Sealed pre-terminal counters may be stale. Correcting them requires
    // current terminal outcomes, not merely an immutable sealed number.
    let counters_equal = ["completedRuns", "failedRuns"]
        .into_iter()
        .all(|key| resource.pointer(&format!("/status/{key}")) == parent.get(key))
        && ["pending", "running", "completed", "failed", "cancelled"]
            .into_iter()
            .all(|bucket| {
                resource.pointer(&format!("/status/runStates/{bucket}"))
                    == parent.pointer(&format!("/runStates/{bucket}"))
            });
    // An older archive without this native field leaves live bookkeeping alone.
    // A sealed count must agree or be recomputed from every named withheld child;
    // unrelated executed outcomes cannot prove an omitted cancellation acknowledgement.
    let withheld_equal = parent
        .pointer("/runStates/notScheduled")
        .is_none_or(|count| resource.pointer("/status/runStates/notScheduled") == Some(count));
    let mut withholding_current = withheld_equal;
    if !withheld_equal
        && let Some(names) = resource
            .pointer("/status/notScheduledChildren")
            .and_then(Value::as_array)
            .filter(|names| !names.is_empty())
    {
        let mut seen_withheld = BTreeSet::new();
        let mut observed_count = 0_u64;
        for name in names {
            let name = name.as_str().ok_or(AggregateRecoveryConflict(
                "withheld child identity is not a name",
            ))?;
            recovery_require(
                seen_withheld.insert(name),
                "duplicate withheld child identity",
            )?;
            if fresh
                .get(name)
                .is_some_and(|view| matches!(view.phase.as_str(), "Completed" | "Failed"))
            {
                continue;
            }
            if let Some(child) = observe_child(name)? {
                recovery_require(
                    validate_private_sweep_child(
                        &child,
                        name,
                        &binding.name,
                        &binding.uid,
                        binding.child_generation(),
                        &binding.epoch,
                        None,
                    )
                    .is_ok()
                        && child
                            .pointer("/metadata/uid")
                            .and_then(Value::as_str)
                            .is_some_and(|uid| !uid.is_empty())
                        && private_child_phase(&child) == "Cancelled",
                    "withheld child no longer proves the sealed count",
                )?;
            }
            observed_count += 1;
        }
        withholding_current = parent
            .pointer("/runStates/notScheduled")
            .and_then(Value::as_u64)
            == Some(observed_count);
    }
    recovery_require(
        (counters_equal || all_outcomes_current) && withholding_current,
        "terminal counters cannot be reconciled with current child outcomes",
    )?;
    for row in live.iter().chain(sealed.iter()) {
        recovery_require(
            row.is_object()
                && row
                    .get("metrics")
                    .is_none_or(|metrics| metrics.is_null() || metrics.is_object()),
            "recovery row or metrics projection has an invalid shape",
        )?;
    }
    let mut selected: Vec<sweep_rollup::SweepChildView> = Vec::new();
    for row in live {
        let matches = sealed
            .iter()
            .filter(|sealed| without_metrics(sealed) == without_metrics(row))
            .collect::<Vec<_>>();
        recovery_require(
            matches.len() == 1,
            "live row membership or nonmetric identity differs from the archive",
        )?;
        let sealed_row = matches[0];
        let name = row.get("childName").and_then(Value::as_str).unwrap_or("");
        let fresh_view = fresh.get(name);
        let fresh_row = fresh_view.map(sweep_rollup::run_entry);
        if let Some(fresh_row) = fresh_row.as_ref() {
            recovery_require(
                row_execution_identity(fresh_row) == row_execution_identity(row),
                "current child does not prove the retained row identity",
            )?;
        }
        if nonempty_metrics(row)
            && nonempty_metrics(sealed_row)
            && row.get("metrics") != sealed_row.get("metrics")
        {
            recovery_require(
                fresh_row.as_ref().is_some_and(nonempty_metrics),
                "different nonempty metric projections have no current child summary",
            )?;
        }
        if let Some(view) =
            fresh_view.filter(|view| nonempty_metrics(&sweep_rollup::run_entry(view)))
        {
            selected.push(view.clone());
        } else if !nonempty_metrics(row) && nonempty_metrics(sealed_row) {
            // This is missing-projection enrichment of an identical retained
            // row, not a claim that empty data has an older observation time.
            recovery_require(
                !name.is_empty(),
                "sealed enrichment lacks an exact child identity",
            )?;
            let mut view = static_child_view(
                name,
                &[],
                None,
                row["phase"].as_str().unwrap_or("").to_owned(),
            );
            view.exists = true;
            view.summary = sealed_row.get("metrics").cloned();
            selected.push(view);
        }
    }
    for row in &sealed {
        let matches = live
            .iter()
            .filter(|live| without_metrics(live) == without_metrics(row))
            .count();
        recovery_require(matches <= 1, "duplicate live row identity")?;
        if matches == 0 {
            let name = row["childName"]
                .as_str()
                .context("sealed row lacks childName")?;
            let view = fresh.get(name).ok_or(AggregateRecoveryConflict(
                "absent live row has no current bound child",
            ))?;
            let withheld = resource
                .pointer("/status/notScheduledChildren")
                .and_then(Value::as_array)
                .is_some_and(|names| names.iter().any(|value| value == name));
            recovery_require(
                !withheld || matches!(view.phase.as_str(), "Completed" | "Failed"),
                "cancelled withheld child cannot be restored from archive",
            )?;
            recovery_require(
                row_execution_identity(&sweep_rollup::run_entry(view))
                    == row_execution_identity(row),
                "current child no longer proves the absent row's identity",
            )?;
            let mut view = view.clone();
            if !nonempty_metrics(&sweep_rollup::run_entry(&view)) {
                view.summary = row.get("metrics").cloned();
            }
            selected.push(view);
        }
    }
    let (runs, truncated) = sweep_rollup::merge_terminal_runs(Some(&current_runs), &selected);
    let mut status = json!({"runStates": resource.pointer("/status/runStates").cloned().unwrap_or_else(|| json!({}))});
    add_complete_status(&mut status, bundle, binding)?;
    status["runs"] = runs;
    if truncated
        || resource
            .pointer("/status/runsTruncated")
            .and_then(Value::as_bool)
            == Some(true)
    {
        status["runsTruncated"] = json!(true);
    }
    Ok(status)
}

fn publish_status(resource: &Value, binding: &SweepControllerBinding, status: Value) -> Result<()> {
    aiperf_kube::client::publish_sweep_aggregate_status(
        &binding.name,
        &binding.namespace,
        &binding.uid,
        resource
            .pointer("/metadata/resourceVersion")
            .and_then(Value::as_str)
            .context("aggregate computation has no resourceVersion")?,
        status,
    )
    .map(|_| ())
}

/// Both static and adaptive terminal paths pass here before publishing a terminal phase.
pub(super) fn complete(
    resource: &Value,
    binding: &SweepControllerBinding,
    status: Value,
    names: &[String],
    observed_children: Option<&BTreeMap<String, Value>>,
    mut settle_wait: impl FnMut(Duration),
) -> Result<()> {
    // A concurrent rollup can invalidate the RV test. Retry that status write
    // without manufacturing an aggregation failure or starting the CR's TTL.
    //
    // Oracle `_tally_children` publishes `Aggregating` once every owned child
    // is terminal, guarded on a non-zero child total. Native aggregates
    // synchronously, so this is the only window in which that phase is
    // observable; a zero-child sweep skips it and resolves directly.
    let total_children = status
        .pointer("/runStates")
        .and_then(Value::as_object)
        .map(|states| {
            ["pending", "running", "completed", "failed", "cancelled"]
                .iter()
                .filter_map(|key| states.get(*key).and_then(Value::as_u64))
                .sum::<u64>()
        })
        .unwrap_or(0);
    let mut aggregation_running = json!({"aggregation": {"phase": "Running"}});
    if total_children > 0 {
        aggregation_running["phase"] = json!("Aggregating");
    }
    // Newly withheld identities must survive a crash or final publication
    // failure: excluded executions have no outcome record in the sealed bundle.
    if let Some(withheld) = status.get("notScheduledChildren") {
        aggregation_running["notScheduledChildren"] = withheld.clone();
    }
    // Persist the computed adaptive observations before sealing: recovery must
    // never pair terminal counters with the previous running planner journal.
    for key in ["adaptiveTrials", "adaptivePlanner"] {
        if let Some(value) = status.get(key) {
            aggregation_running[key] = value.clone();
        }
    }
    let snapshot_version = resource
        .pointer("/metadata/resourceVersion")
        .and_then(Value::as_str)
        .context("aggregate source has no resourceVersion")?;
    let Some(version) = aiperf_kube::client::publish_sweep_aggregate_status(
        &binding.name,
        &binding.namespace,
        &binding.uid,
        snapshot_version,
        aggregation_running,
    )?
    else {
        return Ok(());
    };
    // Advance only across our own successful phase publication, not a fresh
    // arbitrary GET that would bless a stale rollup.
    let mut resource = resource.clone();
    resource["metadata"]["resourceVersion"] = json!(version);
    let (mut status, bundle) = match produce(
        &resource,
        binding,
        status,
        names,
        observed_children,
        &mut settle_wait,
    ) {
        Ok(Some(produced)) => produced,
        Ok(None) => return Ok(()),
        Err(error) => {
            if error.is::<aiperf_kube::client::StatusWriteConflict>()
                || error.is::<AggregateRecoveryConflict>()
            {
                return Err(error);
            }
            let now = chrono::Utc::now().to_rfc3339();
            publish_status(
                &resource,
                binding,
                aggregation_failure_status(
                    &aiperf_core::model::exchange::redact::redact_diagnostic(error.to_string()),
                    &now,
                ),
            )?;
            return Err(error);
        }
    };
    add_complete_status(&mut status, bundle, binding)?;
    // A failed API patch retries a sealed bundle, never marks aggregation Failed.
    publish_status(&resource, binding, status)
}

fn validate_production_child(
    child: &Value,
    binding: &SweepControllerBinding,
    name: &str,
    expected_digest: Option<&str>,
    observed: Option<&Value>,
    is_adaptive: bool,
) -> Result<()> {
    recovery_require(
        !is_adaptive || expected_digest.is_some(),
        "adaptive producer child is absent from its trial journal",
    )?;
    validate_private_sweep_child(
        child,
        name,
        &binding.name,
        &binding.uid,
        binding.child_generation(),
        &binding.epoch,
        expected_digest,
    )
    .map_err(|error| -> anyhow::Error {
        if is_adaptive {
            error.context(AggregateRecoveryConflict(
                "adaptive producer child differs from its anchored trial identity",
            ))
        } else {
            error
        }
    })?;
    if is_adaptive {
        let Some(observed) = observed else {
            // Poll a submit/cancel race before attributing the new child to an
            // outcome in the still-unobserved durable row.
            return Err(aiperf_kube::client::StatusWriteConflict.into());
        };
        let uid = observed
            .pointer("/metadata/uid")
            .and_then(Value::as_str)
            .filter(|uid| !uid.is_empty())
            .ok_or(AggregateRecoveryConflict(
                "adaptive observation lacks child UID",
            ))?;
        recovery_require(
            child.pointer("/metadata/uid").and_then(Value::as_str) == Some(uid),
            "adaptive child was replaced before bundle publication",
        )?;
        if let Some(epoch) = job_run_epoch(observed) {
            recovery_require(
                job_run_epoch(child).as_ref() == Some(&epoch),
                "adaptive child result epoch changed before bundle publication",
            )?;
        } else if job_run_epoch(child).is_some() {
            return Err(aiperf_kube::client::StatusWriteConflict.into());
        }
        if private_child_phase(child) != private_child_phase(observed) {
            return Err(aiperf_kube::client::StatusWriteConflict.into());
        }
    }
    Ok(())
}

fn produce(
    resource: &Value,
    binding: &SweepControllerBinding,
    mut status: Value,
    names: &[String],
    observed_children: Option<&BTreeMap<String, Value>>,
    mut settle_wait: impl FnMut(Duration),
) -> Result<Option<(Value, Value)>> {
    let root = results_dir("/results");
    let expected_digests = adaptive_child_digests(resource, &status)?;
    let is_adaptive =
        resource.pointer("/spec/sweep/type").and_then(Value::as_str) == Some("adaptive_search");
    recovery_require(
        !is_adaptive || observed_children.is_some(),
        "adaptive producer lacks observed child identities",
    )?;
    let mut records = Vec::new();
    let mut summaries = Vec::new();
    let mut terminal_children = Vec::new();
    let mut not_scheduled = 0_u64;
    for name in names {
        let withheld = status
            .get("notScheduledChildren")
            .and_then(Value::as_array)
            .is_some_and(|names| names.iter().any(|withheld| withheld == name));
        let Some(mut child) = aiperf_kube::client::get_opt("AIPerfJob", name, &binding.namespace)?
        else {
            recovery_require(
                !is_adaptive
                    || observed_children
                        .and_then(|children| children.get(name))
                        .is_none(),
                "observed adaptive child disappeared before bundle publication",
            )?;
            not_scheduled += u64::from(withheld);
            anyhow::ensure!(
                withheld || resource.pointer("/spec/cancel").and_then(Value::as_bool) == Some(true),
                "terminal sweep child disappeared before aggregation"
            );
            continue;
        };
        let observed = observed_children.and_then(|children| children.get(name));
        let expected_digest = expected_digests.get(name).map(String::as_str);
        validate_production_child(
            &child,
            binding,
            name,
            expected_digest,
            observed,
            is_adaptive,
        )?;
        let phase = private_child_phase(&child);
        if !matches!(phase.as_str(), "Completed" | "Failed" | "Cancelled") {
            // Cancellation must not publish a terminal parent before children
            // acknowledge it. Do not expose an immutable, incomplete bundle.
            status["phase"] = json!("Running");
            status
                .as_object_mut()
                .context("sweep status must be an object")?
                .remove("completionTime");
            aiperf_kube::client::replace_status(
                "AIPerfSweep",
                &binding.name,
                &binding.namespace,
                &binding.uid,
                resource
                    .pointer("/metadata/resourceVersion")
                    .and_then(Value::as_str)
                    .context("aggregate snapshot has no resourceVersion")?,
                status,
            )?;
            return Ok(None);
        }
        if withheld && phase == "Cancelled" {
            // A withheld execution never entered the outcome buckets. Still
            // observe its terminal acknowledgement before sealing the parent.
            not_scheduled += 1;
            continue;
        }
        if phase == "Completed" {
            settle_child_summary(
                &mut child,
                binding,
                name,
                expected_digest,
                observed,
                is_adaptive,
                &mut settle_wait,
            )?;
            // Adaptive settling already validates every refreshed snapshot.
            // A static child's settled snapshot is checked here, including its
            // run-epoch label, before its run ConfigMap is read.
            if !is_adaptive {
                validate_production_child(
                    &child,
                    binding,
                    name,
                    expected_digest,
                    observed,
                    is_adaptive,
                )?;
            }
        }
        let config = aiperf_kube::client::get(
            "ConfigMap",
            &format!("aiperf-{name}-config"),
            &binding.namespace,
        )?;
        let child_binding =
            aiperf_kube::operator::handlers::private_sweep_child::private_sweep_child_binding(
                &child,
            )?
            .context("sweep child lacks its private run binding")?;
        anyhow::ensure!(
            child_binding.parent_name == binding.name && child_binding.parent_uid == binding.uid,
            "sweep child ConfigMap owner changed"
        );
        let run_config =
            aiperf_kube::operator::handlers::private_sweep_child::verified_private_run_config(
                &config,
                &child_binding,
            )?;
        let canonical: Value = serde_json::from_str(run_config)?;
        let run = canonical
            .pointer("/projection/run")
            .context("sweep child ConfigMap lacks run projection")?;
        let summary = if phase == "Completed" {
            child_summary(&child, binding, name).ok()
        } else {
            None
        };
        let mut record = child_record(&child, &phase, run)?;
        if phase == "Completed"
            && let Some(error) = summary_failure(summary.as_ref())
        {
            record["status"] = json!("Failed");
            record["error"] = json!(error);
        }
        records.push(record);
        let mut refreshed = static_child_view(name, &[], Some(&child), phase);
        refreshed.summary = summary.clone().or(refreshed.summary);
        terminal_children.push(refreshed);
        summaries.push(summary);
    }
    // Recompute from terminal observations: a withheld child can complete or
    // fail before cancellation takes effect and must then count normally.
    // Cancelled withheld children were excluded above, so they cannot acquire
    // a run row or appear in both outcome and notScheduled buckets.
    if status.pointer("/runStates/notScheduled").is_some() || not_scheduled > 0 {
        status["runStates"]["notScheduled"] = json!(not_scheduled);
    }
    let (runs, runs_truncated) =
        sweep_rollup::merge_terminal_runs(status.get("runs"), &terminal_children);
    status["runs"] = runs;
    if runs_truncated {
        status["runsTruncated"] = json!(true);
    }
    let files = build_files(resource, binding, &status, &records, &summaries)?;
    crate::sweep::publish::publish_kube_sweep_bundle(&root, &files)?;
    Ok(Some((status, load_bundle(&root, binding)?)))
}

pub(super) fn summary_failure(summary: Option<&Value>) -> Option<String> {
    let Some(summary) = summary.filter(|summary| !observation(summary).metrics.is_empty()) else {
        return Some(
            "No metrics found in child status/artifacts - run may have failed to complete"
                .to_owned(),
        );
    };
    if summary
        .pointer("/request_count/avg")
        .and_then(Value::as_f64)
        .is_none_or(|value| value == 0.0)
    {
        let errors = summary
            .pointer("/error_request_count/avg")
            .and_then(Value::as_f64)
            .filter(|value| value.is_finite() && *value > 0.0);
        return Some(errors.map_or_else(
            || "No requests completed".to_owned(),
            |errors| format!("All {:.0} requests failed", errors.trunc()),
        ));
    }
    None
}

/// Read an integer setting in `minimum..=maximum` (Python integer grammar).
///
/// Every failure is an [`aiperf_core::env::EnvError`] that names the variable
/// and the accepted range, never a generic "invalid sweep setting".
fn env_integer(name: &'static str, default: i64, minimum: i64, maximum: i64) -> Result<i64> {
    let Some(raw) = read_raw(name)? else {
        return Ok(default);
    };
    let range = format!("an integer in {minimum}..={maximum}");
    let value = aiperf_core::env::parse_python_int(&raw)
        .ok_or_else(|| aiperf_core::env::EnvError::new(name, format!("must be {range}")))?;
    if !(minimum..=maximum).contains(&value) {
        return Err(aiperf_core::env::EnvError::new(name, format!("must be {range}")).into());
    }
    Ok(value)
}

/// Read a finite number of seconds (or a unitless factor) in
/// `minimum..=maximum`, with the minimum excluded when `positive` (a duration
/// that must be greater than zero).
fn env_number(
    name: &'static str,
    default: f64,
    minimum: f64,
    maximum: f64,
    positive: bool,
) -> Result<f64> {
    let Some(raw) = read_raw(name)? else {
        return Ok(default);
    };
    let range = if positive {
        format!("a finite number greater than 0 and at most {maximum}")
    } else {
        format!("a finite number in {minimum}..={maximum}")
    };
    let value = aiperf_core::env::parse_oracle_float(&raw)
        .filter(|value| value.is_finite())
        .filter(|value| {
            (if positive {
                *value > minimum
            } else {
                *value >= minimum
            }) && *value <= maximum
        })
        .ok_or_else(|| aiperf_core::env::EnvError::new(name, format!("must be {range}")))?;
    Ok(value)
}

/// The summary-race settle policy: how often and how long the controller
/// re-reads a terminal child whose summary has not landed.
#[derive(Debug, PartialEq)]
struct SummaryRacePolicy {
    attempts: usize,
    seconds: f64,
}

fn summary_race_policy() -> Result<SummaryRacePolicy> {
    let attempts_name = SUMMARY_RACE_REFRESH_ATTEMPTS_ENV;
    let attempts = usize::try_from(env_integer(
        attempts_name,
        DEFAULT_SUMMARY_RACE_REFRESH_ATTEMPTS,
        0,
        200,
    )?)
    .map_err(|_| aiperf_core::env::EnvError::new(attempts_name, "exceeds the platform's usize"))?;
    let seconds = env_number(
        SUMMARY_RACE_REFRESH_SECONDS_ENV,
        DEFAULT_SUMMARY_RACE_REFRESH_SECONDS,
        0.0,
        60.0,
        true,
    )?;
    Ok(SummaryRacePolicy { attempts, seconds })
}

/// The operator results-API fetch policy.
#[derive(Debug, PartialEq)]
struct OperatorApiPolicy {
    attempts: usize,
    timeout_seconds: f64,
    initial_backoff_seconds: f64,
    backoff_multiplier: f64,
}

fn operator_api_policy() -> Result<OperatorApiPolicy> {
    let attempts_name = OPERATOR_API_MAX_ATTEMPTS_ENV;
    // At least one attempt: zero would never contact the operator and would
    // turn every completed child into a missing-summary failure.
    let attempts = usize::try_from(env_integer(
        attempts_name,
        DEFAULT_OPERATOR_API_MAX_ATTEMPTS,
        1,
        20,
    )?)
    .map_err(|_| aiperf_core::env::EnvError::new(attempts_name, "exceeds the platform's usize"))?;
    Ok(OperatorApiPolicy {
        attempts,
        timeout_seconds: env_number(
            OPERATOR_API_REQUEST_TIMEOUT_SECONDS_ENV,
            DEFAULT_OPERATOR_API_REQUEST_TIMEOUT_SECONDS,
            0.0,
            600.0,
            true,
        )?,
        initial_backoff_seconds: env_number(
            OPERATOR_API_INITIAL_BACKOFF_SECONDS_ENV,
            DEFAULT_OPERATOR_API_INITIAL_BACKOFF_SECONDS,
            0.0,
            60.0,
            false,
        )?,
        backoff_multiplier: env_number(
            OPERATOR_API_BACKOFF_MULTIPLIER_ENV,
            DEFAULT_OPERATOR_API_BACKOFF_MULTIPLIER,
            1.0,
            10.0,
            false,
        )?,
    })
}

fn settle_child_summary(
    child: &mut Value,
    binding: &SweepControllerBinding,
    name: &str,
    expected_digest: Option<&str>,
    observed: Option<&Value>,
    is_adaptive: bool,
    mut wait: impl FnMut(Duration),
) -> Result<()> {
    let SummaryRacePolicy { attempts, seconds } = summary_race_policy()?;
    let uid = child
        .pointer("/metadata/uid")
        .cloned()
        .context("terminal sweep child lacks UID")?;
    for _ in 0..attempts {
        if child
            .pointer("/status/summary")
            .and_then(Value::as_object)
            .is_some_and(|summary| !summary.is_empty())
            || child
                .pointer("/status/runEpoch")
                .is_some_and(|epoch| !epoch.is_null())
        {
            break;
        }
        // Preserve the configured delay before every refetch, including the first.
        wait(Duration::from_secs_f64(seconds));
        let Some(refreshed) = aiperf_kube::client::get_opt("AIPerfJob", name, &binding.namespace)?
        else {
            recovery_require(
                !is_adaptive,
                "observed adaptive child disappeared during summary settle",
            )?;
            break;
        };
        if is_adaptive {
            validate_production_child(&refreshed, binding, name, expected_digest, observed, true)?;
        } else {
            anyhow::ensure!(
                refreshed.pointer("/metadata/uid") == Some(&uid),
                "terminal sweep child identity changed during summary settle"
            );
        }
        *child = refreshed;
    }
    Ok(())
}

fn child_summary(child: &Value, binding: &SweepControllerBinding, name: &str) -> Result<Value> {
    if let Some(summary) = child
        .pointer("/status/summary")
        .filter(|summary| summary.as_object().is_some_and(|object| !object.is_empty()))
    {
        return Ok(summary.clone());
    }
    let epoch = child
        .pointer("/status/runEpoch")
        .filter(|epoch| !epoch.is_null())
        .context("completed sweep child has no result epoch yet")?;
    let epoch = epoch
        .as_str()
        .map(str::to_owned)
        .unwrap_or_else(|| epoch.to_string());
    anyhow::ensure!(
        aiperf_results::results_layout::is_epoch_key(&epoch),
        "completed sweep child has invalid result epoch"
    );
    let settings = aiperf_kube::operator::config::OperatorConfig::from_env()?;
    let url = format!(
        "{}/api/v1/results/{}/{}/runs/{}/profile_export",
        settings.service.base_url.trim_end_matches('/'),
        binding.namespace,
        name,
        epoch
    );
    let OperatorApiPolicy {
        attempts,
        timeout_seconds: timeout,
        initial_backoff_seconds: mut backoff,
        backoff_multiplier: multiplier,
    } = operator_api_policy()?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async {
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs_f64(timeout))
            .build()?;
        for attempt in 0..attempts {
            if let Ok(mut response) = client.get(&url).send().await {
                anyhow::ensure!(
                    !response.status().is_client_error(),
                    "operator child summary returned HTTP {}",
                    response.status()
                );
                if response.status().is_success() {
                    let mut bytes = Vec::new();
                    while let Some(chunk) = response
                        .chunk()
                        .await
                        .map_err(|_| anyhow::anyhow!("operator child summary read failed"))?
                    {
                        anyhow::ensure!(
                            bytes.len().saturating_add(chunk.len()) <= MAX_BUNDLE_BYTES,
                            "operator child summary exceeds bounded read"
                        );
                        bytes.extend_from_slice(&chunk);
                    }
                    return serde_json::from_slice(&bytes).context("decode operator child summary");
                }
            }
            if attempt + 1 < attempts {
                tokio::time::sleep(
                    Duration::try_from_secs_f64(backoff)
                        .context("sweep summary retry delay exceeds Duration")?,
                )
                .await;
                backoff *= multiplier;
            }
        }
        bail!("operator child summary request failed after bounded retries")
    })
}

fn child_record(child: &Value, phase: &str, run: &Value) -> Result<Value> {
    let variation = run
        .get("variation")
        .context("canonical sweep child lacks variation")?;
    let label = variation
        .get("label")
        .and_then(Value::as_str)
        .context("canonical sweep variation lacks label")?;
    let name = child
        .pointer("/metadata/name")
        .and_then(Value::as_str)
        .context("sweep child lacks name")?;
    let trial = sweep_trial_index_from_child_name(name);
    let index = variation
        .get("index")
        .and_then(Value::as_u64)
        .context("canonical sweep variation lacks index")?;
    let error = if phase == "Completed" {
        String::new()
    } else {
        child
            .pointer("/status/error")
            .or_else(|| child.pointer("/status/message"))
            .and_then(Value::as_str)
            .filter(|error| !error.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| format!("child terminal phase={phase}"))
    };
    Ok(redact_sweep_value(
        &json!({
            "namespace": child.pointer("/metadata/namespace").and_then(Value::as_str).context("sweep child lacks namespace")?,
            "name": name,
            "child_uid": child.pointer("/metadata/uid").and_then(Value::as_str).filter(|uid| !uid.is_empty()).context("sweep child lacks metadata.uid")?,
            "variation_index": index, "variation_label": label,
            "variation_values": serde_json::to_string(variation.get("values").context("canonical sweep variation lacks values")?)?,
            "trial_index": trial,
            "child_run_epoch": child.pointer("/status/runEpoch").filter(|epoch| !epoch.is_null()).map(|epoch| epoch.as_str().map(str::to_owned).unwrap_or_else(|| epoch.to_string())).unwrap_or_default(),
            "label": format!("run_{:04}", trial.unwrap_or(0) + 1),
            "status": if phase == "Completed" { "Succeeded" } else { phase }, "error": error
        }),
        "",
    ))
}

fn observation(summary: &Value) -> RunSummaryObservation {
    let metrics = summary
        .as_object()
        .into_iter()
        .flatten()
        .filter_map(|(name, value)| {
            let values = value.as_object()?;
            let stats = values
                .iter()
                .filter_map(|(key, value)| {
                    let stat = serde_json::from_value::<SummaryStat>(json!(key)).ok()?;
                    let value = value.as_f64().filter(|value| value.is_finite())?;
                    Some((stat, value))
                })
                .collect::<BTreeMap<_, _>>();
            (!stats.is_empty()).then(|| {
                (
                    name.clone(),
                    SummaryMetricObservation {
                        unit: values
                            .get("unit")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned(),
                        stats,
                    },
                )
            })
        })
        .collect();
    RunSummaryObservation {
        metrics,
        ..RunSummaryObservation::default()
    }
}

fn spec_snapshot(resource: &Value) -> Result<Value> {
    let mut spec = redact_sweep_value(&resource["spec"], "spec");
    let sweep = spec
        .get_mut("sweep")
        .and_then(Value::as_object_mut)
        .context("sweep snapshot lacks sweep object")?;
    for (key, value) in [
        ("cooldownSeconds", json!(0.0)),
        ("slaFilters", json!([])),
        ("postProcess", Value::Null),
        ("recipeName", Value::Null),
    ] {
        sweep.entry(key).or_insert(value);
    }
    if sweep.get("type").and_then(Value::as_str) != Some("adaptive_search") {
        sweep.entry("iterationOrder").or_insert(json!("repeated"));
        sweep.entry("sameSeed").or_insert(json!(false));
    } else {
        for (key, value) in [
            ("planner", json!("bayesian")),
            ("outcomeConstraints", json!([])),
            ("nInitialPoints", json!(5)),
            ("plateauWindow", json!(8)),
            ("plateauThreshold", json!(0.01)),
            ("improvementPatience", json!(10)),
            ("randomSeed", Value::Null),
            ("optunaSampler", json!("botorch")),
            ("optunaAcquisition", Value::Null),
            ("optunaTerminator", json!("none")),
            ("objectivePooling", json!("mean")),
            ("monotonicStabilityTrials", json!(2)),
            ("slaReplicates", json!(0)),
            ("slaPrecision", json!("normal")),
            ("slaWarmupSeconds", Value::Null),
            ("constraintMode", json!("penalty")),
            ("slaTiers", json!([])),
        ] {
            sweep.entry(key).or_insert(value);
        }
    }
    let multi = spec
        .as_object_mut()
        .context("sweep spec snapshot must be an object")?
        .entry("multiRun")
        .or_insert(json!({}));
    let multi = multi
        .as_object_mut()
        .context("sweep multiRun snapshot must be an object")?;
    for (key, value) in [
        ("numRuns", json!(1)),
        ("cooldownSeconds", json!(0.0)),
        ("confidenceLevel", json!(0.95)),
        ("setConsistentSeed", json!(true)),
        ("varySeedPerTrial", json!(false)),
        ("disableWarmupAfterFirst", json!(true)),
        ("convergence", Value::Null),
    ] {
        multi.entry(key).or_insert(value);
    }
    Ok(spec)
}

fn build_files(
    resource: &Value,
    binding: &SweepControllerBinding,
    status: &Value,
    records: &[Value],
    summaries: &[Option<Value>],
) -> Result<BTreeMap<PathBuf, Vec<u8>>> {
    let spec = spec_snapshot(resource)?;
    anyhow::ensure!(
        !records.is_empty() || spec.get("cancel").and_then(Value::as_bool) == Some(true),
        "no terminal child outcomes for non-cancelled sweep"
    );
    let count = |phase: &str| {
        records
            .iter()
            .filter(|child| child["status"] == phase)
            .count()
    };
    let completed = count("Succeeded");
    let failed = count("Failed");
    let cancelled = count("Cancelled");
    let mut children = records.to_vec();
    children.sort_by_key(|child| {
        (
            child["variation_index"].as_u64().unwrap_or(0),
            child["trial_index"].as_u64(),
        )
    });
    let policy: FailurePolicy = spec
        .get("failurePolicy")
        .cloned()
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or_default();
    let phase = policy.resolve_terminal_phase(
        completed as u64,
        failed as u64,
        cancelled as u64,
        spec.get("cancel").and_then(Value::as_bool).unwrap_or(false),
    );
    let mut parent = json!({
        "phase": phase, "totalVariations": status["totalVariations"],
        "completedRuns": completed, "failedRuns": failed, "cancelledRuns": cancelled,
        "runStates": {"pending": 0, "running": 0, "completed": completed, "failed": failed, "cancelled": cancelled},
        "specSnapshot": spec, "specSummary": sweep_spec_snapshot_from_parts(spec.get("sweep"), spec.get("multiRun")), "childRuns": records
    });
    if let Some(withheld) = status.pointer("/runStates/notScheduled") {
        parent["runStates"]["notScheduled"] = withheld.clone();
    }
    // Seal the refreshed rollup with the immutable bundle. A failed final
    // status PATCH resumes from this parent rather than reconstructing a
    // terminal status with the stale pre-settlement runs.
    if let Some(runs) = status.get("runs") {
        parent["runs"] = runs.clone();
    }
    if let Some(truncated) = status.get("runsTruncated") {
        parent["runsTruncated"] = truncated.clone();
    }
    for key in ["adaptiveTrials", "adaptivePlanner"] {
        if let Some(value) = status.get(key) {
            parent[key] = value.clone();
        }
    }
    let manifest = json!({
        "sweep": binding.name, "sweep_namespace": binding.namespace, "sweep_uid": binding.uid,
        "sweep_epoch": binding.epoch, "total_variations": if spec.pointer("/sweep/type").and_then(Value::as_str) == Some("adaptive_search") { json!(1) } else { status["totalVariations"].clone() },
        "completed_runs": completed, "failed_runs": failed, "cancelled_runs": cancelled,
        "child_runs": records.iter().map(|child| json!({"label": child["label"], "status": child["status"], "error": child["error"]})).collect::<Vec<_>>()
    });
    let dir = relative(binding);
    let mut files = BTreeMap::new();
    for (path, value) in [
        (dir.join("aggregate.json"), parent),
        (
            dir.join("children.json"),
            json!({"sweep_run_epoch": binding.epoch, "children": children}),
        ),
        (dir.join("sweep_aggregate/manifest.json"), manifest),
    ] {
        files.insert(path, serde_json::to_vec_pretty(&value)?);
    }
    let confidence = spec
        .pointer("/multiRun/confidenceLevel")
        .and_then(aiperf_kube::jobs::coerce_json_float)
        .unwrap_or(0.95);
    let cooldown = spec
        .pointer("/multiRun/cooldownSeconds")
        .and_then(aiperf_kube::jobs::coerce_json_float)
        .unwrap_or(0.0);
    let mut groups: BTreeMap<u64, Vec<(Value, ProfileRunResult)>> = BTreeMap::new();
    for (record, summary) in records.iter().zip(summaries) {
        let error = record["error"]
            .as_str()
            .filter(|error| !error.is_empty())
            .map(str::to_owned);
        let outcome = match record["status"].as_str() {
            Some("Succeeded") => ProfileRunOutcome::Succeeded(observation(
                summary
                    .as_ref()
                    .context("successful sweep child lacks summary")?,
            )),
            Some("Cancelled") => ProfileRunOutcome::Cancelled { error },
            _ => ProfileRunOutcome::Failed { error },
        };
        let result = ProfileRunResult {
            zero_based_index: record["trial_index"].as_u64().unwrap_or(0) as u32,
            label: record["label"].as_str().unwrap_or("").to_owned(),
            artifact_dir: PathBuf::new(),
            outcome,
            submission: None,
        };
        groups
            .entry(record["variation_index"].as_u64().unwrap_or(0))
            .or_default()
            .push((record.clone(), result));
    }
    let mut cells = Vec::new();
    for group in groups.values() {
        let record = &group[0].0;
        let label = record["variation_label"].as_str().unwrap_or("");
        let parameters = serde_json::from_str::<BTreeMap<String, Value>>(
            record["variation_values"].as_str().unwrap_or(""),
        )
        .unwrap_or_default()
        .into_iter()
        .collect();
        let results = group
            .iter()
            .map(|(_, result)| result.clone())
            .collect::<Vec<_>>();
        let failed_records = results
            .iter()
            .filter_map(|result| match &result.outcome {
                ProfileRunOutcome::Succeeded(_) => None,
                ProfileRunOutcome::Failed { error } | ProfileRunOutcome::Cancelled { error } => {
                    Some(aiperf_core::model::report::aggregate_output::FailedTrial {
                        label: result.label.clone(),
                        error: error.clone(),
                    })
                }
            })
            .collect::<Vec<_>>();
        let successes = results
            .iter()
            .filter_map(|result| match &result.outcome {
                ProfileRunOutcome::Succeeded(summary) => Some(summary),
                _ => None,
            })
            .collect::<Vec<_>>();
        cells.push(match successes.as_slice() {
            [] => SweepCellAggregate::failed(label, parameters, failed_records),
            [summary] if results.len() == 1 => SweepCellAggregate::from_single_observation(
                label,
                parameters,
                (*summary).clone(),
                failed_records,
            ),
            _ => SweepCellAggregate::from_confidence(
                label,
                parameters,
                aggregate_confidence(&results, confidence, cooldown)?,
            ),
        });
    }
    if completed > 0 {
        let is_adaptive =
            spec.pointer("/sweep/type").and_then(Value::as_str) == Some("adaptive_search");
        if status["totalVariations"] == 1 && !is_adaptive {
            let results = groups
                .values()
                .flatten()
                .map(|(_, result)| result.clone())
                .collect::<Vec<_>>();
            let aggregate = aggregate_confidence(&results, confidence, cooldown)?;
            files.insert(
                dir.join("sweep_aggregate/profile_export_aiperf_aggregate.json"),
                aiperf_results::export::aggregate_confidence::render_confidence_json(&aggregate)?,
            );
            files.insert(
                dir.join("sweep_aggregate/profile_export_aiperf_aggregate.csv"),
                aiperf_results::export::aggregate_confidence::render_confidence_csv(&aggregate)?,
            );
        } else {
            let mode = spec
                .pointer("/sweep/iterationOrder")
                .and_then(Value::as_str)
                .unwrap_or("repeated");
            let (json, csv) = crate::sweep::publish::render_kube_sweep_reports(
                mode,
                confidence,
                cells,
                &spec["sweep"],
            )?;
            files.insert(
                dir.join("sweep_aggregate/profile_export_aiperf_sweep.json"),
                json,
            );
            files.insert(
                dir.join("sweep_aggregate/profile_export_aiperf_sweep.csv"),
                csv,
            );
        }
    }
    Ok(files)
}

#[cfg(test)]
#[path = "sweep_aggregate_concurrency_tests.rs"]
mod concurrency_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn binding() -> SweepControllerBinding {
        SweepControllerBinding {
            name: "sweep".into(),
            namespace: "bench".into(),
            uid: "parent-uid".into(),
            generation: 1,
            epoch: "1778027130".into(),
        }
    }

    #[test]
    fn aggregation_failure_status_clears_the_current_child_pointer() {
        let status = aggregation_failure_status("boom", "2026-01-01T00:00:00Z");
        assert_eq!(status["phase"], "Failed");
        assert_eq!(status["aggregation"]["phase"], "Failed");
        assert_eq!(status["currentChildRef"], Value::Null);
        assert!(
            status.as_object().unwrap().contains_key("currentChildRef"),
            "a failed aggregation must publish an explicit null pointer"
        );
    }

    fn fixture(adaptive: bool) -> (Value, Value, Vec<Value>, Vec<Option<Value>>) {
        let resource = json!({"spec": {
            "sweep": {"type": if adaptive { "adaptive_search" } else { "grid" }, "parameters": {"concurrency": [1, 2]}},
            "multiRun": {"numRuns": 2, "confidenceLevel": 0.95},
            "benchmark": {"endpoint": {"apiKey": "never-persist-this"}}
        }});
        let records = (0..2).map(|index| json!({
            "namespace": "bench", "name": format!("sweep-v{index:02}-t0"),
            "variation_index": index, "variation_label": format!("concurrency={}", index+1),
            "variation_values": format!("{{\"concurrency\":{}}}", index+1),
            "trial_index": 0, "child_run_epoch": "1778027131", "label": "run_0001", "status": "Succeeded", "error": ""
        })).collect();
        let summaries = vec![
            Some(json!({"request_throughput": {"avg": 10.0, "unit": "requests/sec"}})),
            Some(json!({"request_throughput": {"avg": 20.0, "unit": "requests/sec"}})),
        ];
        (
            resource,
            json!({"phase": "Succeeded", "totalVariations": 2}),
            records,
            summaries,
        )
    }

    #[test]
    fn aggregate_numeric_settings_use_the_shared_lax_multirun_coercion() {
        let binding = binding();
        for (adaptive, total_variations, report_kind) in [
            (false, 2, "sweep"),
            (true, 1, "sweep"),
            (false, 1, "aggregate"),
        ] {
            let (mut resource, mut status, records, summaries) = fixture(adaptive);
            status["totalVariations"] = json!(total_variations);
            resource["spec"]["multiRun"]["confidenceLevel"] = json!(0.9);
            resource["spec"]["multiRun"]["cooldownSeconds"] = json!(1.25);
            let numeric = build_files(&resource, &binding, &status, &records, &summaries).unwrap();
            let report = relative(&binding)
                .join("sweep_aggregate")
                .join(format!("profile_export_aiperf_{report_kind}"));
            let numeric_json: Value =
                serde_json::from_slice(&numeric[&report.with_extension("json")]).unwrap();
            assert_eq!(numeric_json["metadata"]["confidence_level"], 0.9);
            if report_kind == "aggregate" {
                assert_eq!(numeric_json["metadata"]["cooldown_seconds"], 1.25);
            }
            for (confidence, cooldown) in [(" 0.9 ", " 1.25 "), ("9e-1", "1.2_5")] {
                let mut strings = resource.clone();
                strings["spec"]["multiRun"]["confidenceLevel"] = json!(confidence);
                strings["spec"]["multiRun"]["cooldownSeconds"] = json!(cooldown);
                let coerced =
                    build_files(&strings, &binding, &status, &records, &summaries).unwrap();
                // The parent snapshots preserve authored scalars. Compare the
                // numeric reports, with non-default values to detect fallback.
                for extension in ["json", "csv"] {
                    let path = report.with_extension(extension);
                    assert_eq!(
                        coerced[&path], numeric[&path],
                        "{report_kind} {extension}: valid Pydantic-lax strings must not reset confidence or cooldown to defaults"
                    );
                }
            }
        }
    }

    #[test]
    fn sweep_aggregate_terminal_outcomes_seal_parent_and_ready_attestation() {
        let cases: [(&[&str], bool, &str, bool); 4] = [
            (&["Failed", "Failed"], false, "Failed", false),
            (&["Succeeded", "Failed"], false, "PartiallyFailed", false),
            (&["Cancelled", "Cancelled"], false, "Cancelled", true),
            (&[], true, "Cancelled", true),
        ];
        for (statuses, cancel_requested, expected_phase, expected_cancelled) in cases {
            let (mut resource, status, mut records, mut summaries) = fixture(false);
            resource["spec"]["cancel"] = json!(cancel_requested);
            for (record, outcome) in records.iter_mut().zip(statuses.iter()) {
                record["status"] = json!(outcome);
            }
            if statuses.is_empty() {
                records.clear();
                summaries.clear();
            }
            let files = build_files(&resource, &binding(), &status, &records, &summaries)
                .expect("build terminal aggregate files");
            let root = tempfile::tempdir().expect("create aggregate result root");
            crate::sweep::publish::publish_kube_sweep_bundle(root.path(), &files)
                .expect("publish terminal aggregate bundle");
            let bundle = load_bundle(root.path(), &binding()).expect("load sealed bundle");
            assert_eq!(bundle["parent"]["phase"], expected_phase);
            let ready = read_json(
                root.path(),
                Path::new(aiperf_results::results_layout::READY_MARKER_NAME),
            )
            .expect("read ready marker")
            .expect("ready marker must exist");
            assert_eq!(
                ready,
                json!({
                    "ready": true,
                    "was_cancelled": expected_cancelled,
                    "partial": false,
                    "terminal_phase": expected_phase,
                })
            );
        }
    }

    #[test]
    fn sweep_aggregate_build_files_rejects_zero_noncancelled_outcomes() {
        let (resource, status, _, _) = fixture(false);
        let error = build_files(&resource, &binding(), &status, &[], &[])
            .expect_err("zero non-cancelled outcomes must not derive Succeeded");
        assert!(
            format!("{error:#}").contains("no terminal child outcomes"),
            "{error:#}"
        );
    }

    #[test]
    fn sweep_aggregate_produce_rejects_zero_noncancelled_outcomes_before_ready() {
        let root = tempfile::tempdir().expect("create aggregate result root");
        let results = root.path().to_str().unwrap();
        if crate::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(sweep_aggregate_produce_rejects_zero_noncancelled_outcomes_before_ready)
            ),
            &[("AIPERF_RESULTS_DIR", Some(results))],
        ) {
            assert!(
                !root
                    .path()
                    .join(aiperf_results::results_layout::READY_MARKER_NAME)
                    .exists()
            );
            return;
        }
        let (resource, status, _, _) = fixture(false);
        let error = produce(&resource, &binding(), status, &[], None, |_| {})
            .expect_err("zero non-cancelled outcomes must not publish readiness");
        assert!(
            format!("{error:#}").contains("no terminal child outcomes"),
            "{error:#}"
        );
    }

    #[test]
    fn sweep_aggregate_private_config_bytes_refuse_before_publication() {
        super::concurrency_tests::run_case(
            "private_config_bytes",
            concat!(
                module_path!(),
                "::",
                stringify!(sweep_aggregate_private_config_bytes_refuse_before_publication)
            ),
        );
    }

    #[test]
    fn sweep_aggregate_private_config_rehashed_bytes_refuse_before_publication() {
        super::concurrency_tests::run_case(
            "private_config_rehashed_bytes",
            concat!(
                module_path!(),
                "::",
                stringify!(sweep_aggregate_private_config_rehashed_bytes_refuse_before_publication)
            ),
        );
    }

    #[test]
    fn sweep_aggregate_private_config_mutability_refuses_before_publication() {
        super::concurrency_tests::run_case(
            "private_config_mutable",
            concat!(
                module_path!(),
                "::",
                stringify!(sweep_aggregate_private_config_mutability_refuses_before_publication)
            ),
        );
    }

    #[test]
    fn sweep_aggregate_private_config_generation_refuses_before_publication() {
        super::concurrency_tests::run_case(
            "private_config_generation",
            concat!(
                module_path!(),
                "::",
                stringify!(sweep_aggregate_private_config_generation_refuses_before_publication)
            ),
        );
    }

    #[test]
    fn sweep_aggregate_produce_pending_child_restores_running_without_ready() {
        super::concurrency_tests::run_case(
            "pending",
            concat!(
                module_path!(),
                "::",
                stringify!(sweep_aggregate_produce_pending_child_restores_running_without_ready)
            ),
        );
    }

    #[test]
    fn sweep_aggregate_static_and_adaptive_bundles_unlock_the_sidecar_and_harvest_trigger() {
        for adaptive in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let binding = binding();
            let (resource, mut status, records, summaries) = fixture(adaptive);
            let sealed_runs = json!([{
                "childName": "sealed-child",
                "metrics": {"request_throughput": {"avg": 10.0}}
            }]);
            status["runs"] = sealed_runs.clone();
            status["runsTruncated"] = json!(true);
            let files = build_files(&resource, &binding, &status, &records, &summaries).unwrap();
            assert_eq!(direct_result_listing(root.path()).unwrap()["ready"], false);
            assert_eq!(
                direct_result_listing(root.path()).unwrap()["files"],
                json!([])
            );
            crate::sweep::publish::publish_kube_sweep_bundle(root.path(), &files).unwrap();
            let listing = direct_result_listing(root.path()).unwrap();
            assert_eq!(listing["ready"], true);
            let listed = listing["files"]
                .as_array()
                .unwrap()
                .iter()
                .map(|file| file["name"].as_str().unwrap())
                .collect::<Vec<_>>();
            for filename in [
                "aggregate.json",
                "children.json",
                "sweep_aggregate/manifest.json",
                "sweep_aggregate/profile_export_aiperf_sweep.json",
                "sweep_aggregate/profile_export_aiperf_sweep.csv",
            ] {
                assert!(
                    listed.contains(&format!("bench/sweeps/sweep/1778027130/{filename}").as_str())
                );
            }
            let bundle = load_bundle(root.path(), &binding).unwrap();
            assert_eq!(bundle["parent"]["completedRuns"], 2);
            assert_eq!(bundle["parent"]["runs"], sealed_runs);
            assert_eq!(bundle["parent"]["runsTruncated"], true);
            assert_eq!(
                bundle["parent"]["specSummary"]["sweep_type"],
                if adaptive { "adaptive_search" } else { "grid" }
            );
            if adaptive {
                assert_eq!(
                    bundle["parent"]["specSnapshot"]["sweep"]["planner"],
                    "bayesian"
                );
                assert_eq!(
                    bundle["parent"]["specSnapshot"]["sweep"]["objectivePooling"],
                    "mean"
                );
                assert!(
                    bundle["parent"]["specSnapshot"]["sweep"]
                        .get("iterationOrder")
                        .is_none()
                );
            }
            assert_eq!(bundle["children"]["children"], json!(records));
            assert!(
                !serde_json::to_string(&bundle)
                    .unwrap()
                    .contains("never-persist-this")
            );
            assert_eq!(
                bundle["parent"]["runStates"],
                json!({"pending":0,"running":0,"completed":2,"failed":0,"cancelled":0})
            );
            assert_eq!(bundle["confidence"]["metadata"]["num_combinations"], 2);
            status["runs"] = json!([]);
            status["runsTruncated"] = json!(false);
            add_complete_status(&mut status, bundle, &binding).unwrap();
            assert_eq!(status["runs"], sealed_runs);
            assert_eq!(status["runsTruncated"], true);
            // The on-disk parent keeps `runs` for resume, but the inline mirror
            // must not duplicate the array inside the byte budget.
            assert!(status["aggregate"]["parent"].get("runs").is_none());
            assert!(status["aggregate"]["parent"].get("runsTruncated").is_none());
            // These are the early gates in the unchanged operator's
            // resolve_sweep_harvest_identity, reached from on_aggregation_complete.
            assert_eq!(status["aggregation"]["phase"], "Complete");
            assert_eq!(status["aggregation"]["error"], "");
            // The producer writes the CRD's int64; the epoch-path grammar
            // check runs on its decimal spelling.
            let run_epoch = status["runEpoch"]
                .as_i64()
                .expect("runEpoch is published as an int64");
            assert_eq!(run_epoch, 1778027130);
            assert!(aiperf_results::results_layout::is_epoch_key(
                &run_epoch.to_string()
            ));
            assert!(!binding.uid.is_empty());
            assert_eq!(status["resultsAvailable"], false);
            assert_eq!(status["phase"], "Succeeded");
            assert_eq!(status["currentChildRef"], Value::Null);
            assert_eq!(
                status["aggregateRef"]["apiPath"],
                "/api/results/files/bench/sweeps/sweep/1778027130/aggregate.json"
            );
            assert!(status["aggregateRef"].get("url").is_none());
            assert_eq!(status["completedAt"], status["completionTime"]);
            assert_eq!(status["aggregation"]["completedAt"], status["completedAt"]);
            assert!(
                crate::sweep::publish::publish_kube_sweep_bundle(root.path(), &files).is_err(),
                "ready bundle must not mutate on restart"
            );
        }
    }

    #[test]
    fn sweep_aggregate_canonical_labels_and_redacted_collisions_do_not_abort() {
        let child = json!({"metadata": {"namespace": "bench", "name": "sweep-v00-t0", "uid":"child-uid", "labels": {"aiperf.nvidia.com/variation-label": "truncated"}}, "status": {"runEpoch": 1778027131}});
        let label = "phases.profiling.concurrency=10, phases.profiling.request_rate=5";
        let run = json!({"variation": {"index": 0, "label": label, "values": {"phases.profiling.concurrency":10}}});
        let record = child_record(&child, "Completed", &run).unwrap();
        assert_eq!(record["variation_label"], label);
        assert_eq!(record["child_run_epoch"], "1778027131");
        assert_eq!(record["child_uid"], "child-uid");
        let (resource, status, mut records, summaries) = fixture(false);
        records[1]["variation_label"] = records[0]["variation_label"].clone();
        assert!(
            build_files(&resource, &binding(), &status, &records, &summaries).is_ok(),
            "redacted display labels are not aggregation identity"
        );
    }

    #[test]
    fn sweep_aggregate_summary_classification_matches_oracle_failures() {
        assert_eq!(
            summary_failure(None).as_deref(),
            Some("No metrics found in child status/artifacts - run may have failed to complete")
        );
        assert_eq!(
            summary_failure(Some(&json!({"was_cancelled": false}))).as_deref(),
            Some("No metrics found in child status/artifacts - run may have failed to complete")
        );
        assert_eq!(
            summary_failure(Some(
                &json!({"request_count": {"avg":0}, "error_request_count": {"avg":12}})
            ))
            .as_deref(),
            Some("All 12 requests failed")
        );
        assert_eq!(
            summary_failure(Some(&json!({"request_latency": {"avg":12}}))).as_deref(),
            Some("No requests completed")
        );
        assert_eq!(
            summary_failure(Some(&json!({"request_count": {"avg":1}}))),
            None
        );
    }

    #[test]
    fn sweep_aggregate_uses_repeated_default_sla_policy_and_pareto_metadata() {
        let root = tempfile::tempdir().unwrap();
        let (mut resource, status, records, summaries) = fixture(false);
        resource["spec"]["sweep"]["slaFilters"] =
            json!([{"metricTag":"request_throughput", "stat":"avg", "op":"gt", "threshold":15.0}]);
        resource["spec"]["sweep"]["recipeName"] = json!("concurrency-ramp");
        let files = build_files(&resource, &binding(), &status, &records, &summaries).unwrap();
        crate::sweep::publish::publish_kube_sweep_bundle(root.path(), &files).unwrap();
        let bundle = load_bundle(root.path(), &binding()).unwrap();
        assert_eq!(bundle["confidence"]["metadata"]["sweep_mode"], "repeated");
        assert_eq!(
            bundle["confidence"]["metadata"]["sla_constraints"]["feasible_count"],
            1
        );
        assert_eq!(
            bundle["confidence"]["metadata"]["pareto_axes"]["x_metric"],
            "request_latency"
        );
        assert_eq!(
            bundle["parent"]["specSnapshot"]["sweep"]["iterationOrder"],
            "repeated"
        );
        assert_eq!(bundle["parent"]["specSnapshot"]["sweep"]["sameSeed"], false);
    }

    #[test]
    fn sweep_aggregate_pure_multi_run_uses_confidence_mirror_and_cancelled_bucket() {
        let (resource, mut status, mut records, summaries) = fixture(false);
        status["totalVariations"] = json!(1);
        records[1]["variation_index"] = json!(0);
        records[1]["status"] = json!("Cancelled");
        records[1]["trial_index"] = json!(1);
        let files = build_files(&resource, &binding(), &status, &records, &summaries).unwrap();
        let root = tempfile::tempdir().unwrap();
        crate::sweep::publish::publish_kube_sweep_bundle(root.path(), &files).unwrap();
        let bundle = load_bundle(root.path(), &binding()).unwrap();
        assert_eq!(bundle["parent"]["cancelledRuns"], 1);
        assert_eq!(bundle["parent"]["failedRuns"], 0);
        assert_eq!(bundle["confidence"]["metadata"]["num_profile_runs"], 2);
        assert!(
            files
                .keys()
                .any(|path| path.ends_with("profile_export_aiperf_aggregate.json"))
        );
    }

    #[test]
    fn sweep_aggregate_complete_and_resume_publish_a_summary_refreshed_after_the_terminal_rollup() {
        super::concurrency_tests::run_case("final_500", concat!(module_path!(), "::", stringify!(sweep_aggregate_complete_and_resume_publish_a_summary_refreshed_after_the_terminal_rollup)));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn sweep_aggregate_complete_reaches_the_real_operator_harvest_handler() {
        use aiperf_kube::operator::engine::{
            cancellation::CancellationRegistry,
            clock::EngineClock,
            events::{EventApi, PostingSettings, spawn_poster},
            handler::{HandlerArgs, HandlerKind, Reason},
            patch::Patch,
        };
        use std::{
            cell::RefCell,
            rc::Rc,
            sync::{Arc, Mutex},
        };
        struct NoEvents;
        impl EventApi for NoEvents {
            fn post_event<'a>(
                &'a self,
                _: &'a str,
                _: &'a Value,
            ) -> std::pin::Pin<
                Box<
                    dyn Future<
                            Output = Result<(), aiperf_kube::operator::engine::error::EngineError>,
                        > + 'a,
                >,
            > {
                Box::pin(async { Ok(()) })
            }
        }
        tokio::task::LocalSet::new().run_until(async {
            let requested = Arc::new(Mutex::new(Vec::new()));
            let observed = Arc::clone(&requested);
            let client = KubeClient::new(tower::service_fn(move |request: Request<kube::client::Body>| {
                observed.lock().unwrap().push(request.uri().path().to_owned());
                async { Ok::<_, Infallible>(Response::builder().status(404).header("content-type", "application/json").body(Full::new(Bytes::from_static(br#"{"kind":"Status","apiVersion":"v1","status":"Failure","message":"missing","reason":"NotFound","code":404}"#))).unwrap()) }
            }), "bench");
            let root = tempfile::tempdir().unwrap();
            let clock = EngineClock::real().unwrap();
            let config = aiperf_kube::operator::config::OperatorConfig::from_map(&BTreeMap::new()).unwrap();
            let index = aiperf_kube::runs_index::RunsIndex::open(&root.path().join("index.sqlite")).unwrap();
            let ctx = aiperf_kube::operator::handlers::HandlerContext::new(client, clock.clone(), Arc::new(config), Arc::new(aiperf_kube::operator::objects::environment::ManifestEnvironment::default()), root.path().to_path_buf(), Arc::new(index), Rc::new(CancellationRegistry::new(200)), None);
            let poster = spawn_poster(Rc::new(NoEvents), PostingSettings::default(), clock.clone());
            let args = |status: Value| HandlerArgs {
                kind: HandlerKind::Cause(Reason::Resume),
                body: Rc::new(json!({"metadata": {"name": "sweep", "namespace": "bench", "uid": "parent-uid"}, "status": status})),
                patch: Rc::new(RefCell::new(Patch::new())), old: Rc::new(None), new: Rc::new(None), diff: Rc::new(Vec::new()), initial: true, deleted: false, event_type: None, retry: 0, started_utc_ns: 0, runtime: Duration::ZERO, events: poster.sink(), clock: clock.clone(),
            };
            aiperf_kube::operator::handlers::sweep::on_aggregation_complete(&ctx, args(json!({"runEpoch": "1778027130"}))).await.unwrap();
            assert!(requested.lock().unwrap().is_empty(), "unpublished controller status must not start harvest");
            let (resource, mut status, records, summaries) = fixture(false);
            let files = build_files(&resource, &binding(), &status, &records, &summaries).unwrap();
            crate::sweep::publish::publish_kube_sweep_bundle(root.path(), &files).unwrap();
            add_complete_status(&mut status, load_bundle(root.path(), &binding()).unwrap(), &binding()).unwrap();
            aiperf_kube::operator::handlers::sweep::on_aggregation_complete(&ctx, args(status)).await.unwrap();
            assert_eq!(*requested.lock().unwrap(), vec!["/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfsweeps/sweep"], "generated Complete status must pass the real handler's phase/epoch/UID gates and check the live parent");
            poster.stop().await;
        }).await;
    }

    /// Without any budget pressure, the inline parent is retained but never
    /// carries the adaptive journal, which is restored as top-level status.
    #[test]
    fn sweep_aggregate_inline_parent_omits_the_adaptive_journal_it_restores() {
        let trials = json!([{"trialId": "suggestion-0", "phase": "Completed"}]);
        let planner = json!({"historyDigest": "sha256:journal"});
        let bundle = json!({"parent": {
            "phase": "Succeeded", "completedRuns": 1, "failedRuns": 0,
            "runs": [{"label": "run_0001"}],
            "adaptiveTrials": trials, "adaptivePlanner": planner,
        }});
        let mut status = json!({});
        add_complete_status(&mut status, bundle, &binding()).unwrap();
        let parent = status
            .pointer("/aggregate/parent")
            .and_then(Value::as_object)
            .expect("an unpadded bundle keeps its inline parent");
        assert_eq!(parent["phase"], "Succeeded");
        for key in ["adaptiveTrials", "adaptivePlanner", "runs"] {
            assert!(!parent.contains_key(key), "{key}");
        }
        assert_eq!(status["adaptiveTrials"], trials);
        assert_eq!(status["adaptivePlanner"], planner);
        assert_eq!(status["runs"], json!([{"label": "run_0001"}]));
    }

    #[test]
    fn sweep_aggregate_inline_budget_drops_mirrors_without_truncating_disk_inputs() {
        let mut bundle = json!({"parent": {"phase": "Succeeded"}, "children": {"sweep_run_epoch": "1778027130", "children": [{"label": "x".repeat(2000)}]}, "confidence": {"huge": "x".repeat(2000)}});
        fit_bundle(&mut bundle, 400).unwrap();
        assert!(bundle.get("confidence").is_none());
        assert_eq!(bundle["childrenTruncated"]["included"], 0);
        assert_eq!(bundle["childrenTruncated"]["total"], 1);
        assert_eq!(bundle["parent"]["phase"], "Succeeded");
        fit_bundle(&mut bundle, 1).unwrap();
        assert_eq!(bundle, json!({}));
    }

    #[test]
    fn sweep_aggregate_ready_preserves_sampling_design_and_search_history() {
        let root = tempfile::tempdir().unwrap();
        let binding = binding();
        let dir = relative(&binding);
        crate::sweep::publish::publish_kube_sweep_sampling_design(
            root.path(),
            &dir,
            b"{\"design\":1}",
            b"{\"provenance\":1}",
        )
        .unwrap();
        crate::sweep::publish::publish_search_history(
            root.path(),
            &dir,
            &json!({"iterations": [1]}),
        )
        .unwrap();
        let (resource, status, records, summaries) = fixture(true);
        let files = build_files(&resource, &binding, &status, &records, &summaries).unwrap();
        crate::sweep::publish::publish_kube_sweep_bundle(root.path(), &files).unwrap();
        for (path, expected) in [
            ("sweep_aggregate/sampling_design.json", json!({"design":1})),
            (
                "sweep_aggregate/sampling_design_provenance.json",
                json!({"provenance":1}),
            ),
            ("search_history.json", json!({"iterations":[1]})),
        ] {
            assert_eq!(
                read_json(root.path(), &dir.join(path)).unwrap(),
                Some(expected)
            );
            assert!(
                direct_result_listing(root.path()).unwrap()["files"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|entry| entry["name"] == dir.join(path).to_string_lossy().as_ref())
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn sweep_aggregate_symlinked_epoch_fails_before_ready_marker() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        fs::create_dir_all(root.path().join("bench/sweeps/sweep")).unwrap();
        std::os::unix::fs::symlink(
            outside.path(),
            root.path().join("bench/sweeps/sweep/1778027130"),
        )
        .unwrap();
        let (resource, status, records, summaries) = fixture(false);
        let files = build_files(&resource, &binding(), &status, &records, &summaries).unwrap();
        assert!(crate::sweep::publish::publish_kube_sweep_bundle(root.path(), &files).is_err());
        assert!(
            !root
                .path()
                .join(aiperf_results::results_layout::READY_MARKER_NAME)
                .exists()
        );
        assert_eq!(fs::read_dir(outside.path()).unwrap().count(), 0);
    }

    /// Defaults apply when nothing is set, boundaries are inclusive, and every
    /// refusal names the variable (never a generic sweep message). The
    /// operator API attempt count is at least one: zero would never contact
    /// the operator.
    #[test]
    fn sweep_controller_environment_rejections_name_the_variable() {
        if crate::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::sweep_controller_environment_rejections_name_the_variable"
            ),
            &[],
        ) {
            return;
        }
        assert_eq!(
            summary_race_policy().unwrap(),
            SummaryRacePolicy {
                attempts: 15,
                seconds: 2.0
            }
        );
        assert_eq!(
            operator_api_policy().unwrap(),
            OperatorApiPolicy {
                attempts: 3,
                timeout_seconds: 30.0,
                initial_backoff_seconds: 1.0,
                backoff_multiplier: 2.0
            }
        );
        fn race() -> Result<()> {
            summary_race_policy().map(|_| ())
        }
        fn api() -> Result<()> {
            operator_api_policy().map(|_| ())
        }
        type PolicyCase<'a> = (&'a str, &'a [&'a str], &'a [&'a str], fn() -> Result<()>);
        let cases: [PolicyCase<'_>; 6] = [
            (
                "AIPERF_SWEEP_CONTROLLER_SUMMARY_RACE_REFRESH_ATTEMPTS",
                &["-1", "201", "many"],
                &["0", "200"],
                race,
            ),
            (
                "AIPERF_SWEEP_CONTROLLER_SUMMARY_RACE_REFRESH_SECONDS",
                &["0", "61", "nan", "inf", "soon"],
                &["60", "0.000001"],
                race,
            ),
            (
                "AIPERF_SWEEP_CONTROLLER_OPERATOR_API_MAX_ATTEMPTS",
                &["0", "21", "x"],
                &["1", "20"],
                api,
            ),
            (
                "AIPERF_SWEEP_CONTROLLER_OPERATOR_API_REQUEST_TIMEOUT_SECONDS",
                &["0", "601", "-1"],
                &["600"],
                api,
            ),
            (
                "AIPERF_SWEEP_CONTROLLER_OPERATOR_API_INITIAL_BACKOFF_SECONDS",
                &["-1", "61"],
                &["0", "60"],
                api,
            ),
            (
                "AIPERF_SWEEP_CONTROLLER_OPERATOR_API_BACKOFF_MULTIPLIER",
                &["0.5", "11"],
                &["1", "10"],
                api,
            ),
        ];
        for (name, rejected, accepted, read) in cases {
            for value in rejected {
                // SAFETY: this test re-executes in an isolated single-test child.
                unsafe { std::env::set_var(name, value) };
                let error = read().expect_err(&format!("{name}={value} must be refused"));
                assert!(
                    format!("{error:#}").contains(name),
                    "{name}={value} refusal names the variable: {error:#}"
                );
            }
            for value in accepted {
                unsafe { std::env::set_var(name, value) };
                read().unwrap_or_else(|error| panic!("{name}={value} is valid: {error:#}"));
            }
            unsafe { std::env::remove_var(name) };
        }
    }
}
