// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dataset-authored aggregate scoring, separate from native pass/timing reports.

use aiperf_eval::model::report::dataset_metrics::Reducer;
use aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock;
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path};

pub(super) fn write(run_dir: &Path) -> anyhow::Result<()> {
    let resolved = run_dir.canonicalize()?;
    let run_dir = resolved.as_path();
    let _lock = aiperf_eval::runs::scheduler::RunDirLock::acquire(run_dir)?;
    aiperf_eval::runs::scheduler::assembly::invalidate_artifacts(
        run_dir,
        &["dataset-metrics.json"],
    )
    .map_err(anyhow::Error::msg)?;
    derive(run_dir)
}

fn derive(run_dir: &Path) -> anyhow::Result<()> {
    let plan_bytes = super::read_bounded_eval_file(&run_dir.join("plan.json"), "eval plan")?;
    let header: aiperf_eval::runs::run_plan::classification::PlanDiscriminator =
        serde_json::from_slice(&plan_bytes)?;
    if header.kind.as_deref()
        != Some(aiperf_eval::runs::run_plan::classification::SCHEDULED_PLAN_KIND)
    {
        return Ok(());
    }
    let path = run_dir.join("dataset.lock.json");
    if !path.try_exists()? {
        let plan: aiperf_eval::runs::scheduler::plan::EvalRunPlanDocument =
            match serde_json::from_slice(&plan_bytes) {
                Ok(plan) => plan,
                Err(error) => {
                    let archive = aiperf_eval::runs::reporting::reader::read_run_dir(run_dir)?;
                    if archive.plan.has_archival_dataset_projection {
                        return Ok(());
                    }
                    return Err(error.into());
                }
            };
        anyhow::ensure!(
            !matches!(
                plan.config.dataset,
                aiperf_eval::capture::run_config::DatasetConfig::Harbor { .. }
            ),
            "required Harbor dataset lock is missing"
        );
        return Ok(());
    }
    let lock = ExecutableDatasetLock::from_json_bytes(&super::read_bounded_eval_file(
        &path,
        "dataset lock",
    )?)?;
    let ExecutableDatasetLock::V2(lock) = lock else {
        return Ok(());
    };
    let plan: aiperf_eval::runs::scheduler::plan::EvalRunPlanDocument =
        serde_json::from_slice(&plan_bytes)?;
    anyhow::ensure!(
        plan.lock_sha256 == lock.digest_sha256(),
        "dataset metrics lock differs from the eval run plan"
    );
    let snapshot = aiperf_eval::runs::reporting::reader::read_dataset_rewards(run_dir)?;
    let rewards = snapshot.profiles;
    let observed_trials = rewards
        .iter()
        .map(|(profile, rewards)| (profile.clone(), rewards.len()))
        .collect::<BTreeMap<_, _>>();
    let planned_trials = plan
        .tasks
        .len()
        .checked_mul(usize::try_from(plan.config.run_or_default().repetitions)?)
        .ok_or_else(|| anyhow::anyhow!("dataset trial count overflow"))?;
    let mut complete = snapshot.latest_tail_intact;
    let mut failed = false;
    let mut profiles = BTreeMap::<String, Vec<Value>>::new();
    for (profile, rewards) in rewards {
        if rewards.is_empty() {
            complete = false;
            profiles.insert(
                profile,
                vec![json!({"status": "not_computed", "reason": "no_finished_trials"})],
            );
            continue;
        }
        let mut metrics = Vec::new();
        for metric in lock.release().metrics() {
            let values = Reducer::from_name(&metric.name)
                .filter(|_| metric.kwargs.is_empty())
                .map(|reducer| reducer.aggregate(&rewards));
            let entry = match values {
                Some(Ok(values)) => {
                    json!({"type": metric.name, "values": values, "status": "complete"})
                }
                Some(Err(reason)) => {
                    complete = false;
                    failed = true;
                    json!({"type": metric.name, "status": "failed", "reason": reason.to_string()})
                }
                None => {
                    complete = false;
                    failed = true;
                    json!({"type": metric.name, "status": "not_executed", "reason": "script runtime or authored arguments require execution"})
                }
            };
            metrics.push(entry);
        }
        if lock
            .release()
            .files()
            .iter()
            .any(|file| file.path == "metric.py")
        {
            complete = false;
            failed = true;
            metrics.insert(0, json!({"type": "uv-script", "status": "not_executed", "reason": "dataset metric.py requires its guarded runtime"}));
        }
        if metrics.is_empty() {
            match Reducer::Mean.aggregate(&rewards) {
                Ok(values) => {
                    metrics.push(json!({"type": "mean", "values": values, "status": "complete"}))
                }
                Err(reason) => {
                    complete = false;
                    failed = true;
                    metrics.push(
                        json!({"type": "mean", "status": "failed", "reason": reason.to_string()}),
                    );
                }
            }
        }
        profiles.insert(profile, metrics);
    }
    let document = json!({
        "schema": "aiperf.eval.dataset-metrics/1", "dataset": lock.release().name(),
        "lock_sha256": lock.digest_sha256(), "reward_order": "selected_journal_completion",
        "plan_sha256": plan.digest()?, "journal_sha256": snapshot.journal_sha256,
        "metrics_complete": complete, "profiles": profiles,
        "planned_trials_per_profile": planned_trials, "observed_trials_by_profile": observed_trials,
    });
    let mut bytes = serde_json::to_vec_pretty(&document)?;
    bytes.push(b'\n');
    aiperf_eval::runs::reporting::write_atomic_replace(run_dir, "dataset-metrics.json", &bytes)?;
    anyhow::ensure!(
        !failed,
        "authored dataset metric execution failed; see dataset-metrics.json"
    );
    Ok(())
}

#[cfg(test)]
mod tests;
