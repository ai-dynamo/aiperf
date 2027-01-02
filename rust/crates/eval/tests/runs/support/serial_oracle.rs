// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Serial byte-exact ledger oracle.

use aiperf_eval::execution::task::{harbor::BoundHarborTask, image::TaskPlatform};
use aiperf_eval::runs::trial::TrialServices;
use aiperf_eval::runs::trial::images::ledger::{ImageLedgerError, ImageLedgerWriter};
use aiperf_eval::runs::trial::images::{ImagesOptions, TaskImageOutcome, prepare_task_image};

/// Serial test oracle for byte-exact ledger equivalence. Production admission
/// and preparation semantics belong to the production image pool's `prepare_images`.
pub(crate) async fn prepare_images(
    tasks: &[BoundHarborTask],
    options: ImagesOptions,
    ledger: &mut ImageLedgerWriter,
    svc: &TrialServices<'_>,
) -> Result<Vec<TaskImageOutcome>, ImageLedgerError> {
    let mut outcomes = Vec::with_capacity(tasks.len());
    let mut is_below_watermark = false;
    let mut agents = std::collections::BTreeMap::new();
    for task in tasks {
        let name = task.manifest.name.clone();
        if is_below_watermark {
            outcomes.push(TaskImageOutcome::Skipped { task: name });
            continue;
        }
        let (os, architecture) = svc
            .image_runtime
            .as_deref()
            .expect("the image oracle has a Docker runtime")
            .build_platform()
            .expect("the oracle's daemon reports its platform");
        let platform = TaskPlatform::decide(task, &os, &architecture)
            .expect("the oracle's daemon admits the task platform");
        let key = (
            task.manifest.lock_sha256.clone(),
            task.manifest.normalized_package_digest.as_str().to_owned(),
        );
        if let Some(entry) = ledger.ledger().selected_entry_for(
            &task.manifest.lock_sha256,
            &task.manifest.normalized_package_digest,
            aiperf_eval::execution::task::selection::prepared_image_step_ordinal(task),
        ) && entry.emulation == platform.emulation
            && ledger.ledger().matches_program(task)
            && entry.matches_verifier(task)
            && entry.prepared_image().is_ok_and(|prepared| {
                svc.image_runtime.as_deref().is_some_and(|runtime| {
                    prepared.verify(runtime).is_ok()
                        && entry.verifier.iter().all(|image| {
                            image
                                .prepared_image(prepared.entry_sha256.clone())
                                .verify(runtime)
                                .is_ok()
                        })
                })
            })
        {
            agents.entry(key).or_insert_with(|| entry.clone());
            outcomes.push(TaskImageOutcome::Reused {
                task: name,
                image_id: entry.image_id.clone(),
                uv_version: entry.uv.version.clone(),
                uv_is_proven: entry.uv_is_proven(),
            });
            continue;
        }
        let agent = aiperf_eval::execution::task::selection::prepared_image_step_ordinal(task)
            .and_then(|_| agents.get(&key));
        match prepare_task_image(task, svc, &platform, agent).await {
            Ok(prepared) => {
                agents.entry(key).or_insert_with(|| prepared.entry.clone());
                let outcome = TaskImageOutcome::Prepared {
                    task: name,
                    image_id: prepared.entry.image_id.clone(),
                    uv_version: prepared.entry.uv.version.clone(),
                    uv_is_proven: prepared.entry.uv_is_proven(),
                };
                ledger.append(prepared.entry)?;
                outcomes.push(outcome);
                if prepared.available_kib.saturating_mul(1024) < options.min_free_bytes {
                    tracing::warn!(
                        available_kib = prepared.available_kib,
                        min_free_bytes = options.min_free_bytes,
                        "image storage is below the disk watermark; stopping before the next task"
                    );
                    is_below_watermark = true;
                }
            }
            Err(error) => {
                tracing::warn!(task = %name, %error, "task image preparation failed");
                outcomes.push(TaskImageOutcome::Failed {
                    task: name,
                    stage: error.stage.to_owned(),
                    reason: error.reason,
                    diagnostic_file: None,
                    diagnostic: error.diagnostic,
                });
            }
        }
    }
    Ok(outcomes)
}
