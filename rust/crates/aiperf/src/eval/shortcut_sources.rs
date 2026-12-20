// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Retained Harbor source acquisition and ordinary shortcut binding.

use std::{collections::BTreeMap, path::PathBuf};

use aiperf_eval::capture::run_config::{DatasetConfig, EvalRunConfig};
use aiperf_eval::source::import::NativeSourceAcquirer;
use aiperf_eval::source::import::reacquire_dataset_lock;

use aiperf_eval::execution::task::harbor::BoundHarborTask;

use super::harbor_style::{PipelineOptions, ResolvedDataset};
use aiperf_eval::source::cache::CacheOptions;

/// Original acquired member, before admission or private-asset materialization.
pub(super) struct AcquiredTaskInput {
    pub(super) imported: aiperf_eval::source::import::ImportedTask,
    pub(super) source: aiperf_eval::execution::task::source_identity::TaskSourceIdentity,
}

/// Original singleton with shared context retained once for its selected release.
pub(super) struct AcquiredTerminalInput {
    pub(super) imported: aiperf_eval::source::import::ImportedTask,
    pub(super) source: aiperf_eval::execution::task::source_identity::TaskSourceIdentity,
    pub(super) files: BTreeMap<String, Vec<u8>>,
    pub(super) dataset_lock_json: Option<Vec<u8>>,
}

/// Exact source context retained for the unchanged version-specific ordinary tails.
pub(super) enum AcquiredHarborMembers {
    V1 {
        lock: aiperf_eval::model::wire::import::HarborDatasetLockV1,
        selection: aiperf_eval::model::wire::import::HarborDatasetSelection,
        lock_bytes: Vec<u8>,
        members: Vec<AcquiredTaskInput>,
    },
    V2 {
        lock: aiperf_eval::model::wire::dataset::DatasetLockV2,
        lock_bytes: Vec<u8>,
        members: Vec<AcquiredTaskInput>,
        files: BTreeMap<String, Vec<u8>>,
    },
}

/// Identifies the package-authored terminal execution profile.
pub(super) fn has_terminal_driver(imported: &aiperf_eval::source::import::ImportedTask) -> bool {
    imported.package.native_graph().is_some_and(|package| {
        package.profile() == aiperf_eval::model::wire::package::NativeGraphProfile::ExternallyDriven
    })
}

impl AcquiredHarborMembers {
    /// Classifies the original selected imports before ordinary admission.
    pub(super) fn has_terminal(&self) -> bool {
        match self {
            Self::V1 { members, .. } | Self::V2 { members, .. } => members
                .iter()
                .any(|member| has_terminal_driver(&member.imported)),
        }
    }

    /// Counts the exact acquired selection, including sparse ordinals.
    pub(super) fn len(&self) -> usize {
        match self {
            Self::V1 { members, .. } | Self::V2 { members, .. } => members.len(),
        }
    }

    /// Consumes the original singleton without rebinding or reacquisition.
    pub(super) fn into_terminal(self) -> anyhow::Result<AcquiredTerminalInput> {
        if self.len() != 1 {
            anyhow::bail!("terminal Driver requires exactly one acquired member");
        }
        let (members, files, lock_bytes) = match self {
            Self::V1 {
                members,
                lock_bytes,
                ..
            } => (members, BTreeMap::new(), lock_bytes),
            Self::V2 {
                members,
                files,
                lock_bytes,
                ..
            } => (members, files, lock_bytes),
        };
        let member = members
            .into_iter()
            .next()
            .ok_or_else(|| anyhow::anyhow!("missing retained terminal member"))?;
        Ok(AcquiredTerminalInput {
            imported: member.imported,
            source: member.source,
            files,
            dataset_lock_json: Some(lock_bytes),
        })
    }
}

/// Select the configured ordinals from an acquired complete V1 release.
///
/// Takes the imports by value so a member the selection keeps exactly once is
/// moved rather than cloned; only an ordinal the selection repeats is cloned,
/// because its later occurrences need the same member again. The release is
/// acquired either by resolution (retained) or by this stage's own
/// complete-lock reacquisition; both verified every locked member before
/// reaching here.
pub(super) fn acquired_v1_selection(
    lock: &aiperf_eval::model::wire::import::HarborDatasetLockV1,
    selection: &aiperf_eval::model::wire::import::HarborDatasetSelection,
    imported: Vec<aiperf_eval::source::import::ImportedTask>,
) -> anyhow::Result<Vec<AcquiredTaskInput>> {
    let mut seen = std::collections::BTreeSet::new();
    let repeated = selection
        .ordinals()
        .iter()
        .filter(|ordinal| !seen.insert(**ordinal))
        .copied()
        .collect::<std::collections::BTreeSet<_>>();
    let mut remaining = imported.into_iter().map(Some).collect::<Vec<_>>();
    selection
        .ordinals()
        .iter()
        .map(|ordinal| {
            let slot = remaining
                .get_mut(*ordinal as usize)
                .ok_or_else(|| anyhow::anyhow!("the acquired lock is missing member {ordinal}"))?;
            let member = if repeated.contains(ordinal) {
                slot.as_ref()
                    .ok_or_else(|| {
                        anyhow::anyhow!("the acquired lock is missing member {ordinal}")
                    })?
                    .clone()
            } else {
                slot.take().ok_or_else(|| {
                    anyhow::anyhow!("the acquired lock is missing member {ordinal}")
                })?
            };
            Ok(AcquiredTaskInput {
                imported: member,
                source: aiperf_eval::execution::task::source_identity::TaskSourceIdentity::from_v1(
                    lock, selection, *ordinal,
                )?,
            })
        })
        .collect()
}

/// Bind native shortcut inputs without changing the persisted authoring document.
pub(super) fn bind(
    dataset: &mut ResolvedDataset,
    config: &EvalRunConfig,
    options: &PipelineOptions,
) -> anyhow::Result<Vec<BoundHarborTask>> {
    bind_acquired(config, acquire(dataset, config, options)?)
}

/// Acquire shortcut inputs with their invocation-private source authority.
pub(super) fn acquire(
    dataset: &mut ResolvedDataset,
    config: &EvalRunConfig,
    options: &PipelineOptions,
) -> anyhow::Result<AcquiredHarborMembers> {
    let DatasetConfig::Harbor {
        repositories,
        tasks,
        selected_ordinals,
        ..
    } = &config.dataset
    else {
        anyhow::bail!("shortcut source binding requires dataset.kind: harbor");
    };
    acquire_selected(
        dataset,
        tasks,
        selected_ordinals.as_deref(),
        repositories,
        options,
    )
}

/// Bind retained shortcut members and resolve their environment exactly once.
pub(super) fn bind_acquired(
    config: &EvalRunConfig,
    acquired: AcquiredHarborMembers,
) -> anyhow::Result<Vec<BoundHarborTask>> {
    let mut tasks = bind_selected_acquired(acquired)?;
    for task in &mut tasks {
        task.resolve_task_environment(config, |name| std::env::var(name).ok())?;
        task.bind_timeout_multipliers(config.run_or_default().timeout_multipliers)?;
    }
    Ok(tasks)
}

/// Materialize original sources for preparation, without runtime program admission.
pub(super) fn bind_preparation_acquired(
    config: &EvalRunConfig,
    base: &std::path::Path,
    acquired: AcquiredHarborMembers,
) -> anyhow::Result<Vec<BoundHarborTask>> {
    use aiperf_eval::execution::task::harbor::OriginalHarborTask;

    let DatasetConfig::Harbor {
        max_source_bytes,
        max_source_entries,
        ..
    } = &config.dataset
    else {
        anyhow::bail!("preparing Harbor members needs dataset.kind: harbor");
    };
    let sandbox = config
        .sandbox
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("Harbor tasks require sandbox"))?;
    let paths = sandbox
        .extra_docker_compose
        .iter()
        .map(|path| base.join(path))
        .collect::<Vec<_>>();
    let overlays = aiperf_eval::source::inputs::capture_compose_overlays(
        &paths,
        aiperf_eval::model::wire::import::HarborDatasetSourceLimits {
            bytes: *max_source_bytes,
            entries: *max_source_entries,
        },
    )?;
    let members = match acquired {
        AcquiredHarborMembers::V1 { members, .. } | AcquiredHarborMembers::V2 { members, .. } => {
            members
        }
    };
    members
        .into_iter()
        .map(|member| {
            let source = OriginalHarborTask::materialize(member.imported)?;
            let mut task = source.bind_step(member.source, 0, None)?;
            task.configure_compose(sandbox, overlays.clone())?;
            task.resolve_task_environment(config, |name| std::env::var(name).ok())?;
            task.bind_timeout_multipliers(config.run_or_default().timeout_multipliers)?;
            Ok(task)
        })
        .collect()
}

/// Retain original selected sources for reference preparation, without runtime admission.
pub(super) fn bind_selected(
    dataset: &mut ResolvedDataset,
    tasks: &[String],
    selected_ordinals: Option<&[u32]>,
    mappings: &BTreeMap<String, PathBuf>,
    options: &PipelineOptions,
) -> anyhow::Result<Vec<BoundHarborTask>> {
    let acquired = acquire_selected(dataset, tasks, selected_ordinals, mappings, options)?;
    let members = match acquired {
        AcquiredHarborMembers::V1 { members, .. } | AcquiredHarborMembers::V2 { members, .. } => {
            members
        }
    };
    members
        .into_iter()
        .map(|member| {
            aiperf_eval::execution::task::harbor::OriginalHarborTask::materialize(member.imported)?
                .bind_step(member.source, 0, None)
                .map_err(anyhow::Error::from)
        })
        .collect()
}

/// Verify source ownership before retaining the exact selected lock members.
///
/// A resolution that already acquired this lock's sources is consumed here: the
/// retained imports are selected and bound, and no source is fetched, checked
/// out or imported a second time. A `LockOnly` resolution (an existing
/// `--dataset-lock`, a persisted named job) acquires once, here. The retained
/// payload is moved out of the dataset rather than cloned, so it does not stay
/// resident beside the bound copies for the rest of the run.
pub(super) fn acquire_selected(
    dataset: &mut ResolvedDataset,
    tasks: &[String],
    selected_ordinals: Option<&[u32]>,
    mappings: &BTreeMap<String, PathBuf>,
    options: &PipelineOptions,
) -> anyhow::Result<AcquiredHarborMembers> {
    dataset.validate_lock_bytes()?;
    aiperf_eval::source::validate_limits(dataset.limits.bytes, dataset.limits.entries)?;
    match dataset.take_sources() {
        aiperf_eval::source::ResolvedSources::V1 { imported } => {
            // A type refinement, not a failure path: `validate_lock_bytes`
            // refused every other pairing before this match.
            let aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock::V1(lock) =
                &dataset.lock
            else {
                anyhow::bail!("executable dataset resolved V1 sources against a non-V1 lock")
            };
            return bind_v1(dataset, lock, tasks, selected_ordinals, imported);
        }
        aiperf_eval::source::ResolvedSources::V2 { imported, files } => {
            let aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock::V2(lock) =
                &dataset.lock
            else {
                anyhow::bail!("executable dataset resolved V2 sources against a non-V2 lock")
            };
            ensure_v2_selection(lock, tasks)?;
            return Ok(AcquiredHarborMembers::V2 {
                lock_bytes: dataset.lock_json.clone(),
                lock: lock.clone(),
                members: v2_members(lock, imported)?,
                files,
            });
        }
        aiperf_eval::source::ResolvedSources::LockOnly => {}
    }
    let lock = match &dataset.lock {
        aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock::V1(lock) => lock,
        aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock::V2(lock) => {
            return acquire_v2(
                lock,
                dataset.lock_json.clone(),
                tasks,
                mappings,
                &CacheOptions {
                    root: options.cache_dir.clone(),
                    offline: options.offline,
                    allow_full_tree: true,
                },
                dataset.limits,
                None,
            );
        }
    };
    let mappings = mappings
        .iter()
        .map(|(url, path)| {
            let path = path.to_str().ok_or_else(|| {
                anyhow::anyhow!("dataset repository path for {url} must be UTF-8")
            })?;
            Ok(format!("{url}={path}"))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let repositories = aiperf_eval::source::acquire_repositories_with_options(
        lock.metadata(),
        &mappings,
        true,
        &CacheOptions {
            root: options.cache_dir.clone(),
            offline: options.offline,
            allow_full_tree: options.allow_full_tree_fetch,
        },
        Some(&dataset.credentials),
    )?;
    // The owner retains fetched repositories through complete-lock reacquisition.
    let imported = reacquire_dataset_lock(
        lock,
        &repositories.mappings,
        &NativeSourceAcquirer,
        dataset.limits,
    )?;
    bind_v1(dataset, lock, tasks, selected_ordinals, imported)
}

/// Bind the configured V1 selection from an acquired complete release.
///
/// The selection is always derived from the configured names and ordinals and
/// validated against the lock, so an acquired state never becomes the authority
/// for which members run. Both the retained and the lock-only paths end here.
fn bind_v1(
    dataset: &ResolvedDataset,
    lock: &aiperf_eval::model::wire::import::HarborDatasetLockV1,
    tasks: &[String],
    selected_ordinals: Option<&[u32]>,
    imported: Vec<aiperf_eval::source::import::ImportedTask>,
) -> anyhow::Result<AcquiredHarborMembers> {
    let selection = match selected_ordinals {
        Some(ordinals) => lock.select_ordinals(tasks, ordinals, None)?,
        None => lock.select(tasks, None)?,
    };
    let members = acquired_v1_selection(lock, &selection, imported)?;
    Ok(AcquiredHarborMembers::V1 {
        lock_bytes: dataset.lock_json.clone(),
        lock: lock.clone(),
        selection,
        members,
    })
}

/// The configured names must be exactly the lock's acquired member names.
fn ensure_v2_selection(
    lock: &aiperf_eval::model::wire::dataset::DatasetLockV2,
    tasks: &[String],
) -> anyhow::Result<()> {
    anyhow::ensure!(
        tasks
            .iter()
            .map(String::as_str)
            .eq(lock.acquired().iter().map(|member| member.name.as_str())),
        "V2 lock selection differs from configured tasks"
    );
    Ok(())
}

/// Bind the immutable V2 acquired selection from its imports, in receipt order.
fn v2_members(
    lock: &aiperf_eval::model::wire::dataset::DatasetLockV2,
    imported: Vec<aiperf_eval::source::import::ImportedTask>,
) -> anyhow::Result<Vec<AcquiredTaskInput>> {
    imported
        .into_iter()
        .zip(lock.acquired())
        .map(|(imported, receipt)| {
            Ok(AcquiredTaskInput {
                imported,
                source: aiperf_eval::execution::task::source_identity::TaskSourceIdentity::from_v2(
                    lock,
                    receipt.ordinal,
                )?,
            })
        })
        .collect()
}

fn bind_selected_acquired(acquired: AcquiredHarborMembers) -> anyhow::Result<Vec<BoundHarborTask>> {
    match acquired {
        AcquiredHarborMembers::V1 {
            lock,
            selection,
            members,
            ..
        } => members
            .into_iter()
            .map(|member| {
                Ok(BoundHarborTask::bind(
                    &member.imported,
                    &lock,
                    &selection,
                    member.source.ordinal,
                )?)
            })
            .collect(),
        AcquiredHarborMembers::V2 { lock, members, .. } => bind_v2_acquired(&lock, members, None),
    }
}

/// Reacquire exact V2 receipt ordinals without admitting or materializing tasks.
/// `progress`, when present, observes each package settled by the cache prefetch.
pub(super) fn acquire_v2(
    lock: &aiperf_eval::model::wire::dataset::DatasetLockV2,
    lock_bytes: Vec<u8>,
    tasks: &[String],
    mappings: &BTreeMap<String, PathBuf>,
    options: &CacheOptions,
    limits: aiperf_eval::model::wire::import::HarborDatasetSourceLimits,
    progress: Option<&dyn aiperf_eval::source::AcquisitionProgress>,
) -> anyhow::Result<AcquiredHarborMembers> {
    ensure_v2_selection(lock, tasks)?;
    let values = mappings
        .iter()
        .map(|(url, path)| {
            Ok(format!(
                "{url}={}",
                path.to_str()
                    .ok_or_else(|| anyhow::anyhow!("repository override path is not UTF-8"))?
            ))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let overrides = aiperf_eval::source::repository_mappings(
        &values,
        lock.release()
            .members()
            .iter()
            .filter_map(|member| match &member.source {
                aiperf_eval::model::wire::dataset::DatasetTaskSource::Git { url, .. } => {
                    Some(url.as_str())
                }
                _ => None,
            }),
    )?;
    let hub = super::hub::client_for(lock.release(), options.offline)?;
    let prepared = aiperf_eval::source::selected::reacquire(
        &hub, lock, options, limits, &overrides, progress,
    )?;
    Ok(AcquiredHarborMembers::V2 {
        lock_bytes,
        lock: lock.clone(),
        members: v2_members(lock, prepared.tasks)?,
        files: prepared.files,
    })
}

/// Consume the original V2 imports without source IO.
pub(super) fn bind_v2_acquired(
    lock: &aiperf_eval::model::wire::dataset::DatasetLockV2,
    members: Vec<AcquiredTaskInput>,
    keyless: Option<&aiperf_eval::model::wire::package::KeylessExternalDriverEndpoint>,
) -> anyhow::Result<Vec<BoundHarborTask>> {
    members
        .into_iter()
        .map(|member| {
            let imported = &member.imported;
            let admission = keyless
                .map(|_| aiperf_eval::execution::task::binding::admit_task(imported))
                .transpose()?;
            let mut task = BoundHarborTask::bind_v2(imported, lock, member.source.ordinal)?;
            if let (Some(endpoint), Some(admission)) = (keyless, admission) {
                task.bind_keyless_endpoint(admission, endpoint)?;
            }
            Ok(task)
        })
        .collect()
}

#[cfg(all(test, target_os = "linux"))]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod tests {
    use super::*;
    use aiperf_eval::capture::run_config::DatasetVisibility;
    use aiperf_eval::model::wire::dataset::{
        AcquiredDatasetMember, DatasetLockV2, DatasetProvenance, DatasetRelease,
        DatasetReleaseMember, DatasetTaskSource,
    };
    use aiperf_eval::model::wire::import::{HarborDatasetLockV1, HarborDatasetSourceLimits};
    use aiperf_eval::source::import::{acquire_dataset_lock, resolve_metadata_lock};
    use std::{collections::HashMap, fs, path::Path, process::Command, time::Duration};

    const URL: &str = "https://example.invalid/shortcut-tasks.git";

    /// Native Harbor-style run config the fixture overlays its dataset onto.
    const BASE_NATIVE_CONFIG: &str = r#"schema: aiperf.eval/1
dataset:
  kind: harbor
  lock: dataset.lock.json
  repositories: {}
  fetch: true
  max_source_bytes: 18446744073709551615
  max_source_entries: 18446744073709551615
  tasks: [swe-fixture]
endpoint_profiles:
  default:
    type: chat
    urls: [http://localhost:8000/v1]
    model: hosted_vllm/org/model
    streaming: true
agent:
  kind: native
  preset: aiperf-shell-v1
  limits: {}
  sampling: {temperature: 0.7, max_output_tokens: 4096}
sandbox:
  verify: authored
  verifier_egress: authored
  source_cache: /cache/eval
run:
  repetitions: 1
  order: interleaved
  seed: 0
  retry: {max_trials: 1, model_call_max_attempts: 3}
  concurrency: {trials: 4, verifiers: auto, docker_ops: 8}
capture:
  raw: false
"#;

    fn v1(
        lock: &aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock,
    ) -> &HarborDatasetLockV1 {
        let aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock::V1(lock) = lock
        else {
            panic!("source fixture must remain V1")
        };
        lock
    }

    fn git(root: &Path, args: &[&str]) -> String {
        let output = Command::new("git")
            .arg("-C")
            .arg(root)
            .args([
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "user.name=Shortcut Fixture",
                "-c",
                "user.email=shortcut@example.invalid",
            ])
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap().trim().to_owned()
    }

    struct Fixture {
        source: tempfile::TempDir,
        cache: tempfile::TempDir,
        /// A registry Git checkout holding this fixture's `registry.json`.
        registry: tempfile::TempDir,
        registry_revision: String,
        dataset: ResolvedDataset,
        config: EvalRunConfig,
        /// The complete release's imports, as resolution acquires them.
        imported: Vec<aiperf_eval::source::import::ImportedTask>,
    }

    impl Fixture {
        fn new() -> Self {
            Self::with_deadlines(true)
        }

        fn with_deadlines(authored: bool) -> Self {
            Self::with_labels(authored, ["zeta", "alpha"])
        }

        fn with_labels(authored: bool, labels: [&str; 2]) -> Self {
            Self::with_programs(authored, labels, false)
        }

        fn with_programs(authored: bool, labels: [&str; 2], has_programs: bool) -> Self {
            let source = tempfile::tempdir().unwrap();
            let cache = tempfile::tempdir().unwrap();
            git(source.path(), &["init", "--quiet"]);
            for name in ["zeta", "alpha"] {
                let task = source.path().join(name);
                fs::create_dir(&task).unwrap();
                let mut document = "schema_version = \"1.0\"\n[environment]\nworkdir = \"/testbed\"\nnetwork = \"no-network\"\n".to_owned();
                if authored {
                    document
                        .push_str("[agent]\ntimeout_sec = 37.0\n[verifier]\ntimeout_sec = 11.0\n");
                }
                if has_programs {
                    for (ordinal, step) in ["one", "two"].into_iter().enumerate() {
                        document.push_str(&format!("[[steps]]\nname = '{step}'\n[steps.agent]\ntimeout_sec = {}\n[steps.verifier]\nenvironment_mode = 'separate'\n[steps.verifier.environment]\ndocker_image = 'checker:{step}'\nworkdir = '/checker-{step}'\n", ordinal + 2));
                        let directory = task.join("steps").join(step);
                        fs::create_dir_all(&directory).unwrap();
                        fs::write(directory.join("instruction.md"), format!("Solve {step}\n"))
                            .unwrap();
                    }
                }
                fs::write(task.join("task.toml"), document).unwrap();
                fs::write(task.join("instruction.md"), format!("Solve {name}\n")).unwrap();
                for directory in ["environment", "tests", "solution"] {
                    fs::create_dir(task.join(directory)).unwrap();
                }
                fs::write(
                    task.join("environment/Dockerfile"),
                    b"FROM scratch\nWORKDIR /testbed\n",
                )
                .unwrap();
                fs::write(task.join("tests/test.sh"), b"#!/bin/sh\nexit 0\n").unwrap();
                fs::write(task.join("solution/solve.sh"), b"#!/bin/sh\nexit 0\n").unwrap();
            }
            git(source.path(), &["add", "."]);
            git(
                source.path(),
                &["commit", "--quiet", "-m", "shortcut fixture"],
            );
            let revision = git(source.path(), &["rev-parse", "HEAD"]);
            let registry = serde_json::to_vec(&serde_json::json!([{
                "name": "fixture", "version": "1.0", "description": "synthetic source binding",
                "tasks": [
                    {"name": labels[0], "git_url": URL, "git_commit_id": revision, "path": "zeta"},
                    {"name": labels[1], "git_url": URL, "git_commit_id": revision, "path": "alpha"}
                ]
            }]))
            .unwrap();
            let metadata = resolve_metadata_lock(
                &registry,
                "https://example.invalid/registry.git",
                &"a".repeat(40),
                "fixture",
                "1.0",
            )
            .unwrap();
            // A registry Git checkout, so the production registry resolver can
            // be driven through `--registry-path` rather than only by hand.
            let registry_repository = tempfile::tempdir().unwrap();
            git(registry_repository.path(), &["init", "--quiet"]);
            fs::write(registry_repository.path().join("registry.json"), &registry).unwrap();
            git(registry_repository.path(), &["add", "registry.json"]);
            git(
                registry_repository.path(),
                &["commit", "--quiet", "-m", "fixture registry"],
            );
            let registry_revision = git(registry_repository.path(), &["rev-parse", "HEAD"]);
            let limits = HarborDatasetSourceLimits {
                bytes: 1024 * 1024,
                entries: 100,
            };
            let mappings =
                HashMap::from([(URL.to_owned(), source.path().to_str().unwrap().to_owned())]);
            let (lock, imported) =
                acquire_dataset_lock(metadata, &mappings, &NativeSourceAcquirer, limits).unwrap();
            let mut config: EvalRunConfig = serde_yaml::from_str(BASE_NATIVE_CONFIG).unwrap();
            config.dataset = DatasetConfig::Harbor {
                lock: PathBuf::from("dataset.lock.json"),
                repositories: BTreeMap::from([(URL.to_owned(), source.path().to_owned())]),
                fetch: false,
                max_source_bytes: limits.bytes,
                max_source_entries: limits.entries,
                visibility: DatasetVisibility::Private,
                tasks: labels.into_iter().rev().map(str::to_owned).collect(),
                selected_ordinals: None,
            };
            Self {
                source,
                cache,
                registry: registry_repository,
                registry_revision,
                imported,
                dataset: ResolvedDataset {
                    lock_json: lock.to_json_bytes().unwrap(),
                    original_lock_json: None,
                    lock: aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock::V1(
                        lock,
                    ),
                    limits,
                    credentials: Default::default(),
                    visibility: DatasetVisibility::Private,
                    known_issues: None,
                    sources: aiperf_eval::source::ResolvedSources::LockOnly,
                },
                config,
            }
        }

        fn options(&self) -> PipelineOptions {
            PipelineOptions {
                cache_dir: self.cache.path().join("unused-cache"),
                offline: true,
                allow_full_tree_fetch: false,
                prepare_only: true,
                eligibility: false,
                eager_images: true,
                image_concurrency: 1,
                min_free_bytes: 0,
                export_harbor: false,
                upload: None,
            }
        }

        fn select_zeta(&mut self) {
            let DatasetConfig::Harbor { tasks, .. } = &mut self.config.dataset else {
                panic!()
            };
            *tasks = vec!["zeta".to_owned()];
        }

        /// Bind through the real stage, moving the fixture's acquired state.
        ///
        /// The dataset is borrowed mutably while the config and options are
        /// borrowed immutably, so the fields are destructured rather than
        /// reached through `self`.
        fn bind(&mut self) -> anyhow::Result<Vec<BoundHarborTask>> {
            let options = self.options();
            let Fixture {
                dataset, config, ..
            } = self;
            bind(dataset, config, &options)
        }

        /// Acquire through the real stage, moving the fixture's acquired state.
        fn acquire(&mut self) -> anyhow::Result<AcquiredHarborMembers> {
            let options = self.options();
            let Fixture {
                dataset, config, ..
            } = self;
            acquire(dataset, config, &options)
        }

        /// Bind a selection through the real stage, moving the fixture's state.
        fn bind_selected(
            &mut self,
            tasks: &[String],
            selected_ordinals: Option<&[u32]>,
            repositories: &BTreeMap<String, PathBuf>,
        ) -> anyhow::Result<Vec<BoundHarborTask>> {
            let options = self.options();
            let Fixture { dataset, .. } = self;
            bind_selected(dataset, tasks, selected_ordinals, repositories, &options)
        }

        /// Retain the fixture's imports as a V2 acquired state over a V2 lock.
        ///
        /// The release and receipts are projected from the fixture's own V1 lock
        /// and imports, so the digests agree and the lock is faithful.
        fn retain_as_v2(&mut self) {
            let imported = std::mem::take(&mut self.imported);
            let v1 = v1(&self.dataset.lock);
            let release = DatasetRelease::new(
                "fixture".into(),
                "1.0".into(),
                DatasetProvenance::Package {
                    service: "https://registry.example.invalid".into(),
                    content_hash: "c".repeat(64),
                    revision: Some(1),
                },
                v1.members()
                    .iter()
                    .map(|member| DatasetReleaseMember {
                        ordinal: member.ordinal,
                        name: member.name.clone(),
                        root_filter_name: None,
                        source: DatasetTaskSource::Git {
                            url: URL.to_owned(),
                            commit: "b".repeat(40),
                            path: member.name.clone(),
                        },
                    })
                    .collect(),
                Vec::new(),
                Vec::new(),
            )
            .unwrap();
            let selection = release.select_ordinals(&[0, 1], None).unwrap();
            let receipts = imported
                .iter()
                .zip(v1.members())
                .map(|(import, member)| AcquiredDatasetMember {
                    ordinal: member.ordinal,
                    name: member.name.clone(),
                    harbor_sha256: member.harbor_sha256.clone(),
                    source_digest: import.report.source_digest.clone(),
                    normalized_package_digest: import.report.normalized_digest.clone(),
                })
                .collect();
            let lock = DatasetLockV2::new(release, selection, receipts).unwrap();
            self.dataset.lock =
                aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock::V2(lock);
            self.dataset.lock_json = self.dataset.lock.to_json_bytes().unwrap();
            self.dataset.sources = aiperf_eval::source::ResolvedSources::V2 {
                imported,
                files: BTreeMap::new(),
            };
        }
    }

    #[test]
    fn oracle_selection_materializes_original_program_without_generic_runtime_admission() {
        let mut fixture = Fixture::with_programs(true, ["zeta", "alpha"], true);
        let repositories = BTreeMap::from([(URL.to_owned(), fixture.source.path().to_owned())]);
        let selected = fixture
            .bind_selected(&["zeta".to_owned()], None, &repositories)
            .unwrap();
        assert_eq!(selected.len(), 1);
        let bindings = selected
            .into_iter()
            .next()
            .unwrap()
            .into_program_bindings()
            .unwrap();
        assert_eq!(bindings.len(), 2);
        assert!(bindings[0].original_step().is_followed_by(&bindings[1]));
        assert_eq!(
            bindings[0].manifest.agent_timeout,
            Some(Duration::from_secs(2))
        );
        assert_eq!(
            bindings[1].manifest.agent_timeout,
            Some(Duration::from_secs(3))
        );
        assert_eq!(
            bindings[0].verifier.as_ref().unwrap().workdir.as_deref(),
            Some("/checker-one")
        );
        assert_eq!(
            bindings[1].verifier.as_ref().unwrap().workdir.as_deref(),
            Some("/checker-two")
        );
    }

    #[test]
    #[ignore = "isolated shortcut transport authority fixture"]
    fn private_auth_shortcut_helper() {
        let mut fixture = Fixture::new();
        git(
            fixture.source.path(),
            &["config", "uploadpack.allowFilter", "true"],
        );
        git(
            fixture.source.path(),
            &["config", "uploadpack.allowAnySHA1InWant", "true"],
        );
        let raw_url = URL.replacen("https://", "https://fixture-user:fixture-pass@", 1);
        let metadata = v1(&fixture.dataset.lock).metadata();
        let registry = serde_json::to_vec(&serde_json::json!([{
            "name": metadata.name(), "version": metadata.version(), "description": "private fixture",
            "tasks": metadata.members().iter().map(|member| serde_json::json!({
                "name": member.name(), "git_url": raw_url,
                "git_commit_id": member.git_commit_id(), "path": member.path()
            })).collect::<Vec<_>>()
        }])).unwrap();
        let resolution = aiperf_eval::source::import::HarborRegistryResolution::resolve_reference(
            &registry,
            metadata.registry_git_url(),
            metadata.registry_git_commit(),
            "fixture@1.0",
        )
        .unwrap();
        let mappings = HashMap::from([(
            URL.to_owned(),
            fixture.source.path().to_str().unwrap().to_owned(),
        )]);
        fixture.dataset.lock =
            aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock::V1(
                acquire_dataset_lock(
                    resolution.metadata,
                    &mappings,
                    &NativeSourceAcquirer,
                    fixture.dataset.limits,
                )
                .unwrap()
                .0,
            );
        fixture.dataset.lock_json = fixture.dataset.lock.to_json_bytes().unwrap();
        fixture.dataset.credentials = resolution.credentials;
        if let DatasetConfig::Harbor {
            repositories,
            fetch,
            ..
        } = &mut fixture.config.dataset
        {
            repositories.clear();
            *fetch = true;
        }
        let lock_bytes = fixture.dataset.lock.to_json_bytes().unwrap();
        let mut options = fixture.options();
        options.offline = false;
        fs::write(
            std::env::var_os("AIPERF_AUTH_SHORTCUT_SOURCE_FILE").unwrap(),
            fixture.source.path().to_str().unwrap(),
        )
        .unwrap();
        for pass in 0..2 {
            if pass != 0 {
                fs::remove_dir_all(&options.cache_dir).unwrap();
            }
            // A cold second acquisition must still own the original credentials,
            // not rely on the first fetch's private memory helper or cache objects.
            let tasks = {
                let Fixture {
                    dataset, config, ..
                } = &mut fixture;
                bind(dataset, config, &options).unwrap()
            };
            assert_eq!(
                tasks
                    .iter()
                    .map(|task| task.manifest.ordinal)
                    .collect::<Vec<_>>(),
                [0, 1]
            );
        }
        assert_eq!(fixture.dataset.lock.to_json_bytes().unwrap(), lock_bytes);
    }

    #[test]
    fn shortcut_reacquisition_retains_private_authority_after_cache_eviction() {
        use std::os::unix::fs::PermissionsExt;
        let root = tempfile::tempdir().unwrap();
        let script = root.path().join("transport-git");
        let real = std::env::split_paths(&std::env::var_os("PATH").unwrap())
            .map(|path| path.join("git"))
            .find(|path| path.is_file())
            .unwrap();
        fs::write(&script, b"#!/usr/bin/python3 -I\nimport os, subprocess, sys\nargs = sys.argv[1:]\ndata = sys.stdin.buffer.read() if 'fetch' in args else None\nif 'fetch' in args:\n    checked = subprocess.run([os.environ['AIPERF_AUTH_REAL_GIT'], '-C', args[1], 'credential', 'fill'], input=('url=' + args[-1] + '\\n\\n').encode(), stdout=subprocess.PIPE, stderr=subprocess.PIPE)\n    assert checked.returncode == 0\n    fields = dict(line.split(b'=', 1) for line in checked.stdout.splitlines() if b'=' in line)\n    assert fields[b'username'] == b'fixture-user' and fields[b'password'] == b'fixture-pass'\n    with open(os.environ['AIPERF_AUTH_SHORTCUT_SOURCE_FILE']) as path_file:\n        source = path_file.read()\n    args[-1] = 'file://' + source\nsys.exit(subprocess.run([os.environ['AIPERF_AUTH_REAL_GIT']] + args, input=data).returncode)\n").unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o700)).unwrap();
        // The isolated helper publishes only its generated fixture path, not
        // credentials, to a parent-owned coordination file for the transport wrapper.
        let status = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "eval::shortcut_sources::tests::private_auth_shortcut_helper",
                "--ignored",
                "--nocapture",
            ])
            .env("AIPERF_CACHE_TEST_GIT", &script)
            .env("AIPERF_AUTH_REAL_GIT", &real)
            .env(
                "AIPERF_AUTH_SHORTCUT_SOURCE_FILE",
                root.path().join("source-path"),
            )
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_COUNT", "0")
            .env_remove("GIT_CONFIG_PARAMETERS")
            .status()
            .unwrap();
        assert!(status.success());
    }

    #[test]
    fn shared_shortcut_index_keeps_every_duplicate_name_member() {
        let mut fixture = Fixture::new();
        let mut bind = || fixture.bind().unwrap();
        let (ids, unique) = super::super::run::index_suite_members(bind()).unwrap();
        assert_eq!(ids, ["zeta", "alpha"]);
        assert_eq!(unique.len(), 2);
        let mut tasks = bind();
        for task in &mut tasks {
            task.manifest.name = "same".into();
        }
        let mut third = bind().remove(0);
        third.manifest.name = "unique".into();
        third.manifest.ordinal = 7;
        tasks.push(third);
        let expected = aiperf_eval::model::wire::task::identity::execution_task_ids(
            tasks
                .iter()
                .map(|task| (task.manifest.name.as_str(), task.manifest.ordinal)),
        );
        let (ids, indexed) = super::super::run::index_suite_members(tasks).unwrap();
        assert_eq!(ids, expected);
        assert_eq!(indexed.len(), 3);
        assert!(ids.iter().all(|id| id != "same" && id != "unique"));
        let mut ordinals = indexed
            .values()
            .map(|task| task.manifest.ordinal)
            .collect::<Vec<_>>();
        ordinals.sort_unstable();
        assert_eq!(ordinals, [0, 1, 7]);
        for id in ids {
            assert!(indexed.contains_key(&id));
        }
    }

    #[test]
    fn explicit_offline_binding_preserves_lock_order_limits_and_document() {
        let mut fixture = Fixture::new();
        let before = serde_json::to_value(&fixture.config).unwrap();
        let tasks = fixture.bind().unwrap();
        assert_eq!(
            tasks
                .iter()
                .map(|task| (task.manifest.name.as_str(), task.manifest.ordinal))
                .collect::<Vec<_>>(),
            [("zeta", 0), ("alpha", 1)]
        );
        for task in &tasks {
            assert_eq!(task.manifest.agent_timeout, Some(Duration::from_secs(37)));
            assert_eq!(
                task.manifest.verifier_timeout,
                Some(Duration::from_secs(11))
            );
            assert_eq!(
                task.manifest.lock_sha256,
                fixture.dataset.lock.digest_sha256()
            );
            assert!(
                task.inputs
                    .environment_context()
                    .expect("fixture has an authored environment build context")
                    .join("Dockerfile")
                    .is_file()
            );
        }
        assert_eq!(serde_json::to_value(&fixture.config).unwrap(), before);
        assert!(!fixture.options().cache_dir.exists());
    }

    /// A resolution that already acquired the complete release is consumed by
    /// binding rather than re-acquired.
    ///
    /// The source repository is deleted before binding, so a second acquisition
    /// would fail rather than silently re-fetch: the retained imports alone must
    /// be sufficient to bind the configured selection.
    #[test]
    fn a_retained_v1_state_binds_without_reacquiring_the_source() {
        let mut fixture = Fixture::new();
        let imported = std::mem::take(&mut fixture.imported);
        fixture.dataset.sources = aiperf_eval::source::ResolvedSources::V1 { imported };
        fixture.dataset.validate_lock_bytes().unwrap();
        fs::remove_dir_all(fixture.source.path()).unwrap();
        let tasks = fixture.bind().unwrap();
        assert_eq!(
            tasks
                .iter()
                .map(|task| (task.manifest.name.as_str(), task.manifest.ordinal))
                .collect::<Vec<_>>(),
            [("zeta", 0), ("alpha", 1)]
        );
    }

    /// An acquired state that does not describe the lock it is attached to is
    /// refused before binding, rather than bound from mismatched members.
    #[test]
    fn an_acquired_state_that_does_not_cover_the_lock_is_refused() {
        let mut fixture = Fixture::new();
        let mut imported = std::mem::take(&mut fixture.imported);
        imported.pop();
        fixture.dataset.sources = aiperf_eval::source::ResolvedSources::V1 { imported };
        let error = fixture.dataset.validate_lock_bytes().unwrap_err();
        assert!(
            error
                .to_string()
                .contains("does not cover every locked member"),
            "{error:#}"
        );
    }

    /// A retained V2 state binds the immutable acquired selection without IO.
    ///
    /// The Hub route's binding consumes `ResolvedSources::V2`. The source
    /// repository is deleted before binding, so a second acquisition would fail
    /// rather than silently re-fetch; the retained imports alone must bind the
    /// lock's acquired member names.
    #[test]
    fn a_retained_v2_state_binds_without_reacquiring_the_source() {
        let mut fixture = Fixture::new();
        fixture.retain_as_v2();
        fixture.dataset.validate_lock_bytes().unwrap();
        let DatasetConfig::Harbor { tasks, .. } = &mut fixture.config.dataset else {
            panic!("Harbor fixture")
        };
        *tasks = vec!["zeta".to_owned(), "alpha".to_owned()];
        fs::remove_dir_all(fixture.source.path()).unwrap();
        let tasks = fixture.bind().unwrap();
        assert_eq!(
            tasks
                .iter()
                .map(|task| (task.manifest.name.as_str(), task.manifest.ordinal))
                .collect::<Vec<_>>(),
            [("zeta", 0), ("alpha", 1)]
        );
    }

    /// A retained V2 state whose names disagree with the lock refuses.
    #[test]
    fn a_retained_v2_state_refuses_a_selection_that_differs_from_the_lock() {
        let mut fixture = Fixture::new();
        fixture.retain_as_v2();
        let error = fixture.bind().unwrap_err();
        assert!(
            error
                .to_string()
                .contains("V2 lock selection differs from configured tasks"),
            "{error:#}"
        );
    }

    /// The production registry resolver retains what it acquired, and binding
    /// consumes it rather than acquiring a second time.
    ///
    /// This is the only test that drives the real resolver into the real binder:
    /// every other retained-state test injects `ResolvedSources` by hand, so
    /// reverting the resolver's assignment to `LockOnly` would restore the
    /// second acquisition with all of them still green. The source repository is
    /// deleted after resolution, so a second acquisition would fail rather than
    /// silently re-fetch.
    #[test]
    fn the_registry_resolver_retains_its_acquired_state_for_binding() {
        use super::super::harbor_style::{LocalResolver, Resolver};
        use clap::Parser as _;

        // The resolver owns the acquisition here, so the fixture is only read.
        let fixture = Fixture::new();
        let cache = fixture.cache.path().join("resolver-cache");
        let args = vec![
            "run".to_owned(),
            "-d".to_owned(),
            "fixture@1.0".to_owned(),
            "--registry-path".to_owned(),
            fixture.registry.path().to_string_lossy().into_owned(),
            "--registry-url".to_owned(),
            "https://example.invalid/registry.git".to_owned(),
            "--registry-revision".to_owned(),
            fixture.registry_revision.clone(),
            "--repository".to_owned(),
            format!("{URL}={}", fixture.source.path().display()),
            "--cache-dir".to_owned(),
            cache.to_string_lossy().into_owned(),
        ];
        let flags = super::super::run::EvalRunFlags::try_parse_from(args)
            .unwrap()
            .shortcut;
        let mut resolved = LocalResolver.resolve(&flags, None).unwrap();
        assert!(
            matches!(
                resolved.sources,
                aiperf_eval::source::ResolvedSources::V1 { .. }
            ),
            "the registry arm must retain its acquired release, not report LockOnly"
        );
        fs::remove_dir_all(fixture.source.path()).unwrap();
        let tasks = bind(&mut resolved, &fixture.config, &fixture.options()).unwrap();
        assert_eq!(
            tasks
                .iter()
                .map(|task| (task.manifest.name.as_str(), task.manifest.ordinal))
                .collect::<Vec<_>>(),
            [("zeta", 0), ("alpha", 1)]
        );
    }

    /// A retained V1 import whose digests disagree with the lock refuses.
    #[test]
    fn a_retained_v1_state_refuses_imports_that_differ_from_the_lock() {
        let mut fixture = Fixture::new();
        let mut imported = std::mem::take(&mut fixture.imported);
        imported[0].report.source_digest =
            aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"different source");
        fixture.dataset.sources = aiperf_eval::source::ResolvedSources::V1 { imported };
        let error = fixture.dataset.validate_lock_bytes().unwrap_err();
        assert!(
            error.to_string().contains("differs from the locked source"),
            "{error:#}"
        );
    }

    #[test]
    fn absent_task_deadlines_are_not_replaced_by_shortcut_limits() {
        let mut fixture = Fixture::with_deadlines(false);
        let tasks = fixture.bind().unwrap();
        for task in tasks {
            assert_eq!(task.manifest.agent_timeout, None);
            // The normalized verifier default is explicit; the agent stays
            // untimed without an authored deadline.
            assert_eq!(
                task.manifest.verifier_timeout,
                Some(Duration::from_secs(600))
            );
            assert!(task.manifest.resources.is_none());
        }
    }

    #[test]
    fn working_tree_mutation_does_not_replace_pinned_sources() {
        let mut fixture = Fixture::new();
        fs::write(
            fixture.source.path().join("zeta/instruction.md"),
            b"Uncommitted replacement\n",
        )
        .unwrap();
        let tasks = fixture.bind().unwrap();
        assert_eq!(tasks[0].inputs.instruction, "Solve zeta\n");
    }

    #[test]
    fn corrupt_unselected_git_member_refuses_complete_release() {
        let mut fixture = Fixture::new();
        fixture.select_zeta();
        let blob = git(
            fixture.source.path(),
            &["rev-parse", "HEAD:alpha/instruction.md"],
        );
        let object = fixture
            .source
            .path()
            .join(".git/objects")
            .join(&blob[..2])
            .join(&blob[2..]);
        // Git stores loose objects read-only (0444); replacing one needs only a
        // writable parent directory, so remove it before writing the corrupt
        // replacement (a packed object would fail loudly here rather than
        // silently creating a second loose object).
        fs::remove_file(&object).unwrap();
        fs::write(&object, b"corrupt object").unwrap();
        assert!(fixture.bind().is_err());
    }

    #[test]
    fn resealed_unselected_content_mismatch_refuses_real_git_sources() {
        use aiperf_eval::model::wire::import::HarborDatasetMemberV1;
        use sha2::{Digest, Sha256};

        let mut fixture = Fixture::new();
        fixture.select_zeta();
        let mut document: serde_json::Value =
            serde_json::from_slice(&fixture.dataset.lock.to_json_bytes().unwrap()).unwrap();
        document["members"][1]["harbor_sha256"] = serde_json::json!("0".repeat(64));
        let members: Vec<HarborDatasetMemberV1> =
            serde_json::from_value(document["members"].clone()).unwrap();
        let bytes = serde_json::to_vec(&members).unwrap();
        let mut hash = Sha256::new();
        hash.update(b"aiperf:harbor-dataset-lock-v1\0");
        hash.update(
            document["metadata"]["digest_sha256"]
                .as_str()
                .unwrap()
                .as_bytes(),
        );
        hash.update((bytes.len() as u64).to_be_bytes());
        hash.update(bytes);
        document["digest_sha256"] = serde_json::json!(format!("{:x}", hash.finalize()));
        fixture.dataset.lock =
            aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock::V1(
                HarborDatasetLockV1::from_json_bytes(&serde_json::to_vec(&document).unwrap())
                    .unwrap(),
            );
        fixture.dataset.lock_json = fixture.dataset.lock.to_json_bytes().unwrap();
        let error = fixture.bind().unwrap_err();
        assert!(
            error.to_string().contains("source/package digest mismatch"),
            "{error:#}"
        );
    }

    #[test]
    fn wrong_repository_and_insufficient_complete_lock_budget_refuse() {
        let mut fixture = Fixture::new();
        fixture.select_zeta();
        fixture.dataset.limits.entries = 1;
        assert!(fixture.bind().is_err());
        fixture.dataset.limits.entries = 100;
        let wrong = tempfile::tempdir().unwrap();
        git(wrong.path(), &["init", "--quiet"]);
        let DatasetConfig::Harbor { repositories, .. } = &mut fixture.config.dataset else {
            panic!()
        };
        repositories.insert(URL.to_owned(), wrong.path().to_owned());
        assert!(fixture.bind().is_err());
    }

    #[test]
    fn native_and_oracle_binding_keep_the_same_exact_partial_duplicate_selection() {
        let mut fixture = Fixture::with_labels(true, ["shared", "shared"]);
        let DatasetConfig::Harbor {
            tasks,
            selected_ordinals,
            repositories,
            ..
        } = &mut fixture.config.dataset
        else {
            panic!("Harbor fixture")
        };
        *tasks = vec!["shared".into()];
        *selected_ordinals = Some(vec![1]);
        let repositories = repositories.clone();
        let native = fixture.bind().unwrap();
        let oracle = fixture
            .bind_selected(&["shared".into()], Some(&[1]), &repositories)
            .unwrap();
        assert_eq!(native.len(), 1);
        assert_eq!(oracle.len(), 1);
        assert_eq!(native[0].manifest.name, oracle[0].manifest.name);
        assert_eq!(native[0].manifest.ordinal, oracle[0].manifest.ordinal);
        assert_eq!(
            native[0].manifest.source_digest,
            oracle[0].manifest.source_digest
        );
        assert_eq!(
            native[0].manifest.normalized_package_digest,
            oracle[0].manifest.normalized_package_digest
        );
        assert_eq!(
            native[0].manifest.selection_sha256,
            oracle[0].manifest.selection_sha256
        );
        assert_eq!(native[0].manifest.ordinal, 1);
        assert_eq!(
            native[0].manifest.source_digest,
            v1(&fixture.dataset.lock).members()[1].source_digest
        );
        let expected = v1(&fixture.dataset.lock)
            .select_ordinals(&["shared".into()], &[1], None)
            .unwrap();
        assert_eq!(
            native[0].manifest.selection_sha256,
            expected.digest_sha256()
        );
        let job = tempfile::tempdir().unwrap();
        fs::write(
            job.path().join("dataset.lock.json"),
            serde_json::to_vec(v1(&fixture.dataset.lock)).unwrap(),
        )
        .unwrap();
        let acquired =
            super::super::run::acquire_harbor_members(&fixture.config, job.path(), None).unwrap();
        let expected_source = match &acquired {
            AcquiredHarborMembers::V1 {
                lock,
                lock_bytes,
                selection,
                members,
            } => {
                assert_eq!(lock_bytes, &serde_json::to_vec(lock).unwrap());
                assert_eq!(members.len(), 1);
                let member = &lock.members()[1];
                let expected = aiperf_eval::execution::task::source_identity::TaskSourceIdentity {
                    name: member.name.clone(),
                    ordinal: 1,
                    dataset_name: lock.metadata().name().to_owned(),
                    lock_sha256: lock.digest_sha256().to_owned(),
                    selection_sha256: expected.digest_sha256().to_owned(),
                    harbor_sha256: member.harbor_sha256.clone(),
                    source_digest: member.source_digest.clone(),
                    normalized_package_digest: member.normalized_package_digest.clone(),
                };
                assert_eq!(selection.ordinals(), &[1]);
                assert_eq!(members[0].source, expected);
                assert!(members[0].source.matches_imported(&members[0].imported));
                expected
            }
            _ => panic!("original V1 source context was lost"),
        };
        let shortcut_acquired = fixture.acquire().unwrap();
        let relocation = tempfile::tempdir().unwrap();
        fs::rename(
            fixture.source.path(),
            relocation.path().join("original-repository"),
        )
        .unwrap();
        fs::create_dir(fixture.source.path()).unwrap();
        fs::write(
            job.path().join("dataset.lock.json"),
            b"replaced after acquisition",
        )
        .unwrap();
        let retained =
            super::super::run::bind_harbor_acquired(&fixture.config, job.path(), acquired, None)
                .unwrap();
        assert_eq!(retained.len(), 1);
        assert_eq!(
            aiperf_eval::execution::task::source_identity::TaskSourceIdentity::from_manifest(
                &retained[0].manifest
            ),
            expected_source
        );
        assert_eq!(retained[0].inputs.instruction, "Solve alpha\n");
        let shortcut_retained = bind_acquired(&fixture.config, shortcut_acquired).unwrap();
        assert_eq!(shortcut_retained.len(), 1);
        assert_eq!(
            aiperf_eval::execution::task::source_identity::TaskSourceIdentity::from_manifest(
                &shortcut_retained[0].manifest
            ),
            expected_source
        );
        assert_eq!(shortcut_retained[0].inputs.instruction, "Solve alpha\n");
    }

    #[test]
    fn oracle_selection_uses_identical_binding_and_unknown_names_refuse() {
        let mut fixture = Fixture::new();
        let repositories = {
            let DatasetConfig::Harbor { repositories, .. } = &fixture.config.dataset else {
                panic!()
            };
            repositories.clone()
        };
        let tasks = fixture
            .bind_selected(&["alpha".to_owned()], None, &repositories)
            .unwrap();
        assert_eq!(tasks.len(), 1);
        assert_eq!(
            (tasks[0].manifest.name.as_str(), tasks[0].manifest.ordinal),
            ("alpha", 1)
        );
        assert!(
            fixture
                .bind_selected(&["missing".to_owned()], None, &repositories)
                .is_err()
        );
        assert!(
            fixture
                .bind_selected(
                    &["alpha".to_owned(), "alpha".to_owned()],
                    None,
                    &repositories
                )
                .is_ok()
        );
    }
}
