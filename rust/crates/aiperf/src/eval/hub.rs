// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! CLI composition for native Hub discovery, resolution and explicit download.

use aiperf_eval::source::hub::HubClient;
use aiperf_eval::source::registry::{
    GitRefResolver, RegistryError, ResolvedDataset, snapshot::SnapshotStore,
};
use aiperf_eval::source::{cache::CacheOptions, hub_cache::MetadataCache};
use anyhow::Context as _;
use clap::Args;
use serde_json::{Value, json};
use std::path::PathBuf;

#[derive(Debug, Args)]
pub(super) struct InfoArgs {
    /// Harbor NAME[@VERSION] or org/name[@TAG|REVISION|sha256:DIGEST].
    pub(super) dataset: String,
    /// Eval cache root; defaults to the user eval cache.
    #[arg(long)]
    pub(super) cache_dir: Option<PathBuf>,
    /// Reuse only this exact selector's validated snapshot without network access.
    #[arg(long)]
    pub(super) offline: bool,
}

#[derive(Debug, Args)]
pub(super) struct DownloadArgs {
    #[command(flatten)]
    dataset: InfoArgs,
    /// Export selected task trees, dataset files and an immutable lock to a new directory.
    #[arg(short = 'o', long)]
    output: Option<PathBuf>,
    /// Include task-name fnmatch globs, in registry order.
    #[arg(short = 'i', long)]
    include_task_name: Vec<String>,
    /// Exclude globs after includes.
    #[arg(short = 'x', long)]
    exclude_task_name: Vec<String>,
    /// Download only the first N filtered tasks.
    #[arg(short = 'l', long, conflicts_with = "sample")]
    n_tasks: Option<usize>,
    /// Deterministic metadata-derived sample after filters.
    #[arg(long)]
    sample: Option<usize>,
}

struct Store(MetadataCache);
impl SnapshotStore for Store {
    fn read(&self, key: &str) -> Result<Option<Vec<u8>>, RegistryError> {
        self.0
            .read(key)
            .map_err(|_| RegistryError::Source("protected metadata cache read failed"))
    }
    fn write(&self, key: &str, bytes: &[u8]) -> Result<(), RegistryError> {
        self.0
            .write(key, bytes)
            .map_err(|_| RegistryError::Source("protected metadata cache publication failed"))
    }
    fn describe_location(&self) -> Option<String> {
        Some(self.0.root().display().to_string())
    }
}
struct Refs;
impl GitRefResolver for Refs {
    fn resolve(&mut self, url: &str, reference: &str) -> Result<String, RegistryError> {
        aiperf_eval::source::hub_cache::resolve_git_ref(url, reference)
            .map_err(|_| RegistryError::Source("unable to pin remote Git task ref"))
    }
}

fn options(args: &InfoArgs) -> anyhow::Result<CacheOptions> {
    let mut options = CacheOptions::from_env()?;
    if let Some(root) = &args.cache_dir {
        options.root = root.clone();
    }
    options.offline = args.offline;
    // Harbor acquires repositories whose servers do not support blobless filtering.
    // Cache receipts retain full-tree fallback rather than requiring a compatibility knob.
    options.allow_full_tree = true;
    Ok(options)
}

pub(super) fn list() -> anyhow::Result<Value> {
    let hub = HubClient::from_env()?;
    let mut datasets = hub.list_legacy_datasets()?;
    datasets.extend(hub.list_package_datasets()?);
    Ok(json!({"datasets": datasets}))
}

pub(crate) fn resolve(reference: &str, options: &CacheOptions) -> anyhow::Result<ResolvedDataset> {
    let hub = HubClient::from_env()?;
    let store = Store(MetadataCache::open(options)?);
    Ok(aiperf_eval::source::registry::snapshot::resolve_cached(
        &hub,
        reference,
        &mut Refs,
        &store,
        options.offline,
    )?)
}

pub(crate) fn client_for(
    release: &aiperf_eval::model::wire::dataset::DatasetRelease,
    offline: bool,
) -> anyhow::Result<HubClient> {
    if !offline {
        return Ok(HubClient::from_env()?);
    }
    let mut config = aiperf_eval::source::hub::config::HubConfig::anonymous()?;
    if let aiperf_eval::model::wire::dataset::DatasetProvenance::Package { service, .. } =
        release.provenance()
    {
        config.packages = aiperf_eval::source::hub::config::Service::new(
            service,
            config.packages.publishable_key.clone(),
        )?;
    }
    Ok(HubClient::new(config)?)
}

pub(super) fn info(args: InfoArgs) -> anyhow::Result<Value> {
    let mut resolved = resolve(&args.dataset, &options(&args)?)?;
    let task_names = resolved
        .release
        .members()
        .iter()
        .map(|member| {
            use aiperf_eval::model::wire::dataset::DatasetTaskSource;
            let source = match &member.source {
                DatasetTaskSource::Package { .. } => "package_name",
                DatasetTaskSource::Git { path, .. } if path != "." => "path_basename",
                DatasetTaskSource::Git { .. } if member.uses_resolved_root_filter_name() => {
                    "resolved_git_source"
                }
                DatasetTaskSource::Git { .. } => "authored_git_task_id",
            };
            json!({"ordinal": member.ordinal, "name": member.name, "filter_name": member.filter_name(), "filter_name_source": source})
        })
        .collect::<Vec<_>>();
    if let Some(warning) = super::harbor_style::root_filter_fallback_warning(&resolved.release) {
        resolved.warnings.push(warning);
    }
    Ok(
        json!({"release": resolved.release, "task_names": task_names, "description": resolved.description, "warnings": resolved.warnings, "offline": args.offline}),
    )
}

pub(super) fn download(args: DownloadArgs) -> anyhow::Result<Value> {
    if let Some(output) = &args.output {
        anyhow::ensure!(
            std::fs::symlink_metadata(output)
                .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound),
            "dataset output {} already exists or cannot be inspected; remove it or choose a \
             different --output directory",
            output.display()
        );
    }
    let options = options(&args.dataset)?;
    let resolved = resolve(&args.dataset.dataset, &options)?;
    super::harbor_style::warn_root_filter_fallback(&resolved.release);
    for warning in &resolved.warnings {
        // A warning before a successful download: the write is presentation
        // only, so a stderr device that fails must not fail the command.
        let _ = aiperf_core::terminal::output::emit_err(&format!("warning: {warning}\n"));
    }
    let includes = args
        .include_task_name
        .iter()
        .map(|pattern| super::harbor_style::fnmatch(pattern))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let excludes = args
        .exclude_task_name
        .iter()
        .map(|pattern| super::harbor_style::fnmatch(pattern))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let mut ordinals = resolved
        .release
        .members()
        .iter()
        .filter(|member| {
            let name = member.filter_name();
            (includes.is_empty() || includes.iter().any(|pattern| pattern.is_match(&name)))
                && !excludes.iter().any(|pattern| pattern.is_match(&name))
        })
        .map(|member| member.ordinal)
        .collect::<Vec<_>>();
    if let Some(count) = args.n_tasks {
        anyhow::ensure!(count > 0, "task limit must be positive");
        ordinals.truncate(count);
    }
    anyhow::ensure!(
        !ordinals.is_empty() || resolved.release.members().is_empty(),
        "no dataset tasks matched selection (include: {:?}, exclude: {:?}); run `aiperf eval \
         dataset info` for the valid task names",
        args.include_task_name,
        args.exclude_task_name
    );
    let selection = resolved.release.select_ordinals(&ordinals, args.sample)?;
    let hub = HubClient::from_env()?;
    let prepared = aiperf_eval::source::selected::acquire(
        &hub,
        resolved.release,
        selection,
        &options,
        aiperf_eval::model::wire::import::HarborDatasetSourceLimits {
            bytes: u64::MAX,
            entries: usize::MAX,
        },
        &std::collections::HashMap::new(),
        Some(&super::dataset_command::CliAcquisitionProgress),
    )?;
    let lock_path = aiperf_eval::source::selected::publish_lock(&prepared.lock, &options)?;
    if let Some(output) = &args.output {
        aiperf_eval::source::selected::export(&prepared, output)
            .with_context(|| format!("exporting dataset to {}", output.display()))?;
    }
    Ok(
        json!({"name": prepared.lock.release().name(), "version": prepared.lock.release().version(), "lock_sha256": prepared.lock.digest_sha256(), "lock": lock_path, "tasks": prepared.lock.acquired().len(), "dataset_files": prepared.files.len(), "output": args.output, "offline": options.offline, "next_step": "use this lock as dataset.lock in an aiperf eval run configuration (dataset.kind: harbor)"}),
    )
}

#[cfg(test)]
mod tests {
    use super::super::harbor_style::root_filter_fallback_warning;
    use aiperf_eval::model::wire::dataset::{
        DatasetProvenance, DatasetRelease, DatasetReleaseMember, DatasetTaskSource,
    };

    #[test]
    fn old_root_warning_exposes_exact_fallback_without_claiming_authored_identity() {
        let release = |root_filter_name| {
            DatasetRelease::new(
                "roots".into(),
                "1".into(),
                DatasetProvenance::Hub {
                    service: "https://example.invalid".into(),
                },
                vec![DatasetReleaseMember {
                    ordinal: 0,
                    name: "safe-member-name".into(),
                    source: DatasetTaskSource::Git {
                        url: "https://example.invalid/tasks.git".into(),
                        commit: "a".repeat(40),
                        path: ".".into(),
                    },
                    root_filter_name,
                }],
                Vec::new(),
                Vec::new(),
            )
            .unwrap()
        };
        let old = release(None);
        let warning = root_filter_fallback_warning(&old).unwrap();
        assert!(warning.contains("resolved-source identity"));
        assert!(warning.contains("lacks authored naming context"));
        assert!(warning.contains(&format!("0={}", old.members()[0].filter_name())));
        let authored = release(Some(old.members()[0].filter_name().into_owned()));
        assert!(root_filter_fallback_warning(&authored).is_none());
    }
}
