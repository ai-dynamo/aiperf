// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original private input bytes, bound to a terminal plan and protected association.
//! These records are archival descriptions, never preparation, replay or execution authority.

use crate::runs::run_plan::{ownership::DirectRunOwner, terminal::TerminalPlanV1};
use aiperf_core::digest::artifact_digest::ArtifactDigest;
#[cfg(unix)]
use anyhow::Context;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::fs::File;
#[cfg(unix)]
use std::io::{Read, Seek};

#[cfg(unix)]
mod archive;
#[cfg(unix)]
mod source;

/// Versioned original-input archive marker.
pub const TERMINAL_INPUT_SCHEMA: &str = "aiperf.eval.terminal-inputs/1";
/// Create-new completion marker; its presence alone is not proof of a complete archive.
pub const TERMINAL_INPUT_MANIFEST_FILE: &str = "terminal-inputs.json";
/// Retained reference evidence, never suite eligibility or terminal grading authority.
pub const REFERENCE_ELIGIBILITY_FILE: &str = "reference-eligibility.json";
#[cfg(unix)]
const CONFIG_FILE: &str = "eval.yaml";
#[cfg(unix)]
const LOCK_FILE: &str = "dataset.lock.json";

/// Exact byte identity of one already-produced input file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputArtifactIdentity {
    /// Canonical digest of original bytes, never a fresh configuration serialization.
    pub digest: ArtifactDigest,
    /// Original byte length; verification streams rather than imposing a payload cap.
    pub bytes: u64,
}
impl InputArtifactIdentity {
    fn from_bytes(bytes: &[u8]) -> Self {
        Self {
            digest: ArtifactDigest::from_bytes(bytes),
            bytes: bytes.len() as u64,
        }
    }
}

/// Exact full-source bytes and the original normalization name, not an execution capability.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetainedSourceInput {
    /// Original encoded source archive, including its primary-file and naming metadata.
    pub archive: InputArtifactIdentity,
    /// Actual original normalized package name, not its run storage label.
    pub task_name: String,
}

/// Required archive files, independently recorded in the original terminal plan.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminalInputIdentity {
    /// Exact original private authoring bytes; not a sanitized public projection.
    pub config_yaml: InputArtifactIdentity,
    /// Original executable lock bytes; explicit null means a local/Git run has no dataset lock.
    #[serde(deserialize_with = "Option::deserialize")]
    pub dataset_lock_json: Option<InputArtifactIdentity>,
    /// Explicit null means no reference evidence was retained for this archive.
    #[serde(deserialize_with = "Option::deserialize")]
    pub reference_eligibility_json: Option<InputArtifactIdentity>,
    /// Full retained source context; an omission remains unrecorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retained_source: Option<RetainedSourceInput>,
    /// Complete dataset-level file bytes; an omission remains unrecorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_context: Option<InputArtifactIdentity>,
    /// Original private authored request-source bytes; an omission stays unrecorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_source_json: Option<InputArtifactIdentity>,
}

/// Original private bytes and their immutable identity; no runtime configuration serializer.
pub struct TerminalInputFiles {
    config_yaml: Vec<u8>,
    dataset_lock_json: Option<Vec<u8>>,
    reference_eligibility_json: Option<Vec<u8>>,
    request_source_json: Option<Vec<u8>>,
    identity: TerminalInputIdentity,
    #[cfg(unix)]
    source_archive: Option<source::SourceFile>,
    #[cfg(unix)]
    dataset_context: Option<archive::InputArchive>,
}

/// Strict archival correlation; validating it grants no process or retry capability.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminalInputManifest {
    /// Exactly [`TERMINAL_INPUT_SCHEMA`].
    pub schema: String,
    /// Original locked plan bytes, including its required archive identity.
    pub plan_digest: ArtifactDigest,
    /// Original protected association bytes, including retained image evidence.
    pub association_digest: ArtifactDigest,
    /// Original input byte identities, equal to the plan's independent record.
    pub inputs: TerminalInputIdentity,
}

impl TerminalInputFiles {
    /// Retains already-produced bytes without lookup, acquisition or serialization.
    pub fn new(
        config_yaml: Vec<u8>,
        dataset_lock_json: Option<Vec<u8>>,
        reference_eligibility_json: Option<Vec<u8>>,
    ) -> Self {
        let identity = TerminalInputIdentity {
            config_yaml: InputArtifactIdentity::from_bytes(&config_yaml),
            dataset_lock_json: dataset_lock_json
                .as_deref()
                .map(InputArtifactIdentity::from_bytes),
            reference_eligibility_json: reference_eligibility_json
                .as_deref()
                .map(InputArtifactIdentity::from_bytes),
            retained_source: None,
            dataset_context: None,
            request_source_json: None,
        };
        Self {
            config_yaml,
            dataset_lock_json,
            reference_eligibility_json,
            request_source_json: None,
            identity,
            #[cfg(unix)]
            source_archive: None,
            #[cfg(unix)]
            dataset_context: None,
        }
    }

    /// Retains original private authored request sources, never resolved host/dotenv values.
    /// The application owns strict request decoding; this owner preserves only exact bytes.
    pub fn with_request_source(mut self, bytes: Vec<u8>) -> Self {
        self.identity.request_source_json = Some(InputArtifactIdentity::from_bytes(&bytes));
        self.request_source_json = Some(bytes);
        self
    }

    /// Retains the actual original imported source without rereading a configured location.
    pub fn with_source(self, imported: &crate::source::import::ImportedTask) -> Result<Self> {
        #[cfg(not(unix))]
        {
            let _ = (self, imported);
            bail!("retained source custody is unavailable");
        }
        #[cfg(unix)]
        {
            let mut files = self;
            let (source, identity) = source::SourceFile::capture(imported)?;
            files.identity.retained_source = Some(identity);
            files.source_archive = Some(source);
            Ok(files)
        }
    }
    /// Stages the complete original shared-file map against the retained executable lock.
    pub fn with_dataset_files(
        self,
        retained: &std::collections::BTreeMap<String, Vec<u8>>,
    ) -> Result<Self> {
        #[cfg(not(unix))]
        {
            let _ = (self, retained);
            bail!("retained dataset context custody is unavailable");
        }
        #[cfg(unix)]
        {
            let mut files = self;
            let lock =
                crate::model::wire::executable_dataset::ExecutableDatasetLock::from_json_bytes(
                    files
                        .dataset_lock_json
                        .as_deref()
                        .context("dataset context requires an original executable lock")?,
                )?;
            let archive = archive::InputArchive::capture(|file| {
                crate::model::wire::dataset_context::write_dataset_context(&lock, retained, file)?;
                Ok(())
            })?;
            files.identity.dataset_context = Some(archive.identity().clone());
            files.dataset_context = Some(archive);
            Ok(files)
        }
    }
    /// The independent plan projection of these original immutable bytes.
    pub fn identity(&self) -> &TerminalInputIdentity {
        &self.identity
    }

    /// Publishes under the original owner, syncing payload entries before the final marker.
    /// A partial publication is never repaired, overwritten or treated as completion.
    pub fn publish(&self, owner: &DirectRunOwner) -> Result<()> {
        let bytes = owner.plan_bytes()?;
        let plan = TerminalPlanV1::from_slice(&bytes)?;
        if plan.fields().input_archive.as_ref() != Some(&self.identity) {
            bail!("terminal input bytes differ from the original plan identity");
        }
        if self.identity.dataset_lock_json.is_none() && !plan.fields().source.lock_sha256.is_empty()
        {
            bail!("required original dataset lock is unrecorded");
        }
        #[cfg(unix)]
        if let Some(source) = &self.source_archive {
            source.check_plan(&plan)?;
        }
        #[cfg(unix)]
        if self.dataset_context.is_some() {
            let lock =
                crate::model::wire::executable_dataset::ExecutableDatasetLock::from_json_bytes(
                    self.dataset_lock_json
                        .as_deref()
                        .context("dataset context requires an original executable lock")?,
                )?;
            if lock.digest_sha256() != plan.fields().source.lock_sha256 {
                bail!("retained dataset context differs from the original terminal plan lock");
            }
        }
        let association = owner.read_terminal_association_bytes()?;
        let manifest = TerminalInputManifest {
            schema: TERMINAL_INPUT_SCHEMA.into(),
            plan_digest: ArtifactDigest::from_bytes(&bytes),
            association_digest: ArtifactDigest::from_bytes(&association),
            inputs: self.identity.clone(),
        };
        #[cfg(not(unix))]
        {
            let _ = (
                manifest,
                &self.config_yaml,
                &self.dataset_lock_json,
                &self.reference_eligibility_json,
            );
            bail!("descriptor-relative terminal input archival is unavailable");
        }
        #[cfg(unix)]
        {
            use aiperf_core::fsio::artifact_file::write_create_new_at;
            let directory = owner.directory()?;
            write_create_new_at(directory, CONFIG_FILE, &self.config_yaml)?;
            if let Some(bytes) = &self.dataset_lock_json {
                write_create_new_at(directory, LOCK_FILE, bytes)?;
            }
            if let Some(bytes) = &self.reference_eligibility_json {
                write_create_new_at(directory, REFERENCE_ELIGIBILITY_FILE, bytes)?;
            }
            if let Some(bytes) = &self.request_source_json {
                write_create_new_at(directory, "request-source.json", bytes)?;
            }
            if let Some(source) = &self.source_archive {
                source.publish(
                    directory,
                    self.identity
                        .retained_source
                        .as_ref()
                        .context("retained source identity missing")?,
                )?;
            }
            if let Some(context) = &self.dataset_context {
                context.publish(directory, "dataset-context.tar")?;
            }
            directory.sync_all()?;
            write_create_new_at(
                directory,
                TERMINAL_INPUT_MANIFEST_FILE,
                &serde_json::to_vec_pretty(&manifest)?,
            )?;
            directory.sync_all()?;
            Ok(())
        }
    }
}

/// Checks required archival bytes from one retained directory and the original plan bytes.
/// Absence stays unrecorded. The result never authorizes rereads or execution.
pub fn read_terminal_input_archive(
    directory: &File,
    original_plan: &[u8],
) -> Result<Option<TerminalInputManifest>> {
    Ok(read_terminal_input_archive_held(directory, original_plan)?.map(|record| record.manifest))
}

struct ReadInputArchive {
    manifest: TerminalInputManifest,
    #[cfg(unix)]
    configuration: File,
    #[cfg(unix)]
    request_source: Option<File>,
    #[cfg(unix)]
    source: Option<File>,
    #[cfg(unix)]
    dataset_context: Option<File>,
    #[cfg(unix)]
    dataset_lock: Option<File>,
    #[cfg(unix)]
    plan: TerminalPlanV1,
}

/// Reloads descriptive source context after verifying the original plan-bound archive.
/// Neither returned package data nor archive metadata recreates sealed execution authority.
pub fn read_terminal_source_archive(
    directory: &File,
    original_plan: &[u8],
    limits: crate::model::wire::import::HarborDatasetSourceLimits,
) -> Result<Option<crate::source::import::ImportedTask>> {
    let Some(record) = read_terminal_input_archive_held(directory, original_plan)? else {
        return Ok(None);
    };
    #[cfg(unix)]
    {
        source::reload(&record.plan, &record.manifest, record.source, limits)
    }
    #[cfg(not(unix))]
    {
        let _ = (record, limits);
        bail!("retained source custody is unavailable");
    }
}

/// Reloads descriptive shared files from the same descriptor verified against the original plan.
/// The lock and payload are retained data, never sealed execution or recovery capabilities.
pub fn read_terminal_dataset_context(
    directory: &File,
    original_plan: &[u8],
    limits: crate::model::wire::import::HarborDatasetSourceLimits,
) -> Result<Option<std::collections::BTreeMap<String, Vec<u8>>>> {
    let Some(record) = read_terminal_input_archive_held(directory, original_plan)? else {
        return Ok(None);
    };
    #[cfg(not(unix))]
    {
        let _ = (record, limits);
        bail!("retained dataset context custody is unavailable");
    }
    #[cfg(unix)]
    {
        reload_dataset_context(
            &record.plan,
            &record.manifest,
            record.dataset_lock,
            record.dataset_context,
            limits,
        )
    }
}
#[cfg(unix)]
fn reload_dataset_context(
    plan: &TerminalPlanV1,
    manifest: &TerminalInputManifest,
    dataset_lock: Option<File>,
    dataset_context: Option<File>,
    limits: crate::model::wire::import::HarborDatasetSourceLimits,
) -> Result<Option<std::collections::BTreeMap<String, Vec<u8>>>> {
    let Some(context) = dataset_context else {
        return Ok(None);
    };
    let mut bytes = Vec::new();
    let lock_identity = manifest
        .inputs
        .dataset_lock_json
        .as_ref()
        .context("dataset context requires an original executable lock")?;
    dataset_lock
        .context("required original dataset lock is missing")?
        .take(lock_identity.bytes.saturating_add(1))
        .read_to_end(&mut bytes)?;
    let lock =
        crate::model::wire::executable_dataset::ExecutableDatasetLock::from_json_bytes(&bytes)?;
    if lock.digest_sha256() != plan.fields().source.lock_sha256 {
        bail!("retained dataset context differs from the original terminal plan lock");
    }
    Ok(Some(
        crate::model::wire::dataset_context::read_dataset_context(&lock, context, limits)?,
    ))
}

/// Descriptive retained context with omissions preserved explicitly.
pub struct RetainedTerminalContext {
    /// Exact original private authoring bytes, never a serialized live configuration.
    pub config_yaml: Vec<u8>,
    /// Exact original executable lock bytes; standalone local/Git absence remains absent.
    pub dataset_lock_json: Option<Vec<u8>>,
    /// Exact private authored request source; absence is never inferred from other inputs.
    pub request_source_json: Option<Vec<u8>>,
    /// Original package, when independently recorded in the plan.
    pub source: Option<crate::source::import::ImportedTask>,
    /// Original release-level files, when independently recorded in the plan.
    pub dataset_files: Option<std::collections::BTreeMap<String, Vec<u8>>>,
}

/// Reloads package and shared files in one transaction under the original aggregate budget.
/// This grants no Driver, credential, grading, or interrupted-run recovery authority.
pub fn read_terminal_retained_context(
    directory: &File,
    original_plan: &[u8],
    limits: crate::model::wire::import::HarborDatasetSourceLimits,
) -> Result<Option<RetainedTerminalContext>> {
    read_terminal_retained_context_with_limits(directory, original_plan, |_| Ok(limits))
}

/// Derives the original source budget from verified original authoring before payload restoration.
/// The callback does not need to reopen the authoring path or resolve private inputs.
pub fn read_terminal_retained_context_with_limits(
    directory: &File,
    original_plan: &[u8],
    resolve_limits: impl FnOnce(&[u8]) -> Result<crate::model::wire::import::HarborDatasetSourceLimits>,
) -> Result<Option<RetainedTerminalContext>> {
    let Some(record) = read_terminal_input_archive_held(directory, original_plan)? else {
        return Ok(None);
    };
    #[cfg(not(unix))]
    {
        let _ = (record, resolve_limits);
        bail!("retained context custody is unavailable");
    }
    #[cfg(unix)]
    {
        let mut record = record;
        let config_yaml = read_verified_original_bytes(
            &mut record.configuration,
            &record.manifest.inputs.config_yaml,
        )?;
        let limits = resolve_limits(&config_yaml)?;
        let dataset_lock_json = match (
            record.dataset_lock.as_mut(),
            record.manifest.inputs.dataset_lock_json.as_ref(),
        ) {
            (Some(file), Some(identity)) => Some(read_verified_original_bytes(file, identity)?),
            (None, None) => None,
            _ => bail!("original executable lock descriptor differs from its identity"),
        };
        let request_source_json = match (
            record.request_source.as_mut(),
            record.manifest.inputs.request_source_json.as_ref(),
        ) {
            (Some(file), Some(identity)) => Some(read_verified_original_bytes(file, identity)?),
            (None, None) => None,
            _ => bail!("original request-source descriptor differs from its identity"),
        };
        let source = source::reload(&record.plan, &record.manifest, record.source, limits)?;
        let (bytes, entries) = source
            .as_ref()
            .map(|imported| imported.package.retained_source().source_usage())
            .unwrap_or((0, 0));
        let remaining = crate::model::wire::import::HarborDatasetSourceLimits {
            bytes: limits
                .bytes
                .checked_sub(bytes)
                .context("retained source exceeds aggregate byte budget")?,
            entries: limits
                .entries
                .checked_sub(entries)
                .context("retained source exceeds aggregate entry budget")?,
        };
        let dataset_files = reload_dataset_context(
            &record.plan,
            &record.manifest,
            record.dataset_lock,
            record.dataset_context,
            remaining,
        )?;
        Ok(Some(RetainedTerminalContext {
            config_yaml,
            dataset_lock_json,
            request_source_json,
            source,
            dataset_files,
        }))
    }
}

#[cfg(unix)]
fn read_verified_original_bytes(
    file: &mut File,
    identity: &InputArtifactIdentity,
) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    (&mut *file)
        .take(identity.bytes.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 != identity.bytes || ArtifactDigest::from_bytes(&bytes) != identity.digest
    {
        bail!("original authoring bytes differ from their recorded identity");
    }
    file.rewind()?;
    Ok(bytes)
}

fn read_terminal_input_archive_held(
    directory: &File,
    original_plan: &[u8],
) -> Result<Option<ReadInputArchive>> {
    #[cfg(not(unix))]
    {
        let _ = (directory, original_plan);
        bail!("descriptor-relative terminal input archival is unavailable");
    }
    #[cfg(unix)]
    {
        let plan = TerminalPlanV1::from_slice(original_plan)?;
        let Some(expected) = &plan.fields().input_archive else {
            match aiperf_core::fsio::artifact_file::open_regular_file_at(
                directory,
                TERMINAL_INPUT_MANIFEST_FILE,
            ) {
                Ok(_) => bail!("unbound terminal input archive conflicts with the plan"),
                Err(error)
                    if error
                        .downcast_ref::<std::io::Error>()
                        .is_some_and(|source| source.kind() == std::io::ErrorKind::NotFound) => {}
                Err(error) => return Err(error),
            }
            return Ok(None);
        };

        use aiperf_core::fsio::artifact_file::open_regular_file_at;
        let bounded = |name| -> Result<Vec<u8>> {
            let mut bytes = Vec::new();
            open_regular_file_at(directory, name)?
                .take(crate::runs::run_plan::ownership::MAX_PLAN_BYTES + 1)
                .read_to_end(&mut bytes)?;
            if bytes.len() as u64 > crate::runs::run_plan::ownership::MAX_PLAN_BYTES {
                bail!("terminal input archive metadata exceeds its bound");
            }
            Ok(bytes)
        };
        let raw = bounded(TERMINAL_INPUT_MANIFEST_FILE)
            .context("reading required terminal input archive manifest")?;
        let manifest: TerminalInputManifest = serde_json::from_slice(&raw)
            .map_err(|_| anyhow::anyhow!("invalid terminal input archive manifest"))?;
        if manifest.schema != TERMINAL_INPUT_SCHEMA
            || &manifest.inputs != expected
            || manifest.plan_digest != ArtifactDigest::from_bytes(original_plan)
            || manifest.association_digest
                != ArtifactDigest::from_bytes(&bounded(
                    crate::runs::run_plan::ownership::TERMINAL_ASSOCIATION_FILE,
                )?)
        {
            bail!("terminal input archive differs from its original plan or association");
        }
        let check = |name, record: &InputArtifactIdentity| -> Result<File> {
            let mut file = open_regular_file_at(directory, name)?;
            if file.metadata()?.len() != record.bytes
                || ArtifactDigest::from_reader((&mut file).take(record.bytes.saturating_add(1)))?
                    != record.digest
            {
                bail!("terminal input archive payload differs from its recorded identity");
            }
            file.rewind()?;
            Ok(file)
        };
        if expected.dataset_lock_json.is_none()
            && (!plan.fields().source.lock_sha256.is_empty() || expected.dataset_context.is_some())
        {
            bail!("required original dataset lock is unrecorded");
        }
        let configuration = check(CONFIG_FILE, &expected.config_yaml)?;
        let dataset_lock = expected
            .dataset_lock_json
            .as_ref()
            .map(|identity| check(LOCK_FILE, identity))
            .transpose()?;
        if let Some(record) = &expected.reference_eligibility_json {
            check(REFERENCE_ELIGIBILITY_FILE, record)?;
        }
        let request_source = expected
            .request_source_json
            .as_ref()
            .map(|identity| check("request-source.json", identity))
            .transpose()?;
        let source = expected
            .retained_source
            .as_ref()
            .map(|identity| check(source::SOURCE_ARCHIVE_FILE, &identity.archive))
            .transpose()?;
        let dataset_context = expected
            .dataset_context
            .as_ref()
            .map(|identity| check("dataset-context.tar", identity))
            .transpose()?;
        Ok(Some(ReadInputArchive {
            manifest,
            configuration,
            request_source,
            source,
            dataset_context,
            dataset_lock,
            plan,
        }))
    }
}

#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    clippy::unreachable,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod tests {
    use super::*;
    use crate::execution::contracts::terminal_identity::test_support::terminal_association_fixture;
    use crate::runs::run_plan::terminal::{
        TerminalPlanInputs, TerminalPlanSource, write_terminal_plan,
    };
    #[test]
    fn original_request_sources_are_plan_bound_and_absence_is_not_backfilled() {
        let original = br#"{"origin":"shortcut","env_file":"original.env"}"#;
        for recorded in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let files = if recorded {
                files(false).with_request_source(original.to_vec())
            } else {
                files(false)
            };
            let owner = owner(root.path(), Some(&files));
            files.publish(&owner).unwrap();
            let plan = owner.plan_bytes().unwrap();
            let read = || {
                read_terminal_retained_context(
                    owner.directory().unwrap(),
                    &plan,
                    crate::model::wire::import::HarborDatasetSourceLimits {
                        bytes: 0,
                        entries: 0,
                    },
                )
            };
            assert_eq!(
                read().unwrap().unwrap().request_source_json.as_deref(),
                recorded.then_some(original.as_slice())
            );
            let path = root.path().join("request-source.json");
            std::fs::write(&path, b"changed authored request source").unwrap();
            if recorded {
                assert!(read().is_err());
                std::fs::remove_file(&path).unwrap();
                assert!(read().is_err());
                let outside = root.path().join("outside");
                std::fs::write(&outside, original).unwrap();
                std::os::unix::fs::symlink(&outside, &path).unwrap();
                assert!(read().is_err());
                std::fs::remove_file(&path).unwrap();
                aiperf_core::fsio::artifact_file::write_create_new_at(
                    owner.directory().unwrap(),
                    "request-source.json",
                    original,
                )
                .unwrap();
                assert_eq!(
                    read().unwrap().unwrap().request_source_json.as_deref(),
                    Some(original.as_slice())
                );
            } else {
                assert!(read().unwrap().unwrap().request_source_json.is_none());
                assert!(
                    serde_json::to_value(files.identity())
                        .unwrap()
                        .get("request_source_json")
                        .is_none()
                );
            }
        }
    }

    #[test]
    fn original_authoring_bytes_keep_verified_custody_and_recheck_identity() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("original");
        let retained = root.path().join("held");
        let bytes = b"original private authoring";
        std::fs::write(&path, bytes).unwrap();
        let mut file = File::open(&path).unwrap();
        let identity = InputArtifactIdentity::from_bytes(bytes);
        std::fs::rename(&path, &retained).unwrap();
        std::os::unix::fs::symlink(root.path().join("absent"), &path).unwrap();
        for _ in 0..2 {
            assert_eq!(
                read_verified_original_bytes(&mut file, &identity).unwrap(),
                bytes
            );
            assert_eq!(file.stream_position().unwrap(), 0);
        }
        std::fs::write(&retained, vec![b'x'; bytes.len()]).unwrap();
        assert!(read_verified_original_bytes(&mut file, &identity).is_err());
    }

    fn plan_inputs(archive: Option<TerminalInputIdentity>) -> TerminalPlanInputs {
        let (imported, association) = terminal_association_fixture(false);
        let name = "group/\u{03bb}";
        let source = {
            TerminalPlanSource {
                name: name.to_owned(),
                ordinal: 0,
                dataset_name: String::new(),
                lock_sha256: String::new(),
                selection_sha256: String::new(),
                harbor_sha256: String::new(),
                source_digest: imported.report.source_digest.clone(),
                normalized_package_digest: imported.report.normalized_digest.clone(),
            }
        };
        TerminalPlanInputs {
            input_archive: archive,
            configuration_schema: "aiperf.eval/1".into(),
            source,
            is_public: false,
            policy: association.policy,
            runtime: association.runtime,
            trial: association.trial,
        }
    }

    fn files(reference: bool) -> TerminalInputFiles {
        TerminalInputFiles::new(
            b"original authoring bytes".to_vec(),
            Some(b"original lock bytes".to_vec()),
            reference.then(|| b"original reference bytes".to_vec()),
        )
    }
    fn owner(root: &std::path::Path, files: Option<&TerminalInputFiles>) -> DirectRunOwner {
        write_terminal_plan(
            root,
            plan_inputs(files.map(|files| files.identity().clone())),
        )
        .unwrap();
        let owner = DirectRunOwner::acquire(root).unwrap();
        owner
            .persist_terminal_association_bytes(b"original protected association bytes")
            .unwrap();
        owner
    }
    fn dataset_files() -> (TerminalInputFiles, String) {
        use crate::model::wire::dataset::{
            AcquiredDatasetMember, DatasetFile, DatasetLockV2, DatasetProvenance, DatasetRelease,
            DatasetReleaseMember, DatasetTaskSource,
        };
        let (imported, _) = terminal_association_fixture(false);
        let release = DatasetRelease::new(
            "fixture".into(),
            "1".into(),
            DatasetProvenance::Hub {
                service: "https://example.invalid".into(),
            },
            vec![DatasetReleaseMember {
                ordinal: 0,
                name: "member".into(),
                root_filter_name: None,
                source: DatasetTaskSource::Git {
                    url: "https://example.invalid/tasks.git".into(),
                    commit: "a".repeat(40),
                    path: "task".into(),
                },
            }],
            vec![DatasetFile {
                path: "metrics/λ.py".into(),
                storage_path: "opaque/original.py".into(),
                content_hash: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
                    .into(),
            }],
            vec![],
        )
        .unwrap();
        let selection = release.select_ordinals(&[0], None).unwrap();
        let lock = DatasetLockV2::new(
            release,
            selection,
            vec![AcquiredDatasetMember {
                ordinal: 0,
                name: "member".into(),
                harbor_sha256: imported.package.retained_source().harbor_sha256().unwrap(),
                source_digest: imported.report.source_digest,
                normalized_package_digest: imported.report.normalized_digest,
            }],
        )
        .unwrap();
        let digest = lock.digest_sha256().to_owned();
        let files = TerminalInputFiles::new(
            b"original config".to_vec(),
            Some(lock.to_json_bytes().unwrap()),
            None,
        )
        .with_dataset_files(&std::collections::BTreeMap::from([(
            "metrics/λ.py".into(),
            b"abc".to_vec(),
        )]))
        .unwrap();
        (files, digest)
    }

    #[test]
    fn dataset_context_publication_and_reload_stay_with_original_held_directory() {
        let (files, digest) = dataset_files();
        let outer = tempfile::tempdir().unwrap();
        let initial = outer.path().join("initial");
        std::fs::create_dir(&initial).unwrap();
        let mut inputs = plan_inputs(Some(files.identity().clone()));
        inputs.source.lock_sha256 = digest;
        write_terminal_plan(&initial, inputs).unwrap();
        let owner = DirectRunOwner::acquire(&initial).unwrap();
        owner
            .persist_terminal_association_bytes(b"original protected association bytes")
            .unwrap();
        let moved = outer.path().join("moved");
        std::fs::rename(&initial, &moved).unwrap();
        let canary = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(canary.path(), &initial).unwrap();
        files.publish(&owner).unwrap();
        drop(files);
        let plan = owner.plan_bytes().unwrap();
        let limits = crate::model::wire::import::HarborDatasetSourceLimits {
            bytes: 3,
            entries: 1,
        };
        let restored = read_terminal_dataset_context(owner.directory().unwrap(), &plan, limits)
            .unwrap()
            .unwrap();
        assert_eq!(
            restored,
            std::collections::BTreeMap::from([("metrics/λ.py".into(), b"abc".to_vec())])
        );
        assert!(canary.path().read_dir().unwrap().next().is_none());
        let path = moved.join("dataset-context.tar");
        std::fs::write(&path, b"changed").unwrap();
        assert!(read_terminal_dataset_context(owner.directory().unwrap(), &plan, limits).is_err());
        std::fs::remove_file(&path).unwrap();
        assert!(read_terminal_dataset_context(owner.directory().unwrap(), &plan, limits).is_err());
        let outside = canary.path().join("outside");
        std::fs::write(&outside, b"outside canary").unwrap();
        std::os::unix::fs::symlink(&outside, &path).unwrap();
        assert!(read_terminal_dataset_context(owner.directory().unwrap(), &plan, limits).is_err());
        assert_eq!(std::fs::read(outside).unwrap(), b"outside canary");
    }

    #[test]
    fn retained_context_shares_original_source_and_dataset_file_budgets() {
        let (files, digest) = dataset_files();
        let (imported, _) = terminal_association_fixture(false);
        let expected = imported.report.clone();
        let (bytes, entries) = imported.package.retained_source().source_usage();
        let files = files.with_source(&imported).unwrap();
        drop(imported);
        let root = tempfile::tempdir().unwrap();
        let mut inputs = plan_inputs(Some(files.identity().clone()));
        inputs.source.lock_sha256 = digest;
        write_terminal_plan(root.path(), inputs).unwrap();
        let owner = DirectRunOwner::acquire(root.path()).unwrap();
        owner
            .persist_terminal_association_bytes(b"original protected association bytes")
            .unwrap();
        files.publish(&owner).unwrap();
        drop(files);
        let plan = owner.plan_bytes().unwrap();
        let exact = crate::model::wire::import::HarborDatasetSourceLimits {
            bytes: bytes + 3,
            entries: entries + 1,
        };
        let restored = read_terminal_retained_context(owner.directory().unwrap(), &plan, exact)
            .unwrap()
            .unwrap();
        assert_eq!(restored.source.unwrap().report, expected);
        assert_eq!(
            restored.dataset_files.unwrap(),
            std::collections::BTreeMap::from([("metrics/λ.py".into(), b"abc".to_vec())])
        );
        for limits in [
            crate::model::wire::import::HarborDatasetSourceLimits {
                bytes: exact.bytes - 1,
                ..exact
            },
            crate::model::wire::import::HarborDatasetSourceLimits {
                entries: exact.entries - 1,
                ..exact
            },
        ] {
            assert!(
                read_terminal_retained_context(owner.directory().unwrap(), &plan, limits).is_err()
            );
        }
        assert!(
            read_terminal_source_archive(
                owner.directory().unwrap(),
                &plan,
                crate::model::wire::import::HarborDatasetSourceLimits { bytes, entries }
            )
            .unwrap()
            .is_some()
        );
        assert!(
            read_terminal_dataset_context(
                owner.directory().unwrap(),
                &plan,
                crate::model::wire::import::HarborDatasetSourceLimits {
                    bytes: 3,
                    entries: 1
                }
            )
            .unwrap()
            .is_some()
        );
    }

    #[test]
    fn dataset_context_refuses_a_foreign_original_plan_before_publication() {
        let (files, _) = dataset_files();
        let root = tempfile::tempdir().unwrap();
        let owner = owner(root.path(), Some(&files));
        assert_eq!(
            files.publish(&owner).unwrap_err().to_string(),
            "retained dataset context differs from the original terminal plan lock"
        );
        assert!(!root.path().join("eval.yaml").exists());
        assert!(!root.path().join("dataset-context.tar").exists());
        assert!(!root.path().join(TERMINAL_INPUT_MANIFEST_FILE).exists());
    }

    #[test]
    fn retained_source_roundtrips_from_renamed_held_run_after_original_drop() {
        let (imported, _) = terminal_association_fixture(false);
        let expected = imported.report.clone();
        let (bytes, entries) = imported.package.retained_source().source_usage();
        let limits = crate::model::wire::import::HarborDatasetSourceLimits { bytes, entries };
        let files = files(true).with_source(&imported).unwrap();
        assert!(
            files
                .identity()
                .retained_source
                .as_ref()
                .unwrap()
                .archive
                .bytes
                > bytes
        );
        drop(imported);
        let outer = tempfile::tempdir().unwrap();
        let initial = outer.path().join("initial");
        std::fs::create_dir(&initial).unwrap();
        let owner = owner(&initial, Some(&files));
        let moved = outer.path().join("moved");
        std::fs::rename(&initial, &moved).unwrap();
        let canary = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(canary.path(), &initial).unwrap();
        files.publish(&owner).unwrap();
        let plan = owner.plan_bytes().unwrap();
        let restored = read_terminal_source_archive(owner.directory().unwrap(), &plan, limits)
            .unwrap()
            .unwrap();
        assert_eq!(restored.report, expected);
        assert_eq!(
            restored.package.identity_digest(),
            expected.normalized_digest
        );
        assert!(moved.join(source::SOURCE_ARCHIVE_FILE).is_file());
        assert!(!canary.path().join(source::SOURCE_ARCHIVE_FILE).exists());
        assert!(!canary.path().join(TERMINAL_INPUT_MANIFEST_FILE).exists());
    }

    #[test]
    fn retained_source_is_required_and_derived_links_cannot_supply_it() {
        for mutation in 0..4 {
            let (imported, _) = terminal_association_fixture(false);
            let files = files(false).with_source(&imported).unwrap();
            let root = tempfile::tempdir().unwrap();
            let owner = owner(root.path(), Some(&files));
            files.publish(&owner).unwrap();
            let plan = owner.plan_bytes().unwrap();
            let canary = tempfile::NamedTempFile::new().unwrap();
            std::fs::write(canary.path(), b"untouched").unwrap();
            let source_path = root.path().join(source::SOURCE_ARCHIVE_FILE);
            match mutation {
                0 => std::fs::remove_file(&source_path).unwrap(),
                1 => std::fs::write(&source_path, b"changed").unwrap(),
                2 => {
                    std::fs::remove_file(&source_path).unwrap();
                    std::os::unix::fs::symlink(canary.path(), &source_path).unwrap();
                }
                3 => {
                    let path = root.path().join(TERMINAL_INPUT_MANIFEST_FILE);
                    let mut manifest: TerminalInputManifest =
                        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
                    manifest.inputs.retained_source = None;
                    std::fs::write(path, serde_json::to_vec(&manifest).unwrap()).unwrap();
                }
                _ => unreachable!(),
            }
            assert!(
                read_terminal_source_archive(
                    owner.directory().unwrap(),
                    &plan,
                    crate::model::wire::import::HarborDatasetSourceLimits {
                        bytes: u64::MAX,
                        entries: usize::MAX
                    }
                )
                .is_err()
            );
            assert_eq!(std::fs::read(canary.path()).unwrap(), b"untouched");
        }
    }

    #[test]
    fn retained_source_publication_compares_the_independent_original_plan() {
        let (mut imported, _) = terminal_association_fixture(false);
        let original = imported.report.clone();
        imported.report.source_digest = ArtifactDigest::from_bytes(b"foreign");
        assert!(files(false).with_source(&imported).is_err());
        imported.report = original;
        let foreign_root = tempfile::tempdir().unwrap();
        imported
            .package
            .materialize_source_into(foreign_root.path())
            .unwrap();
        let manifest = foreign_root.path().join("task.toml");
        let mut foreign_bytes = std::fs::read(&manifest).unwrap();
        foreign_bytes.push(b'\n');
        std::fs::write(manifest, foreign_bytes).unwrap();
        let source =
            crate::source::import::acquire_source_tree(foreign_root.path(), "task.toml").unwrap();
        let foreign = crate::source::import::HarborImporter::import_named_acquired(
            source,
            imported.package.id(),
        )
        .unwrap();
        assert_ne!(foreign.report.source_digest, imported.report.source_digest);
        let files = files(false).with_source(&foreign).unwrap();
        let root = tempfile::tempdir().unwrap();
        let owner = owner(root.path(), Some(&files));
        let plan = TerminalPlanV1::from_slice(&owner.plan_bytes().unwrap()).unwrap();
        assert_eq!(
            plan.fields().source.source_digest,
            imported.report.source_digest
        );
        let error = files.publish(&owner).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("retained source differs from the original terminal plan")
        );
        assert!(!root.path().join(CONFIG_FILE).exists());
        assert!(!root.path().join(source::SOURCE_ARCHIVE_FILE).exists());
        assert!(!root.path().join(TERMINAL_INPUT_MANIFEST_FILE).exists());
    }

    #[test]
    fn retained_source_reload_refuses_foreign_normalization_context() {
        let (imported, _) = terminal_association_fixture(false);
        let mut files = files(false).with_source(&imported).unwrap();
        files.identity.retained_source.as_mut().unwrap().task_name = "foreign-name".into();
        let root = tempfile::tempdir().unwrap();
        let owner = owner(root.path(), Some(&files));
        files.publish(&owner).unwrap();
        let plan = owner.plan_bytes().unwrap();
        assert!(read_terminal_input_archive(owner.directory().unwrap(), &plan).is_ok());
        assert!(
            read_terminal_source_archive(
                owner.directory().unwrap(),
                &plan,
                crate::model::wire::import::HarborDatasetSourceLimits {
                    bytes: u64::MAX,
                    entries: usize::MAX
                }
            )
            .is_err()
        );
    }

    #[test]
    fn source_omission_is_not_backfilled_from_a_foreign_file() {
        let files = files(false);
        assert!(
            serde_json::to_value(files.identity())
                .unwrap()
                .get("retained_source")
                .is_none()
        );
        let root = tempfile::tempdir().unwrap();
        let owner = owner(root.path(), Some(&files));
        files.publish(&owner).unwrap();
        let plan = owner.plan_bytes().unwrap();
        std::fs::write(
            root.path().join(source::SOURCE_ARCHIVE_FILE),
            b"foreign source",
        )
        .unwrap();
        assert!(
            read_terminal_source_archive(
                owner.directory().unwrap(),
                &plan,
                crate::model::wire::import::HarborDatasetSourceLimits {
                    bytes: 1,
                    entries: 1
                }
            )
            .unwrap()
            .is_none()
        );
    }

    #[test]
    fn explicit_absent_dataset_lock_preserves_original_document_and_source() {
        let (imported, _) = terminal_association_fixture(false);
        let expected = imported.report.clone();
        let authoring = b"# original comments and spacing\nschema: aiperf.eval/2\n".to_vec();
        let files = TerminalInputFiles::new(authoring.clone(), None, None)
            .with_source(&imported)
            .unwrap();
        drop(imported);
        let root = tempfile::tempdir().unwrap();
        let owner = owner(root.path(), Some(&files));
        files.publish(&owner).unwrap();
        drop(files);
        assert_eq!(
            std::fs::read(root.path().join(CONFIG_FILE)).unwrap(),
            authoring
        );
        assert!(!root.path().join(LOCK_FILE).exists());
        std::fs::write(root.path().join(LOCK_FILE), b"unrecorded foreign bytes").unwrap();
        let plan = owner.plan_bytes().unwrap();
        let restored = read_terminal_retained_context(
            owner.directory().unwrap(),
            &plan,
            crate::model::wire::import::HarborDatasetSourceLimits {
                bytes: u64::MAX,
                entries: usize::MAX,
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(restored.source.unwrap().report, expected);
        assert!(restored.dataset_files.is_none());
        let manifest = read_terminal_input_archive(owner.directory().unwrap(), &plan)
            .unwrap()
            .unwrap();
        assert!(manifest.inputs.dataset_lock_json.is_none());
        let mut encoded = serde_json::to_value(manifest.inputs).unwrap();
        assert!(encoded["dataset_lock_json"].is_null());
        encoded.as_object_mut().unwrap().remove("dataset_lock_json");
        assert!(serde_json::from_value::<TerminalInputIdentity>(encoded).is_err());
    }

    #[test]
    fn absent_dataset_lock_cannot_supply_shared_context_or_a_locked_plan() {
        let files = TerminalInputFiles::new(b"original authoring".to_vec(), None, None);
        assert!(
            files
                .with_dataset_files(&std::collections::BTreeMap::new())
                .is_err()
        );
        let files = TerminalInputFiles::new(b"original authoring".to_vec(), None, None);
        let mut inputs = plan_inputs(Some(files.identity().clone()));
        inputs.source.lock_sha256 = "a".repeat(64);
        let root = tempfile::tempdir().unwrap();
        write_terminal_plan(root.path(), inputs).unwrap();
        let owner = DirectRunOwner::acquire(root.path()).unwrap();
        assert_eq!(
            files.publish(&owner).unwrap_err().to_string(),
            "required original dataset lock is unrecorded"
        );
        assert!(!root.path().join(CONFIG_FILE).exists());
        assert!(!root.path().join(TERMINAL_INPUT_MANIFEST_FILE).exists());
    }

    #[test]
    fn correlated_archives_cannot_omit_a_required_original_lock() {
        for has_shared_context in [false, true] {
            let files = TerminalInputFiles::new(b"original authoring".to_vec(), None, None);
            let mut identity = files.identity().clone();
            if has_shared_context {
                identity.dataset_context =
                    Some(InputArtifactIdentity::from_bytes(b"opaque shared context"));
            }
            let mut inputs = plan_inputs(Some(identity.clone()));
            if !has_shared_context {
                inputs.source.lock_sha256 = "a".repeat(64);
            }
            let root = tempfile::tempdir().unwrap();
            write_terminal_plan(root.path(), inputs).unwrap();
            let owner = DirectRunOwner::acquire(root.path()).unwrap();
            let association = b"original protected association bytes";
            owner
                .persist_terminal_association_bytes(association)
                .unwrap();
            let plan = owner.plan_bytes().unwrap();
            std::fs::write(root.path().join(CONFIG_FILE), b"original authoring").unwrap();
            if has_shared_context {
                std::fs::write(
                    root.path().join("dataset-context.tar"),
                    b"opaque shared context",
                )
                .unwrap();
            }
            let manifest = TerminalInputManifest {
                schema: TERMINAL_INPUT_SCHEMA.into(),
                plan_digest: ArtifactDigest::from_bytes(&plan),
                association_digest: ArtifactDigest::from_bytes(association),
                inputs: identity,
            };
            std::fs::write(
                root.path().join(TERMINAL_INPUT_MANIFEST_FILE),
                serde_json::to_vec(&manifest).unwrap(),
            )
            .unwrap();
            assert_eq!(
                read_terminal_input_archive(owner.directory().unwrap(), &plan)
                    .unwrap_err()
                    .to_string(),
                "required original dataset lock is unrecorded"
            );
        }
    }

    #[test]
    fn recorded_dataset_lock_keeps_original_identity_wire_shape() {
        let files = files(false);
        let identity = files.identity();
        #[derive(Serialize)]
        struct OriginalIdentity<'a> {
            config_yaml: &'a InputArtifactIdentity,
            dataset_lock_json: &'a InputArtifactIdentity,
            reference_eligibility_json: Option<&'a InputArtifactIdentity>,
        }
        let original = OriginalIdentity {
            config_yaml: &identity.config_yaml,
            dataset_lock_json: identity.dataset_lock_json.as_ref().unwrap(),
            reference_eligibility_json: None,
        };
        assert_eq!(
            serde_json::to_vec(identity).unwrap(),
            serde_json::to_vec(&original).unwrap()
        );
    }

    #[test]
    fn original_input_archive_round_trips_and_cannot_be_republished() {
        for reference in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let files = files(reference);
            let owner = owner(root.path(), Some(&files));
            files.publish(&owner).unwrap();
            let bytes = owner.plan_bytes().unwrap();
            let manifest = read_terminal_input_archive(owner.directory().unwrap(), &bytes)
                .unwrap()
                .unwrap();
            assert_eq!(manifest.inputs, *files.identity());
            assert_eq!(
                std::fs::read(root.path().join(CONFIG_FILE)).unwrap(),
                files.config_yaml
            );
            assert_eq!(
                std::fs::read(root.path().join(LOCK_FILE))
                    .unwrap()
                    .as_slice(),
                files.dataset_lock_json.as_deref().unwrap()
            );
            assert!(!root.path().join("eligibility.json").exists());
            assert!(files.publish(&owner).is_err());
            assert!(
                read_terminal_input_archive(owner.directory().unwrap(), &bytes)
                    .unwrap()
                    .is_some()
            );
        }
    }
    #[test]
    fn required_inputs_refuse_absent_partial_changed_and_ambiguous_bytes() {
        for mutation in 0..7 {
            let root = tempfile::tempdir().unwrap();
            let files = files(true);
            let owner = owner(root.path(), Some(&files));
            let plan = owner.plan_bytes().unwrap();
            assert!(read_terminal_input_archive(owner.directory().unwrap(), &plan).is_err());
            files.publish(&owner).unwrap();
            match mutation {
                0 => std::fs::remove_file(root.path().join(CONFIG_FILE)).unwrap(),
                1 => std::fs::write(root.path().join(LOCK_FILE), b"changed").unwrap(),
                2 => std::fs::write(root.path().join(REFERENCE_ELIGIBILITY_FILE), b"changed")
                    .unwrap(),
                3 => std::fs::write(
                    root.path()
                        .join(crate::runs::run_plan::ownership::TERMINAL_ASSOCIATION_FILE),
                    b"changed",
                )
                .unwrap(),
                4 => {
                    let path = root.path().join(TERMINAL_INPUT_MANIFEST_FILE);
                    let bytes = std::fs::read_to_string(&path).unwrap();
                    std::fs::write(path, bytes.replacen('{', "{\"schema\":\"duplicate\",", 1))
                        .unwrap();
                }
                5 => {
                    let path = root.path().join(TERMINAL_INPUT_MANIFEST_FILE);
                    let mut manifest: TerminalInputManifest =
                        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
                    manifest.inputs.reference_eligibility_json = None;
                    std::fs::write(path, serde_json::to_vec(&manifest).unwrap()).unwrap();
                }
                6 => {
                    let path = root.path().join(TERMINAL_INPUT_MANIFEST_FILE);
                    let mut manifest: TerminalInputManifest =
                        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
                    manifest.inputs.dataset_lock_json.as_mut().unwrap().bytes = u64::MAX;
                    std::fs::write(path, serde_json::to_vec(&manifest).unwrap()).unwrap();
                }
                _ => unreachable!(),
            }
            assert!(
                read_terminal_input_archive(owner.directory().unwrap(), &plan).is_err(),
                "mutation {mutation}"
            );
        }
    }
    #[test]
    fn publication_uses_held_root_and_refuses_symlinks_without_overwriting() {
        {
            let parent = tempfile::tempdir().unwrap();
            let root = parent.path().join("original");
            std::fs::create_dir(&root).unwrap();
            let files = files(false);
            let owner = owner(&root, Some(&files));
            let moved = parent.path().join("moved");
            std::fs::rename(&root, &moved).unwrap();
            std::fs::create_dir(&root).unwrap();
            files.publish(&owner).unwrap();
            assert!(!root.join(TERMINAL_INPUT_MANIFEST_FILE).exists());
            assert!(moved.join(TERMINAL_INPUT_MANIFEST_FILE).is_file());
            assert!(
                read_terminal_input_archive(
                    owner.directory().unwrap(),
                    &owner.plan_bytes().unwrap()
                )
                .unwrap()
                .is_some()
            );
        }
        let root = tempfile::tempdir().unwrap();
        let other = files(true);
        let owner = owner(root.path(), Some(&other));
        let canary = root.path().join("canary");
        std::fs::write(&canary, b"untouched").unwrap();
        std::os::unix::fs::symlink(&canary, root.path().join(CONFIG_FILE)).unwrap();
        assert!(other.publish(&owner).is_err());
        assert_eq!(std::fs::read(canary).unwrap(), b"untouched");
        assert!(!root.path().join(TERMINAL_INPUT_MANIFEST_FILE).exists());
    }
    #[test]
    fn partial_payload_publication_never_creates_a_completion_marker() {
        let root = tempfile::tempdir().unwrap();
        let files = files(true);
        let owner = owner(root.path(), Some(&files));
        std::fs::write(root.path().join(LOCK_FILE), b"existing lock canary").unwrap();
        assert!(files.publish(&owner).is_err());
        assert_eq!(
            std::fs::read(root.path().join(LOCK_FILE)).unwrap(),
            b"existing lock canary"
        );
        assert!(root.path().join(CONFIG_FILE).is_file());
        assert!(!root.path().join(TERMINAL_INPUT_MANIFEST_FILE).exists());
        assert!(
            read_terminal_input_archive(owner.directory().unwrap(), &owner.plan_bytes().unwrap())
                .is_err()
        );
    }

    #[test]
    fn plan_absence_is_not_backfilled_from_unrelated_files() {
        let root = tempfile::tempdir().unwrap();
        let owner = owner(root.path(), None);
        assert!(
            read_terminal_input_archive(owner.directory().unwrap(), &owner.plan_bytes().unwrap())
                .unwrap()
                .is_none()
        );
        std::fs::write(
            root.path().join(TERMINAL_INPUT_MANIFEST_FILE),
            b"unreferenced",
        )
        .unwrap();
        assert!(
            read_terminal_input_archive(owner.directory().unwrap(), &owner.plan_bytes().unwrap())
                .is_err()
        );
        assert!(files(false).publish(&owner).is_err());
    }
}
