// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Exclusive direct-run ownership and protected cleanup configuration binding.

use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

use crate::capture::run_config::EvalRunConfig;
use aiperf_core::digest::artifact_digest::ArtifactDigest;
#[cfg(not(unix))]
use aiperf_core::fsio::artifact_file::open_no_follow;
#[cfg(not(unix))]
use aiperf_core::fsio::artifact_file::write_create_new;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub(crate) const MAX_PLAN_BYTES: u64 = 64 * 1024 * 1024;
const MAX_BINDING_BYTES: u64 = 16 * 1024;
const BINDING_FILE: &str = "task-cleanup-binding.json";
#[cfg(unix)]
pub(crate) const TERMINAL_ASSOCIATION_FILE: &str = "terminal-association.json";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CleanupBinding {
    schema: String,
    config_digest: String,
    plan_digest: String,
}

/// Exclusive ownership of a direct run's protected plan, held through cleanup
/// and capture finalization. Kernel release on process exit permits crash cleanup.
pub struct DirectRunOwner {
    plan: File,
    #[cfg(unix)]
    directory: File,
    root: PathBuf,
}

impl DirectRunOwner {
    /// Acquire an existing plan without following a file symlink or creating output.
    pub fn acquire(root: &Path) -> Result<Self> {
        let root = std::path::absolute(root)?;
        #[cfg(unix)]
        let directory = aiperf_core::fsio::artifact_file::open_run_directory(&root)?;
        // A directory that is not an eval run is the common operator mistake
        // (a typo, or a dataset directory); the bare `io::Error` names no
        // path, so every caller's diagnostic would read "No such file or
        // directory" with nothing to act on.
        #[cfg(unix)]
        let plan = aiperf_core::fsio::artifact_file::open_regular_file_at(&directory, "plan.json")
            .with_context(|| format!("unable to open {}/plan.json", root.display()))?;
        #[cfg(not(unix))]
        let plan = open_no_follow(&root.join("plan.json"))
            .with_context(|| format!("unable to open {}/plan.json", root.display()))?;
        plan.try_lock()
            .context("another process owns this eval output, or its plan cannot be locked")?;
        Ok(Self {
            plan,
            #[cfg(unix)]
            directory,
            root,
        })
    }

    /// Write config/plan digests before external task custody can be created.
    /// This stores no resolved credential values and never changes plan semantics.
    pub fn bind_cleanup(&self, config: &EvalRunConfig) -> Result<()> {
        let binding = CleanupBinding {
            schema: "aiperf.eval.direct-task-cleanup/1".into(),
            config_digest: digest(&serde_json::to_vec(config)?),
            plan_digest: digest(&self.plan_bytes()?),
        };
        self.write_owned_file(BINDING_FILE, &serde_json::to_vec(&binding)?)
    }

    /// Require the original normalized config and exact protected direct plan.
    /// A missing binding is a refusal, not reconstructed cleanup authority.
    pub fn validate_cleanup(&self, config: &EvalRunConfig) -> Result<()> {
        let bytes = bounded(
            self.open_owned_file(BINDING_FILE)
                .context("reading original task-cleanup-binding.json")?,
            MAX_BINDING_BYTES,
        )?;
        let binding: CleanupBinding =
            serde_json::from_slice(&bytes).context("invalid direct-task cleanup binding")?;
        let plan = self.plan_bytes()?;
        let document: serde_json::Value = serde_json::from_slice(&plan)?;
        if binding.schema != "aiperf.eval.direct-task-cleanup/1"
            || binding.config_digest != digest(&serde_json::to_vec(config)?)
            || binding.plan_digest != digest(&plan)
            || document.get("kind").is_some()
            || document["schema"] != "aiperf.eval/2"
            || document["runtime"]["backend"] != "kubernetes"
        {
            bail!(
                "cleanup requires the original config and unchanged protected direct Kubernetes plan"
            );
        }
        Ok(())
    }

    /// Writes one already validated product envelope while retaining exclusive plan ownership.
    /// This byte-storage operation grants no semantic, preparation or execution authority.
    pub fn persist_terminal_association_bytes(&self, bytes: &[u8]) -> Result<()> {
        self.persist_terminal_association_with(bytes, |directory| directory.sync_all())
    }

    fn persist_terminal_association_with(
        &self,
        bytes: &[u8],
        sync_parent: impl FnOnce(&File) -> std::io::Result<()>,
    ) -> Result<()> {
        if bytes.len() as u64 > MAX_PLAN_BYTES {
            bail!("terminal association exceeds its bound");
        }
        #[cfg(not(unix))]
        {
            let _ = sync_parent;
            bail!("descriptor-relative terminal association custody is unavailable");
        }
        #[cfg(unix)]
        {
            self.write_owned_file(TERMINAL_ASSOCIATION_FILE, bytes)
                .context("persisting terminal run association")?;
            sync_parent(&self.directory).context("syncing terminal association directory")?;
            Ok(())
        }
    }

    /// Reads original protected bytes without recreating preparation or repairing publication.
    /// The product owner must strictly decode and validate every retained identity.
    pub fn read_terminal_association_bytes(&self) -> Result<Vec<u8>> {
        #[cfg(not(unix))]
        {
            bail!("descriptor-relative terminal association custody is unavailable");
        }
        #[cfg(unix)]
        {
            bounded(
                self.open_owned_file(TERMINAL_ASSOCIATION_FILE)
                    .context("reading original terminal association")?,
                MAX_PLAN_BYTES,
            )
        }
    }

    fn open_owned_file(&self, name: &str) -> Result<File> {
        #[cfg(unix)]
        {
            aiperf_core::fsio::artifact_file::open_regular_file_at(&self.directory, name)
        }
        #[cfg(not(unix))]
        {
            Ok(open_no_follow(&self.root.join(name))?)
        }
    }
    fn write_owned_file(&self, name: &str, bytes: &[u8]) -> Result<()> {
        #[cfg(unix)]
        {
            aiperf_core::fsio::artifact_file::write_create_new_at(&self.directory, name, bytes)
        }
        #[cfg(not(unix))]
        {
            write_create_new(&self.root.join(name), bytes)
        }
    }

    /// Reads bounded bytes from the originally locked plan descriptor, never a reopened pathname.
    /// Callers must validate their own schema and semantics before using these bytes.
    pub fn plan_bytes(&self) -> Result<Vec<u8>> {
        let mut file = self.plan.try_clone()?;
        file.seek(SeekFrom::Start(0))?;
        bounded(file, MAX_PLAN_BYTES)
    }
    /// Creates a new trial under held run custody, never a reopened output pathname.
    /// Existing safe parent directories may be reused; the final trial is exclusive.
    pub fn create_trial_directory(
        &self,
        key: &crate::model::wire::trial::identity::TrialKey,
    ) -> Result<File> {
        key.repetition.validate().map_err(anyhow::Error::msg)?;
        let relative =
            crate::model::wire::trial::identity::RunRelativePath::new(key.directory().as_str())?;
        #[cfg(not(unix))]
        {
            let _ = relative;
            bail!("descriptor-relative trial custody is unavailable");
        }
        #[cfg(unix)]
        {
            use aiperf_core::fsio::artifact_file::create_private_directory_at;
            use aiperf_core::fsio::artifact_file::open_directory_at;
            let mut directory = self.directory.try_clone()?;
            let mut segments = relative.as_str().split('/').peekable();
            while let Some(segment) = segments.next() {
                directory =
                    match create_private_directory_at(&directory, segment) {
                        Ok(child) => child,
                        Err(error)
                            if segments.peek().is_some()
                                && error.downcast_ref::<std::io::Error>().is_some_and(
                                    |source| source.kind() == std::io::ErrorKind::AlreadyExists,
                                ) =>
                        {
                            open_directory_at(&directory, segment)?
                        }
                        Err(error) => return Err(error),
                    };
            }
            Ok(directory)
        }
    }
    /// Opens an existing trial under held run custody without creating or repairing any entry.
    pub fn open_trial_directory(
        &self,
        key: &crate::model::wire::trial::identity::TrialKey,
    ) -> Result<File> {
        key.repetition.validate().map_err(anyhow::Error::msg)?;
        let relative =
            crate::model::wire::trial::identity::RunRelativePath::new(key.directory().as_str())?;
        #[cfg(not(unix))]
        {
            let _ = relative;
            bail!("descriptor-relative trial custody is unavailable");
        }
        #[cfg(unix)]
        {
            use aiperf_core::fsio::artifact_file::open_directory_at;
            let mut directory = self.directory.try_clone()?;
            for segment in relative.as_str().split('/') {
                directory = open_directory_at(&directory, segment)?;
            }
            Ok(directory)
        }
    }

    /// Original absolute descriptive/recovery label, not authority to reopen this run.
    pub fn root_label(&self) -> &Path {
        &self.root
    }

    /// Borrows the originally acquired run directory while retaining plan-lock custody.
    pub fn directory(&self) -> Result<&File> {
        #[cfg(unix)]
        {
            Ok(&self.directory)
        }
        #[cfg(not(unix))]
        {
            bail!("descriptor-relative run custody is unavailable")
        }
    }
}

impl Drop for DirectRunOwner {
    fn drop(&mut self) {
        // Explicit unlock also releases descriptions inherited across fork.
        let _ = self.plan.unlock();
    }
}

fn bounded(file: File, max: u64) -> Result<Vec<u8>> {
    if !file.metadata()?.is_file() {
        bail!("cleanup input must be a regular file");
    }
    let mut bytes = Vec::new();
    file.take(max + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > max {
        bail!("cleanup input exceeds its bound");
    }
    Ok(bytes)
}

fn digest(bytes: &[u8]) -> String {
    ArtifactDigest::from_bytes(bytes).as_str().to_owned()
}

#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod tests {
    use super::*;

    /// A directory that holds no plan is the common "wrong directory" mistake.
    /// The diagnostic must name the file that is missing; a bare
    /// `No such file or directory (os error 2)` gives the operator nothing.
    #[test]
    fn acquire_names_the_missing_plan_file() {
        let root = tempfile::tempdir().unwrap();
        let error = DirectRunOwner::acquire(root.path())
            .err()
            .expect("a plan-less directory is not an eval run");
        let message = format!("{error:#}");
        assert!(
            message.contains("plan.json"),
            "diagnostic must name the missing plan file: {message}"
        );
        assert!(
            message.contains(&root.path().display().to_string()),
            "diagnostic must name the run directory: {message}"
        );
    }

    fn fixture() -> (tempfile::TempDir, DirectRunOwner) {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("plan.json");
        let plan = serde_json::json!({"schema":"aiperf.eval/2", "dataset":{"kind":"local"}, "runtime":{"backend":"kubernetes"}});
        aiperf_core::fsio::artifact_file::write_create_new(
            &path,
            &serde_json::to_vec(&plan).unwrap(),
        )
        .unwrap();
        let owner = DirectRunOwner::acquire(root.path()).unwrap();
        (root, owner)
    }
    #[test]
    fn terminal_association_bytes_are_private_create_new_and_owner_bound() {
        use std::os::unix::fs::PermissionsExt;
        let (root, owner) = fixture();
        let bytes = br#"{"core":"original"}"#;
        owner.persist_terminal_association_bytes(bytes).unwrap();
        assert_eq!(owner.read_terminal_association_bytes().unwrap(), bytes);
        let path = root.path().join(TERMINAL_ASSOCIATION_FILE);
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert!(
            owner
                .persist_terminal_association_bytes(b"replacement")
                .is_err()
        );
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        assert!(DirectRunOwner::acquire(root.path()).is_err());
    }

    #[test]
    fn terminal_association_directory_replacement_before_create_stays_with_locked_plan() {
        use std::os::unix::fs::PermissionsExt;
        let (root, owner) = fixture();
        let original_label = owner.root_label().to_owned();
        let relocation = tempfile::tempdir().unwrap();
        let held = relocation.path().join("held-run");
        let plan = std::fs::read(root.path().join("plan.json")).unwrap();
        std::fs::rename(root.path(), &held).unwrap();
        std::fs::create_dir(root.path()).unwrap();
        std::fs::write(root.path().join("plan.json"), plan).unwrap();
        assert_eq!(owner.root_label(), original_label.as_path());
        aiperf_core::fsio::artifact_file::write_create_new_at(
            owner.directory().unwrap(),
            "owned-extra",
            b"retained",
        )
        .unwrap();
        assert_eq!(
            std::fs::read(held.join("owned-extra")).unwrap(),
            b"retained"
        );
        assert!(!root.path().join("owned-extra").exists());
        let bytes = br#"{"core":"original"}"#;
        owner.persist_terminal_association_bytes(bytes).unwrap();
        assert_eq!(owner.read_terminal_association_bytes().unwrap(), bytes);
        let path = held.join(TERMINAL_ASSOCIATION_FILE);
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert!(
            owner
                .persist_terminal_association_bytes(b"replacement")
                .is_err()
        );
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        assert!(!root.path().join(TERMINAL_ASSOCIATION_FILE).exists());
        assert!(
            DirectRunOwner::acquire(root.path()).is_ok(),
            "replacement plan is an independent run"
        );
    }

    #[test]
    fn terminal_association_directory_replacement_before_read_keeps_original_bytes() {
        use std::os::unix::fs::PermissionsExt;
        let (root, owner) = fixture();
        let bytes = br#"{"core":"original"}"#;
        owner.persist_terminal_association_bytes(bytes).unwrap();
        let relocation = tempfile::tempdir().unwrap();
        let held = relocation.path().join("held-run");
        let plan = std::fs::read(root.path().join("plan.json")).unwrap();
        std::fs::rename(root.path(), &held).unwrap();
        std::fs::create_dir(root.path()).unwrap();
        std::fs::write(root.path().join("plan.json"), plan).unwrap();
        std::fs::write(
            root.path().join(TERMINAL_ASSOCIATION_FILE),
            b"foreign association",
        )
        .unwrap();
        assert_eq!(owner.read_terminal_association_bytes().unwrap(), bytes);
        let path = held.join(TERMINAL_ASSOCIATION_FILE);
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert!(
            owner
                .persist_terminal_association_bytes(b"replacement")
                .is_err()
        );
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        assert!(
            DirectRunOwner::acquire(root.path()).is_ok(),
            "replacement plan is an independent run"
        );
    }
    #[test]
    fn terminal_association_sync_failure_returns_no_success_or_repair() {
        let (_root, owner) = fixture();
        let bytes = b"original complete bytes";
        let failure = owner.persist_terminal_association_with(bytes, |directory| {
            assert!(directory.metadata().unwrap().is_dir());
            assert_eq!(owner.read_terminal_association_bytes().unwrap(), bytes);
            Err(std::io::Error::other("injected parent sync failure"))
        });
        assert!(failure.is_err());
        assert_eq!(owner.read_terminal_association_bytes().unwrap(), bytes);
        assert!(
            owner.persist_terminal_association_bytes(bytes).is_err(),
            "incomplete publication cannot be silently retried"
        );
    }
    #[test]
    fn terminal_association_refuses_links_special_files_and_oversize_before_creation() {
        use std::os::unix::fs::symlink;
        let (root, owner) = fixture();
        let path = root.path().join(TERMINAL_ASSOCIATION_FILE);
        let oversize = vec![0; MAX_PLAN_BYTES as usize + 1];
        assert!(owner.persist_terminal_association_bytes(&oversize).is_err());
        assert!(!path.exists());
        drop(oversize);
        let target = root.path().join("foreign");
        std::fs::write(&target, b"untouched").unwrap();
        symlink(&target, &path).unwrap();
        assert!(
            owner
                .persist_terminal_association_bytes(b"replacement")
                .is_err()
        );
        assert!(owner.read_terminal_association_bytes().is_err());
        assert_eq!(std::fs::read(&target).unwrap(), b"untouched");
        let (root, owner) = fixture();
        std::fs::create_dir(root.path().join(TERMINAL_ASSOCIATION_FILE)).unwrap();
        assert!(owner.read_terminal_association_bytes().is_err());
        assert!(
            owner
                .persist_terminal_association_bytes(b"replacement")
                .is_err()
        );
        let (root, owner) = fixture();
        let _socket =
            std::os::unix::net::UnixListener::bind(root.path().join(TERMINAL_ASSOCIATION_FILE))
                .unwrap();
        assert!(owner.read_terminal_association_bytes().is_err());
        assert!(
            owner
                .persist_terminal_association_bytes(b"replacement")
                .is_err()
        );
        let (root, owner) = fixture();
        let alias = root.path().join("alias");
        symlink(root.path(), &alias).unwrap();
        drop(owner);
        let alias_owner = DirectRunOwner::acquire(&alias).unwrap();
        assert_eq!(
            alias_owner.root_label(),
            std::path::absolute(&alias).unwrap().as_path()
        );
        assert!(
            alias_owner
                .directory()
                .unwrap()
                .metadata()
                .unwrap()
                .is_dir()
        );
        alias_owner
            .persist_terminal_association_bytes(b"alias-owned")
            .unwrap();
        assert_eq!(
            std::fs::read(root.path().join(TERMINAL_ASSOCIATION_FILE)).unwrap(),
            b"alias-owned"
        );
    }
    #[test]
    fn trial_directory_creation_stays_with_held_root_and_refuses_reuse() {
        use std::os::unix::fs::PermissionsExt;
        let (root, owner) = fixture();
        let relocation = tempfile::tempdir().unwrap();
        let held = relocation.path().join("held-run");
        let plan = std::fs::read(root.path().join("plan.json")).unwrap();
        std::fs::rename(root.path(), &held).unwrap();
        std::fs::create_dir(root.path()).unwrap();
        std::fs::write(root.path().join("plan.json"), plan).unwrap();
        let key: crate::model::wire::trial::identity::TrialKey = serde_json::from_value(serde_json::json!({
            "repetition": {"endpoint_profile_id":"terminal", "task_id":"task-digest", "repetition_index":0}, "trial_index":0
        })).unwrap();
        let trial = owner.create_trial_directory(&key).unwrap();
        assert!(trial.metadata().unwrap().is_dir());
        assert_eq!(
            trial.metadata().unwrap().permissions().mode() & 0o777,
            0o700
        );
        aiperf_core::fsio::artifact_file::write_create_new_at(&trial, "proof.json", b"original")
            .unwrap();
        assert_eq!(
            std::fs::read(held.join(key.directory().as_str()).join("proof.json")).unwrap(),
            b"original"
        );
        assert!(!root.path().join("trials").exists());
        assert!(owner.create_trial_directory(&key).is_err());
        let mut sibling = key.clone();
        sibling.trial_index = 1;
        assert!(
            owner
                .create_trial_directory(&sibling)
                .unwrap()
                .metadata()
                .unwrap()
                .is_dir()
        );
    }

    #[test]
    fn trial_directory_creation_refuses_unsafe_keys_and_linked_parents() {
        let (root, owner) = fixture();
        let mut key: crate::model::wire::trial::identity::TrialKey = serde_json::from_value(serde_json::json!({
            "repetition": {"endpoint_profile_id":"terminal", "task_id":"task-digest", "repetition_index":0}, "trial_index":0
        })).unwrap();
        for task_id in ["../escape", "x/rep-0/trial-0"] {
            key.repetition.task_id = task_id.into();
            assert!(owner.create_trial_directory(&key).is_err());
            assert!(!root.path().join("trials").exists());
        }
        key.repetition.task_id = "task-digest".into();
        for profile in ["../escape", "nested/profile"] {
            key.repetition.endpoint_profile_id = profile.into();
            assert!(owner.create_trial_directory(&key).is_err());
            assert!(!root.path().join("trials").exists());
        }
        key.repetition.endpoint_profile_id = "terminal".into();
        key.repetition.task_id = "../escape".into();
        assert!(owner.create_trial_directory(&key).is_err());
        assert!(!root.path().join("trials").exists());
        key.repetition.task_id = "task-digest".into();
        let foreign = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(foreign.path(), root.path().join("trials")).unwrap();
        assert!(owner.create_trial_directory(&key).is_err());
        assert_eq!(std::fs::read_dir(foreign.path()).unwrap().count(), 0);
        let directory = aiperf_core::fsio::artifact_file::open_run_directory(root.path()).unwrap();
        for invalid in ["", ".", "..", "a/b", "a\0b"] {
            assert!(
                aiperf_core::fsio::artifact_file::create_private_directory_at(&directory, invalid)
                    .is_err()
            );
            assert!(
                aiperf_core::fsio::artifact_file::open_directory_at(&directory, invalid).is_err()
            );
        }
    }
}
