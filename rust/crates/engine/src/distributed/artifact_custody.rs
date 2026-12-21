// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pre-terminal artifact candidates. A whole generation, never a union of files,
//! is published at the controller's established worker-group landing path.

use std::collections::{BTreeSet, HashMap};
use std::io;
use std::path::PathBuf;
use std::sync::Arc;

use parking_lot::Mutex;

#[derive(Default)]
struct Publication {
    archived_path: Option<PathBuf>,
    /// An accepted terminal's exact generation object, not merely its stable
    /// pathname or admission digest. Weak custody avoids a publication cycle.
    terminal_owner: Option<std::sync::Weak<ArtifactGeneration>>,
}

/// Run-owned publication slots; superseded generations remain private evidence
/// until the existing run scratch owner removes them. No accepted data is erased.
pub(crate) struct ArtifactCustody {
    root: PathBuf,
    publications: Mutex<HashMap<u32, Arc<Mutex<Publication>>>>,
}

impl ArtifactCustody {
    pub(crate) fn new(root: PathBuf) -> Self {
        Self {
            root,
            publications: Mutex::new(HashMap::new()),
        }
    }

    /// Namespace the already authenticated admission binding without minting
    /// another identity. Callers retain this candidate for exact admission retries.
    pub(crate) fn candidate(&self, group: u32, identity: [u8; 32]) -> Arc<ArtifactGeneration> {
        let publication = self.publications.lock().entry(group).or_default().clone();
        let mut hash = blake3::Hasher::new();
        hash.update(b"aiperf.artifact.generation.v1");
        hash.update(&group.to_le_bytes());
        hash.update(&identity);
        let id = hash.finalize();
        Arc::new(ArtifactGeneration {
            id: *id.as_bytes(),
            path: self
                .root
                .join(".artifact-generations")
                .join(id.to_hex().as_str()),
            published_path: self.root.join(format!("worker-group-{group}")),
            publication,
            state: Mutex::new(GenerationState::default()),
            revoked: tokio::sync::watch::Sender::new(false),
        })
    }
}

#[derive(Default)]
struct GenerationState {
    revoked: bool,
    done: bool,
    terminal_pinned: bool,
    writing: BTreeSet<String>,
    committed: BTreeSet<String>,
}

/// One admitted incarnation's candidate and completion marker. The state lock
/// linearizes replacement, final file rename and DONE; it never crosses await.
pub(crate) struct ArtifactGeneration {
    pub(crate) id: [u8; 32],
    pub(crate) path: PathBuf,
    published_path: PathBuf,
    publication: Arc<Mutex<Publication>>,
    state: Mutex<GenerationState>,
    revoked: tokio::sync::watch::Sender<bool>,
}

fn refused() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "artifact generation is no longer writable",
    )
}

impl ArtifactGeneration {
    pub(crate) fn revoke(&self) -> io::Result<()> {
        let mut state = self.state.lock();
        if state.terminal_pinned {
            return Err(refused());
        }
        state.revoked = true;
        self.revoked.send_replace(true);
        Ok(())
    }

    /// Pin the exact drained artifact population selected by an accepted
    /// terminal. The admitted-session registry owns the outer seal/replacement
    /// lock; this inner operation never calls upward or crosses an await.
    pub(crate) fn pin_terminal(self: &Arc<Self>, required: &[String]) -> io::Result<()> {
        let mut state = self.state.lock();
        if state.revoked
            || !state.done
            || !state.writing.is_empty()
            || required
                .iter()
                .any(|relative| !state.committed.contains(relative))
        {
            return Err(refused());
        }
        let mut publication = self.publication.lock();
        let owner = Arc::downgrade(self);
        if publication
            .terminal_owner
            .as_ref()
            .is_some_and(|sealed| !sealed.ptr_eq(&owner))
        {
            return Err(refused());
        }
        publication.terminal_owner = Some(owner);
        state.terminal_pinned = true;
        Ok(())
    }

    pub(crate) async fn cancelled(&self) {
        let mut revoked = self.revoked.subscribe();
        while !*revoked.borrow_and_update() {
            if revoked.changed().await.is_err() {
                return;
            }
        }
    }

    pub(crate) fn current<T>(&self, action: impl FnOnce() -> T) -> io::Result<T> {
        let state = self.state.lock();
        if state.revoked {
            return Err(refused());
        }
        Ok(action())
    }

    /// Whether this exact generation, rather than an earlier group receipt,
    /// has published its sealed files and has not been superseded.
    pub(crate) fn is_complete(&self) -> bool {
        let state = self.state.lock();
        state.done && !state.revoked
    }

    pub(crate) fn begin(self: &Arc<Self>, relative: &str) -> io::Result<ArtifactWrite> {
        let mut state = self.state.lock();
        if state.revoked || state.done || !state.writing.insert(relative.to_owned()) {
            return Err(refused());
        }
        Ok(ArtifactWrite {
            generation: self.clone(),
            relative: relative.to_owned(),
        })
    }

    /// Seal only a drained generation. Rename the entire candidate into place,
    /// archiving the previously selected set instead of inheriting its optional files.
    /// Repeated DONE is idempotent; uploads after DONE cannot mutate its receipt.
    pub(crate) fn finish(self: &Arc<Self>, notify: impl FnOnce()) -> io::Result<()> {
        let mut state = self.state.lock();
        if state.revoked || !state.writing.is_empty() {
            return Err(refused());
        }
        let mut publication = self.publication.lock();
        if publication
            .terminal_owner
            .as_ref()
            .is_some_and(|sealed| !sealed.ptr_eq(&Arc::downgrade(self)))
        {
            return Err(refused());
        }
        if !state.done {
            std::fs::create_dir_all(&self.path)?;
            if let Some(archive) = &publication.archived_path {
                std::fs::rename(&self.published_path, archive)?;
            } else {
                match std::fs::symlink_metadata(&self.published_path) {
                    // The controller precreates empty worker-group directories.
                    // remove_dir is atomic and refuses any unowned contents;
                    // never traverse or adopt a symlink, even to an empty dir.
                    Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink() => {
                        std::fs::remove_dir(&self.published_path)?;
                    }
                    Ok(_) => {
                        return Err(io::Error::new(
                            io::ErrorKind::AlreadyExists,
                            "artifact landing path is not generation-owned",
                        ));
                    }
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                    Err(error) => return Err(error),
                }
            }
            if let Err(error) = std::fs::rename(&self.path, &self.published_path) {
                if let Some(archive) = &publication.archived_path {
                    std::fs::rename(archive, &self.published_path)?;
                }
                return Err(error);
            }
            publication.archived_path = Some(self.path.clone());
            state.done = true;
        }
        drop(publication);
        notify();
        Ok(())
    }
}

/// Transfer-lifetime custody, including blocking I/O that outlives cancellation.
/// Different generations never share a final or staging path; same-generation
/// concurrent writers of one relative path are refused, not allowed to race.
pub(crate) struct ArtifactWrite {
    generation: Arc<ArtifactGeneration>,
    relative: String,
}

impl ArtifactWrite {
    pub(crate) fn path(&self) -> PathBuf {
        self.generation.path.join(&self.relative)
    }

    pub(crate) fn current(&self) -> io::Result<()> {
        self.generation.current(|| ())
    }

    pub(crate) async fn cancelled(&self) {
        self.generation.cancelled().await;
    }

    pub(crate) fn commit(&self, action: impl FnOnce() -> io::Result<()>) -> io::Result<()> {
        let mut state = self.generation.state.lock();
        if state.revoked || state.done {
            return Err(refused());
        }
        action()?;
        state.committed.insert(self.relative.clone());
        Ok(())
    }
}

impl Drop for ArtifactWrite {
    fn drop(&mut self) {
        let path = self.path();
        let mut part = path.into_os_string();
        part.push(".part");
        // Remove staging before releasing this relative path for a valid retry.
        let _ = std::fs::remove_file(PathBuf::from(part));
        self.generation.state.lock().writing.remove(&self.relative);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributed::artifact_shipping::{commit_part_file, create_part_file};
    use std::io::Write as _;

    fn put(generation: &Arc<ArtifactGeneration>, rel: &str, bytes: &[u8]) {
        let write = generation.begin(rel).unwrap();
        let dest = write.path();
        let (mut file, part) = create_part_file(&dest).unwrap();
        file.write_all(bytes).unwrap();
        write
            .commit(|| commit_part_file(file, &part, &dest))
            .unwrap();
    }

    #[test]
    fn generation_names_derive_from_exact_admission_and_group_not_randomness() {
        let first_root = tempfile::tempdir().unwrap();
        let other_root = tempfile::tempdir().unwrap();
        let first = ArtifactCustody::new(first_root.path().to_path_buf()).candidate(0, [7; 32]);
        let retry = ArtifactCustody::new(other_root.path().to_path_buf()).candidate(0, [7; 32]);
        let fresh = ArtifactCustody::new(other_root.path().to_path_buf()).candidate(0, [8; 32]);
        let sibling = ArtifactCustody::new(other_root.path().to_path_buf()).candidate(1, [7; 32]);
        assert_eq!(first.id, retry.id);
        assert_eq!(first.path.file_name(), retry.path.file_name());
        assert_ne!(first.id, fresh.id);
        assert_ne!(first.id, sibling.id);
        let component = first.path.file_name().unwrap().to_str().unwrap();
        assert_eq!(component.len(), 64);
        assert!(component.bytes().all(|byte| byte.is_ascii_hexdigit()));
    }

    #[test]
    fn generation_publication_selects_one_manifest_and_preserves_predecessor_bytes() {
        let root = tempfile::tempdir().unwrap();
        let root_path = root.path().to_path_buf();
        let custody = ArtifactCustody::new(root_path.clone());
        let old = custody.candidate(0, [1; 32]);
        put(&old, "outputs.json", b"old optional");
        old.finish(|| ()).unwrap();
        old.revoke().unwrap();
        let new = custody.candidate(0, [2; 32]);
        put(&new, "records.jsonl", b"first try");
        put(&new, "records.jsonl", b"valid same-attempt retry");
        new.finish(|| ()).unwrap();
        new.finish(|| ()).unwrap();
        assert!(new.begin("records.jsonl").is_err());
        assert!(old.finish(|| panic!("revoked DONE cannot notify")).is_err());
        assert_eq!(
            std::fs::read(root_path.join("worker-group-0/records.jsonl")).unwrap(),
            b"valid same-attempt retry"
        );
        assert!(!root_path.join("worker-group-0/outputs.json").exists());
        assert_eq!(
            std::fs::read(old.path.join("outputs.json")).unwrap(),
            b"old optional"
        );
        assert_eq!(
            new.state.lock().committed,
            BTreeSet::from(["records.jsonl".to_owned()])
        );
        drop(root);
        assert!(
            !root_path.exists(),
            "normal scratch cleanup owns every generation"
        );
    }

    #[test]
    fn terminal_pin_requires_done_drain_and_exact_required_files() {
        let root = tempfile::tempdir().unwrap();
        let custody = ArtifactCustody::new(root.path().to_path_buf());
        let generation = custody.candidate(0, [1; 32]);
        let required = ["records.jsonl".to_owned()];
        assert!(generation.pin_terminal(&required).is_err());
        let pending = generation.begin("pending.jsonl").unwrap();
        assert!(generation.pin_terminal(&required).is_err());
        assert!(generation.finish(|| ()).is_err());
        drop(pending);
        put(&generation, "records.jsonl", b"accepted bytes\n");
        generation.finish(|| ()).unwrap();
        assert!(
            generation
                .pin_terminal(&["missing.jsonl".to_owned()])
                .is_err()
        );
        assert!(!generation.state.lock().terminal_pinned);
        generation.pin_terminal(&required).unwrap();
        generation.pin_terminal(&required).unwrap();
        assert!(generation.revoke().is_err());
        assert!(generation.is_complete());
        assert!(generation.begin("late.jsonl").is_err());
        generation.finish(|| ()).unwrap();
        assert_eq!(
            std::fs::read(root.path().join("worker-group-0/records.jsonl")).unwrap(),
            b"accepted bytes\n"
        );
    }

    #[test]
    fn terminal_pin_blocks_other_generation_publication_even_with_reused_digest() {
        let root = tempfile::tempdir().unwrap();
        let custody = ArtifactCustody::new(root.path().to_path_buf());
        let accepted = custody.candidate(0, [1; 32]);
        put(
            &accepted,
            "records.jsonl",
            b"immutable accepted population\n",
        );
        accepted.finish(|| ()).unwrap();
        accepted
            .pin_terminal(&["records.jsonl".to_owned()])
            .unwrap();
        for identity in [[2; 32], [1; 32]] {
            let candidate = custody.candidate(0, identity);
            put(
                &candidate,
                "records.jsonl",
                b"delayed or contradictory candidate\n",
            );
            assert!(
                candidate
                    .finish(|| panic!("another generation cannot become ready"))
                    .is_err()
            );
            assert_eq!(
                std::fs::read(root.path().join("worker-group-0/records.jsonl")).unwrap(),
                b"immutable accepted population\n"
            );
            assert!(accepted.is_complete());
        }
    }

    #[test]
    fn terminal_pin_and_revoke_linearize_to_one_owner() {
        for pin_first in [true, false] {
            let root = tempfile::tempdir().unwrap();
            let generation = ArtifactCustody::new(root.path().to_path_buf()).candidate(0, [1; 32]);
            put(&generation, "records.jsonl", b"candidate\n");
            generation.finish(|| ()).unwrap();
            if pin_first {
                generation.pin_terminal(&[]).unwrap();
                assert!(generation.revoke().is_err());
                assert!(generation.is_complete());
            } else {
                generation.revoke().unwrap();
                assert!(generation.pin_terminal(&[]).is_err());
                assert!(!generation.is_complete());
            }
        }
        for _ in 0..16 {
            let root = tempfile::tempdir().unwrap();
            let generation = ArtifactCustody::new(root.path().to_path_buf()).candidate(0, [1; 32]);
            put(&generation, "records.jsonl", b"candidate\n");
            generation.finish(|| ()).unwrap();
            let barrier = std::sync::Barrier::new(2);
            std::thread::scope(|scope| {
                let pin = scope.spawn(|| {
                    barrier.wait();
                    generation.pin_terminal(&[])
                });
                let revoke = scope.spawn(|| {
                    barrier.wait();
                    generation.revoke()
                });
                let pinned = pin.join().unwrap().is_ok();
                let revoked = revoke.join().unwrap().is_ok();
                assert_ne!(pinned, revoked);
                assert_eq!(generation.is_complete(), pinned);
            });
        }
    }

    #[test]
    fn controller_prepared_empty_landing_is_adopted_but_unowned_contents_are_not() {
        let root = tempfile::tempdir().unwrap();
        let landing = root.path().join("worker-group-0");
        std::fs::create_dir(&landing).unwrap();
        let custody = ArtifactCustody::new(root.path().to_path_buf());
        let generation = custody.candidate(0, [1; 32]);
        put(
            &generation,
            "records.jsonl",
            b"controller-prepared exact bytes",
        );
        generation.finish(|| ()).unwrap();
        assert_eq!(
            std::fs::read(landing.join("records.jsonl")).unwrap(),
            b"controller-prepared exact bytes"
        );
        let unowned = root.path().join("worker-group-1");
        std::fs::create_dir(&unowned).unwrap();
        std::fs::write(unowned.join("outputs.json"), b"unowned").unwrap();
        assert!(
            custody
                .candidate(1, [1; 32])
                .finish(|| panic!("unowned files cannot become ready"))
                .is_err()
        );
        assert_eq!(
            std::fs::read(unowned.join("outputs.json")).unwrap(),
            b"unowned"
        );
    }

    #[cfg(unix)]
    #[test]
    fn controller_landing_symlink_is_never_adopted() {
        let root = tempfile::tempdir().unwrap();
        let target = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(target.path(), root.path().join("worker-group-0")).unwrap();
        let generation = ArtifactCustody::new(root.path().to_path_buf()).candidate(0, [1; 32]);
        assert!(
            generation
                .finish(|| panic!("symlink cannot become ready"))
                .is_err()
        );
        assert!(target.path().is_dir());
    }

    #[test]
    fn cancelled_and_revoked_transfers_never_publish_or_retain_staging() {
        let root = tempfile::tempdir().unwrap();
        let custody = ArtifactCustody::new(root.path().to_path_buf());
        let generation = custody.candidate(0, [1; 32]);
        let write = generation.begin("records.jsonl").unwrap();
        assert!(generation.begin("records.jsonl").is_err());
        assert!(
            generation
                .finish(|| panic!("pending writer cannot certify DONE"))
                .is_err()
        );
        let (mut file, part) = create_part_file(&write.path()).unwrap();
        file.write_all(b"queued old bytes").unwrap();
        generation.revoke().unwrap();
        assert!(
            write
                .commit(|| panic!("stale rename must never run"))
                .is_err()
        );
        drop(file);
        drop(write);
        assert!(!part.exists());
        assert!(!root.path().join("worker-group-0").exists());
        let successor = custody.candidate(0, [2; 32]);
        let cancelled = successor.begin("records.jsonl").unwrap();
        let (_, part) = create_part_file(&cancelled.path()).unwrap();
        drop(cancelled);
        assert!(!part.exists());
        put(&successor, "records.jsonl", b"retry after cancellation");
        successor.finish(|| ()).unwrap();
        assert_eq!(
            std::fs::read(root.path().join("worker-group-0/records.jsonl")).unwrap(),
            b"retry after cancellation"
        );
    }
}
