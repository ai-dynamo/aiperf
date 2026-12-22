// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Materialize relative links in the immutable Git namespace, never on the host.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Component, Path, PathBuf},
    rc::Rc,
};

use super::{GitTreeEntry, git_tree_error, set_path_mode};
use crate::model::wire::import::HarborImportError;

struct Namespace<'a> {
    entries: BTreeMap<PathBuf, &'a GitTreeEntry>,
    children: BTreeMap<PathBuf, Vec<PathBuf>>,
    targets: BTreeMap<PathBuf, String>,
}

impl<'a> Namespace<'a> {
    fn new(entries: &'a [GitTreeEntry], source: &Path) -> Result<Self, HarborImportError> {
        let mut namespace = Self {
            entries: BTreeMap::new(),
            children: BTreeMap::new(),
            targets: BTreeMap::new(),
        };
        for entry in entries {
            namespace.entries.insert(entry.path.clone(), entry);
            namespace
                .children
                .entry(entry.path.parent().unwrap_or(Path::new("")).to_owned())
                .or_default()
                .push(entry.path.clone());
            if entry.is_symlink {
                let target =
                    fs::read_to_string(source.join(&entry.path)).map_err(git_tree_error)?;
                if target.is_empty()
                    || target.contains('\0')
                    || Path::new(&target)
                        .components()
                        .any(|part| matches!(part, Component::RootDir | Component::Prefix(_)))
                {
                    return Err(HarborImportError::InvalidPackage(format!(
                        "Git task links must be relative and nonempty: {}",
                        entry.path.display()
                    )));
                }
                namespace.targets.insert(entry.path.clone(), target);
            }
        }
        Ok(namespace)
    }

    fn is_directory(&self, path: &Path) -> bool {
        path.as_os_str().is_empty()
            || self
                .entries
                .get(path)
                .is_some_and(|entry| entry.is_directory)
    }

    fn resolve(
        &self,
        parent: &Path,
        relative: &str,
        active: &mut BTreeSet<PathBuf>,
        traversals: &mut usize,
    ) -> Result<PathBuf, HarborImportError> {
        let mut current = parent.to_owned();
        // Keep dot/empty components: `file/..` and `file/` are not directories.
        for part in relative.split('/') {
            if !self.is_directory(&current) {
                return Err(HarborImportError::InvalidPackage(
                    "Invalid Git task link: traverses a non-directory".to_owned(),
                ));
            }
            match part {
                "" | "." => {}
                ".." => {
                    if !current.pop() {
                        return Err(HarborImportError::InvalidPackage(
                            "Invalid Git task link: Git task links must stay within the task"
                                .to_owned(),
                        ));
                    }
                }
                name => {
                    current.push(name);
                    let entry = self.entries.get(&current).ok_or_else(|| {
                        HarborImportError::InvalidPackage(
                            "Invalid Git task link: target is missing".to_owned(),
                        )
                    })?;
                    if entry.is_symlink {
                        // Harbor stats each path before resolving it. Linux stat permits
                        // at most 40 links in one resolution, also bounding recursion here.
                        *traversals += 1;
                        if *traversals > 40 || !active.insert(current.clone()) {
                            return Err(HarborImportError::InvalidPackage(
                                "Invalid Git task link: cyclic or excessive links".to_owned(),
                            ));
                        }
                        let link = current.clone();
                        let target = self.targets.get(&link).ok_or_else(|| {
                            git_tree_error("Git task link target was not retained")
                        })?;
                        current = self.resolve(
                            link.parent().unwrap_or(Path::new("")),
                            target,
                            active,
                            traversals,
                        )?;
                        active.remove(&link);
                    }
                }
            }
        }
        Ok(current)
    }
}

struct Ancestors {
    path: PathBuf,
    parent: Option<Rc<Self>>,
}

impl Ancestors {
    fn contains(&self, path: &Path) -> bool {
        let mut ancestor = Some(self);
        while let Some(directory) = ancestor {
            if directory.path == path {
                return true;
            }
            ancestor = directory.parent.as_deref();
        }
        false
    }
}

struct PendingEntry {
    source: PathBuf,
    destination: PathBuf,
    ancestors: Rc<Ancestors>,
}

pub(super) fn materialize(
    entries: &[GitTreeEntry],
    source: &Path,
    destination: &Path,
) -> Result<(), HarborImportError> {
    let namespace = Namespace::new(entries, source)?;
    let mut pending = Vec::new();
    let mut retained_entries = 0_usize;
    let mut retained_bytes = 0_u64;
    enqueue_children(
        &namespace,
        Path::new(""),
        destination,
        Rc::new(Ancestors {
            path: PathBuf::new(),
            parent: None,
        }),
        &mut pending,
        &mut retained_entries,
    )?;
    while let Some(node) = pending.pop() {
        let relative = node
            .source
            .to_str()
            .ok_or_else(|| git_tree_error("invalid Git task path"))?;
        let resolved = namespace.resolve(Path::new(""), relative, &mut BTreeSet::new(), &mut 0)?;
        if namespace.is_directory(&resolved) {
            if node.ancestors.contains(&resolved) {
                return Err(HarborImportError::InvalidPackage(format!(
                    "Cyclic Git task directory: {}",
                    node.source.display()
                )));
            }
            fs::create_dir(&node.destination).map_err(git_tree_error)?;
            set_path_mode(&node.destination, 0o755).map_err(git_tree_error)?;
            enqueue_children(
                &namespace,
                &resolved,
                &node.destination,
                Rc::new(Ancestors {
                    path: resolved.clone(),
                    parent: Some(node.ancestors),
                }),
                &mut pending,
                &mut retained_entries,
            )?;
        } else {
            // Raw staging contains regular files only. The resolver selects an
            // original non-link blob, so no host link is followed by this copy.
            let input = source.join(&resolved);
            let size = fs::metadata(&input).map_err(git_tree_error)?.len();
            retained_bytes = retained_bytes
                .checked_add(size)
                .ok_or_else(|| git_tree_error("materialized Git task byte count overflow"))?;
            let copied = fs::copy(input, &node.destination).map_err(git_tree_error)?;
            if copied != size {
                return Err(git_tree_error("materialized Git task blob changed"));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn acyclic_directory_alias_expansion_is_not_corpus_capped() {
    let source = tempfile::tempdir().unwrap();
    let destination = tempfile::tempdir().unwrap();
    let mut entries = Vec::new();
    for level in 0..13 {
        let directory = PathBuf::from(format!("level{level}"));
        fs::create_dir(source.path().join(&directory)).unwrap();
        entries.push(GitTreeEntry {
            path: directory.clone(),
            object: String::new(),
            mode: 0o755,
            is_directory: true,
            is_symlink: false,
        });
        if level < 12 {
            for name in ["left", "right"] {
                let path = directory.join(name);
                fs::write(source.path().join(&path), format!("../level{}", level + 1)).unwrap();
                entries.push(GitTreeEntry {
                    path,
                    object: String::new(),
                    mode: 0o644,
                    is_directory: false,
                    is_symlink: true,
                });
            }
        } else {
            let path = directory.join("value");
            fs::write(source.path().join(&path), b"x").unwrap();
            entries.push(GitTreeEntry {
                path,
                object: String::new(),
                mode: 0o644,
                is_directory: false,
                is_symlink: false,
            });
        }
    }
    materialize(&entries, source.path(), destination.path()).unwrap();
    let mut pending = vec![destination.path().to_owned()];
    let mut count = 0;
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(directory).unwrap() {
            let entry = entry.unwrap();
            count += 1;
            if entry.file_type().unwrap().is_dir() {
                pending.push(entry.path());
            }
        }
    }
    assert!(count > 10_000, "expanded entry count: {count}");
}

fn enqueue_children(
    namespace: &Namespace<'_>,
    source: &Path,
    destination: &Path,
    ancestors: Rc<Ancestors>,
    pending: &mut Vec<PendingEntry>,
    retained_entries: &mut usize,
) -> Result<(), HarborImportError> {
    for child in namespace.children.get(source).into_iter().flatten().rev() {
        *retained_entries = retained_entries
            .checked_add(1)
            .ok_or_else(|| git_tree_error("materialized Git task entry count overflow"))?;
        let name = child
            .file_name()
            .ok_or_else(|| git_tree_error("invalid Git task entry"))?;
        pending.push(PendingEntry {
            source: child.clone(),
            destination: destination.join(name),
            ancestors: Rc::clone(&ancestors),
        });
    }
    Ok(())
}
