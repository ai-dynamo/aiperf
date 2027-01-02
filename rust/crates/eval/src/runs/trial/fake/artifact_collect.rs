// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Exact literal collector fixtures over fake state, never a shell or host tar.

use super::*;
use std::path::{Component, Path};

#[derive(Clone, Copy)]
enum Node<'a> {
    Directory,
    File(&'a [u8]),
    Link(&'a [u8]),
}

pub(super) fn absolute(cwd: &str, path: &str) -> Option<PathBuf> {
    let joined = Path::new(cwd).join(path);
    let mut result = PathBuf::from("/");
    for part in joined.components() {
        match part {
            Component::RootDir => result = PathBuf::from("/"),
            Component::CurDir => {}
            Component::Normal(name) => result.push(name),
            Component::ParentDir => {
                result.pop();
            }
            Component::Prefix(_) => return None,
        }
    }
    Some(result)
}

fn inventory<'a>(container: &'a FakeContainer, cwd: &str) -> Option<BTreeMap<PathBuf, Node<'a>>> {
    let mut nodes = BTreeMap::new();
    for (path, bytes) in &container.files {
        nodes.insert(absolute(cwd, path)?, Node::File(bytes.as_bytes()));
    }
    for (path, bytes) in &container.binary_files {
        nodes.insert(absolute(cwd, path)?, Node::File(bytes));
    }
    for (path, target) in &container.artifact_links {
        nodes.insert(absolute(cwd, path)?, Node::Link(target));
    }
    for path in &container.artifact_directories {
        nodes.insert(absolute(cwd, path)?, Node::Directory);
    }
    for path in nodes.keys().cloned().collect::<Vec<_>>() {
        let mut parent = path.parent();
        while let Some(path) = parent {
            match nodes.entry(path.to_owned()) {
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert(Node::Directory);
                }
                std::collections::btree_map::Entry::Occupied(entry)
                    if !matches!(entry.get(), Node::Directory) =>
                {
                    return None;
                }
                _ => {}
            }
            parent = path.parent();
        }
    }
    Some(nodes)
}

pub(super) fn is_directory(container: &FakeContainer, cwd: &str, source: &str) -> bool {
    absolute(cwd, source)
        .and_then(|source| {
            inventory(container, cwd)
                .map(|nodes| matches!(nodes.get(&source), Some(Node::Directory)))
        })
        .unwrap_or(false)
}

// Parse only the canonical single-quoted argument encoding emitted by
// artifact_tar_command. Unsupported options remain explicit fake utility failures.
fn selection(script: &[u8]) -> Option<Vec<String>> {
    let mut input = script.strip_prefix(b"exec tar cf -")?.strip_suffix(b"\n")?;
    let mut arguments = Vec::new();
    while !input.is_empty() {
        input = input.strip_prefix(b" '")?;
        let mut argument = Vec::new();
        loop {
            if let Some(rest) = input.strip_prefix(b"'\\''") {
                argument.push(b'\'');
                input = rest;
            } else if let Some(rest) = input.strip_prefix(b"'") {
                input = rest;
                break;
            } else {
                let (&byte, rest) = input.split_first()?;
                argument.push(byte);
                input = rest;
            }
        }
        arguments.push(String::from_utf8(argument).ok()?);
    }
    Some(arguments)
}

fn selected_source(cwd: &str, arguments: &[String]) -> Option<PathBuf> {
    let [option, parent, member] = arguments else {
        return None;
    };
    if option != "-C" || (member != "." && (!member.starts_with("./") || member[2..].contains('/')))
    {
        return None;
    }
    absolute(cwd, parent).and_then(|parent| absolute(parent.to_str()?, member))
}

pub(super) fn is_agent_artifact(cwd: &str, script: &[u8]) -> bool {
    selection(script)
        .and_then(|arguments| selected_source(cwd, &arguments))
        .is_some_and(|source| source == Path::new("/logs/artifacts"))
}

pub(super) fn collect(
    container: &FakeContainer,
    cwd: &str,
    script: &[u8],
) -> Result<DockerExecOutput, EvalExecutionError> {
    let failed = || {
        DockerExecOutput::new(
            2,
            Vec::new(),
            b"unsupported or absent fake artifact selection".to_vec(),
        )
    };
    let Some(arguments) = selection(script) else {
        return Ok(failed());
    };
    let [_, _, member] = arguments.as_slice() else {
        return Ok(failed());
    };
    let Some(source) = selected_source(cwd, &arguments) else {
        return Ok(failed());
    };
    let Some(nodes) = inventory(container, cwd) else {
        return Ok(failed());
    };
    let Some(root) = nodes.get(&source) else {
        return Ok(failed());
    };
    if matches!(root, Node::Directory) != (member == ".") {
        return Ok(failed());
    }
    let mut archive = tar::Builder::new(Vec::new());
    for (path, node) in &nodes {
        if path != &source && (!matches!(root, Node::Directory) || !path.starts_with(&source)) {
            continue;
        }
        let name = if path == &source {
            PathBuf::from(member)
        } else {
            Path::new(".").join(
                path.strip_prefix(&source)
                    .map_err(|_| process_failure("fake artifact path"))?,
            )
        };
        let mut header = tar::Header::new_gnu();
        header.set_mode(0o755);
        header.set_mtime(0);
        let data = match node {
            Node::Directory => {
                header.set_entry_type(tar::EntryType::Directory);
                &[][..]
            }
            Node::File(bytes) => {
                header.set_entry_type(tar::EntryType::Regular);
                *bytes
            }
            Node::Link(target) => {
                header.set_entry_type(tar::EntryType::Symlink);
                // This fake fixture admits short raw targets only; real helper
                // tests, not this in-memory archive, prove long-link behavior.
                if target.len() > 100 {
                    return Ok(failed());
                }
                header
                    .set_link_name_literal(target)
                    .map_err(|_| process_failure("fake artifact link"))?;
                &[][..]
            }
        };
        header.set_size(data.len() as u64);
        header.set_cksum();
        archive
            .append_data(&mut header, name, data)
            .map_err(|_| process_failure("fake artifact archive"))?;
    }
    let bytes = archive
        .into_inner()
        .map_err(|_| process_failure("fake artifact archive"))?;
    Ok(DockerExecOutput::new(0, bytes, Vec::new()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_literal_selection_does_not_execute_shell_text() {
        assert_eq!(
            selection(b"exec tar cf - '-C' '/work/quo'\\''te' './$(touch canary)'\n").unwrap(),
            ["-C", "/work/quo'te", "./$(touch canary)"]
        );
        assert!(selection(b"exec tar cf - -C /work ./file\n").is_none());
        assert!(selection(b"exec tar cf - '-C' '/work' './file'; touch canary\n").is_none());
    }

    #[test]
    fn artifact_fault_selection_matches_only_the_actual_default_collector_source() {
        assert!(is_agent_artifact(
            "/",
            b"exec tar cf - '-C' '/logs/artifacts' '.'\n"
        ));
        assert!(is_agent_artifact(
            "/logs",
            b"exec tar cf - '-C' '.' './artifacts'\n"
        ));
        assert!(!is_agent_artifact(
            "/",
            b"exec tar cf - '-C' '/logs/verifier' '.'\n"
        ));
        assert!(!is_agent_artifact(
            "/",
            b"exec tar cf - '-C' '/logs/artifacts' '.'; touch canary\n"
        ));
    }

    #[test]
    fn virtual_collection_preserves_binary_links_and_directory_members() {
        let mut container = FakeContainer::default();
        container
            .files
            .insert("/work/tree/text".into(), "text".into());
        container
            .binary_files
            .insert("/work/tree/raw".into(), vec![0, 255, 128]);
        container
            .artifact_links
            .insert("/work/tree/link".into(), b"/outside/canary".to_vec());
        container
            .artifact_directories
            .insert("/work/tree/empty".into());
        assert!(is_directory(&container, "/work", "tree"));
        let output = collect(&container, "/", b"exec tar cf - '-C' '/work/tree' '.'\n").unwrap();
        assert_eq!(output.exit_code(), 0);
        let mut archive = tar::Archive::new(output.stdout());
        let entries = archive
            .entries()
            .unwrap()
            .map(|entry| {
                let mut entry = entry.unwrap();
                let name = entry
                    .path()
                    .unwrap()
                    .components()
                    .filter(|component| !matches!(component, Component::CurDir))
                    .collect::<PathBuf>();
                let link = entry.link_name_bytes().map(|value| value.into_owned());
                let mut data = Vec::new();
                entry.read_to_end(&mut data).unwrap();
                (name, entry.header().entry_type(), data, link)
            })
            .collect::<Vec<_>>();
        assert_eq!(entries.len(), 5);
        assert!(
            entries
                .iter()
                .any(|(path, kind, _, _)| path == Path::new("empty") && kind.is_dir())
        );
        assert!(
            entries
                .iter()
                .any(|(path, _, data, _)| path == Path::new("raw") && data == &[0, 255, 128])
        );
        assert!(entries.iter().any(|(_, kind, _, link)| kind.is_symlink()
            && link.as_deref() == Some(b"/outside/canary".as_slice())));
        assert_eq!(
            collect(&container, "/", b"exec tar cf - '-C' '/work' './missing'\n")
                .unwrap()
                .exit_code(),
            2
        );
        assert_eq!(
            collect(
                &container,
                "/",
                b"exec tar cf - '--exclude=x' '-C' '/work/tree' '.'\n"
            )
            .unwrap()
            .exit_code(),
            2
        );
    }
}
