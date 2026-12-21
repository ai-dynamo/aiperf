// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! No-follow metadata cache storage and sanitized immutable Git-ref pinning.

use crate::model::wire::dataset::{validate_sha256, validate_url};
use anyhow::Context as _;
use std::{fs::File, io::Write, path::PathBuf};

/// Owner-private storage for resolver-controlled snapshot bytes.
/// The registry owner validates content and chooses the selector/authority cache key.
pub struct MetadataCache {
    directory: File,
    anchor: PathBuf,
    root: PathBuf,
}

impl MetadataCache {
    /// Opens the same descriptor-anchored custody root used for task acquisition.
    pub fn open(options: &crate::source::cache::CacheOptions) -> anyhow::Result<Self> {
        let root = crate::source::cache::absolute_root(&options.root)?;
        let directory = crate::source::cache::open_root(&root)?;
        let anchor = crate::source::pinned_dir::anchored_path(&directory)?;
        Ok(Self {
            directory,
            anchor,
            root,
        })
    }

    /// The absolute cache root passed to the no-follow opener, for diagnostics.
    /// Relative input is resolved once against the opening working directory;
    /// a literal `~` is not shell-expanded. Distinct from the custody path.
    pub fn root(&self) -> &std::path::Path {
        &self.root
    }

    /// Reads one bounded snapshot; absence is distinct from unsafe/corrupt input.
    pub fn read(&self, key: &str) -> anyhow::Result<Option<Vec<u8>>> {
        validate_sha256(key)?;
        match crate::source::read_bounded_lock(
            &self.anchor.join(format!("hub-metadata-{key}.json")),
            u64::MAX,
        ) {
            Ok(bytes) => {
                tracing::debug!(key, bytes = bytes.len(), "hub metadata cache hit");
                Ok(Some(bytes))
            }
            Err(error)
                if error
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound) =>
            {
                tracing::debug!(key, "hub metadata cache miss");
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// Atomically refreshes an exact-selector snapshot after successful online validation.
    /// Existing nonregular entries refuse; publication never follows their targets.
    pub fn write(&self, key: &str, bytes: &[u8]) -> anyhow::Result<()> {
        validate_sha256(key)?;
        let path = self.anchor.join(format!("hub-metadata-{key}.json"));
        match path.symlink_metadata() {
            Ok(metadata) => anyhow::ensure!(
                metadata.is_file(),
                "Hub metadata cache target must be a regular file"
            ),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        let mut staged = tempfile::NamedTempFile::new_in(&self.anchor)?;
        staged.write_all(bytes)?;
        staged.as_file().sync_all()?;
        staged.persist(path).map_err(|error| error.error)?;
        self.directory.sync_all()?;
        tracing::debug!(key, bytes = bytes.len(), "hub metadata cache refreshed");
        Ok(())
    }
}

/// Resolves an advertised remote Git ref without inheriting repository configuration,
/// credential helpers, hooks or caller-controlled object routing.
pub fn resolve_git_ref(url: &str, reference: &str) -> anyhow::Result<String> {
    validate_url(url)?;
    anyhow::ensure!(
        !reference.is_empty()
            && !reference.starts_with('-')
            && !reference.chars().any(char::is_control),
        "invalid Git source ref"
    );
    let (direct_refs, peeled_ref) = ref_names(reference);
    let directory = tempfile::tempdir()?;
    let mut command = crate::source::registry_git(directory.path());
    command.args([
        "-c",
        "credential.helper=",
        "-c",
        "protocol.file.allow=never",
        "-c",
        "core.hooksPath=/dev/null",
        "ls-remote",
        "--",
        url,
    ]);
    command.args(&direct_refs).arg(&peeled_ref);
    let output = crate::source::git_output_bounded(&mut command)?;
    anyhow::ensure!(
        output.status.success(),
        "unable to resolve remote Git source ref"
    );
    let text =
        std::str::from_utf8(&output.stdout).context("Git source ref response is not UTF-8")?;
    parse_ref_response(text, &direct_refs, &peeled_ref)
}

fn ref_names(reference: &str) -> (Vec<String>, String) {
    if reference.starts_with("refs/") {
        (vec![reference.to_owned()], format!("{reference}^{{}}"))
    } else {
        (
            vec![
                reference.to_owned(),
                format!("refs/heads/{reference}"),
                format!("refs/tags/{reference}"),
            ],
            format!("refs/tags/{reference}^{{}}"),
        )
    }
}

fn parse_ref_response(
    text: &str,
    direct_refs: &[String],
    peeled_ref: &str,
) -> anyhow::Result<String> {
    let mut direct = None;
    let mut peeled = None;
    for line in text.lines() {
        let Some((oid, name)) = line.split_once('\t') else {
            continue;
        };
        anyhow::ensure!(
            matches!(oid.len(), 40 | 64) && oid.bytes().all(|byte| byte.is_ascii_hexdigit()),
            "invalid remote Git object identity"
        );
        if name == peeled_ref {
            peeled = Some(oid.to_ascii_lowercase());
        } else if direct_refs.iter().any(|candidate| candidate == name) {
            if let Some(existing) = &direct {
                anyhow::ensure!(
                    existing == &oid.to_ascii_lowercase(),
                    "ambiguous remote Git source ref"
                );
            }
            direct = Some(oid.to_ascii_lowercase());
        }
    }
    peeled.or(direct).context("remote Git source ref not found")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn annotated_tags_resolve_to_commits_for_both_object_formats() -> anyhow::Result<()> {
        for format in ["sha1", "sha256"] {
            let directory = tempfile::tempdir()?;
            let git = |args: &[&str]| -> anyhow::Result<String> {
                let output = crate::source::registry_git(directory.path())
                    .args(args)
                    .env("GIT_AUTHOR_NAME", "Fixture")
                    .env("GIT_AUTHOR_EMAIL", "fixture@example.invalid")
                    .env("GIT_COMMITTER_NAME", "Fixture")
                    .env("GIT_COMMITTER_EMAIL", "fixture@example.invalid")
                    .output()?;
                anyhow::ensure!(output.status.success(), "fixture Git failed: {:?}", output);
                Ok(String::from_utf8(output.stdout)?.trim().to_owned())
            };
            git(&["init", &format!("--object-format={format}")])?;
            git(&[
                "-c",
                "commit.gpgsign=false",
                "commit",
                "--allow-empty",
                "-m",
                "fixture",
            ])?;
            git(&[
                "-c",
                "tag.gpgsign=false",
                "tag",
                "-a",
                "v1",
                "-m",
                "annotated",
            ])?;
            let commit = git(&["rev-parse", "HEAD"])?;
            let tag = git(&["rev-parse", "refs/tags/v1"])?;
            assert_ne!(tag, commit);
            for reference in ["v1", "refs/tags/v1"] {
                let (direct, peeled) = ref_names(reference);
                let mut command = crate::source::registry_git(directory.path());
                command
                    .args(["ls-remote", "--", "."])
                    .args(&direct)
                    .arg(&peeled);
                let output = crate::source::git_output_bounded(&mut command)?;
                assert!(output.status.success());
                assert_eq!(
                    parse_ref_response(std::str::from_utf8(&output.stdout)?, &direct, &peeled)?,
                    commit,
                );
            }
        }
        Ok(())
    }

    #[test]
    fn qualified_refs_are_exact_and_ambiguous_shorthand_refuses() {
        let (direct, peeled) = ref_names("refs/heads/main");
        assert_eq!(direct, ["refs/heads/main"]);
        assert_eq!(peeled, "refs/heads/main^{}");
        let (direct, peeled) = ref_names("v1");
        let response = format!(
            "{}\trefs/heads/v1\n{}\trefs/tags/v1\n",
            "1".repeat(40),
            "2".repeat(40),
        );
        assert!(parse_ref_response(&response, &direct, &peeled).is_err());
        assert!(parse_ref_response("bad\trefs/tags/v1", &direct, &peeled).is_err());
        assert!(parse_ref_response("", &direct, &peeled).is_err());
    }
}
