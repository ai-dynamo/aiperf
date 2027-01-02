// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hermetic, deterministic `git` invocation for test fixture repositories.
//!
//! Fixed identity and a fixed commit date make fixture commits reproducible, so
//! a committed lock or golden that pins a commit SHA re-acquires byte-for-byte.
//! There is exactly one pinned date: a date change silently rewrites every
//! pinned SHA, so it stays single-sourced.

use std::path::Path;
use std::process::Command;

/// The single pinned author/committer date for fixture commits.
const FIXTURE_COMMIT_DATE: &str = "2026-10-03T00:00:00+0000";

/// Fixed identity and dates; applied together with no system/global git config.
const GIT_IDENTITY: [(&str, &str); 6] = [
    ("GIT_AUTHOR_NAME", "Fixture"),
    ("GIT_AUTHOR_EMAIL", "fixture@example.invalid"),
    ("GIT_AUTHOR_DATE", FIXTURE_COMMIT_DATE),
    ("GIT_COMMITTER_NAME", "Fixture"),
    ("GIT_COMMITTER_EMAIL", "fixture@example.invalid"),
    ("GIT_COMMITTER_DATE", FIXTURE_COMMIT_DATE),
];

/// Repository-location variables. A git hook that runs the tests exports
/// `GIT_DIR`, `GIT_INDEX_FILE` and friends; inherited, they would point a
/// fixture's `init`/`add`/`commit` at the real repository instead of the
/// scratch one named by `-C`, so every fixture command clears them.
const LOCATION_ENV: [&str; 9] = [
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_CEILING_DIRECTORIES",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_NAMESPACE",
    "GIT_PREFIX",
];

/// A hermetic `git -C <repository>` command (no inherited repository
/// location, no system or global config, fixed identity and dates) for
/// callers that must inspect a failure, such as probing whether this git
/// supports an option.
pub fn command(repository: &Path) -> Command {
    let mut command = Command::new("git");
    for name in LOCATION_ENV {
        command.env_remove(name);
    }
    command
        .arg("-C")
        .arg(repository)
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_COUNT", "0")
        .envs(GIT_IDENTITY);
    command
}

/// Runs `git -C <repository> <args>` hermetically; panics on failure and
/// returns trimmed stdout.
pub fn git(repository: &Path, args: &[&str]) -> String {
    let output = command(repository).args(args).output().unwrap();
    assert!(
        output.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap().trim().to_owned()
}

#[cfg(test)]
mod tests {
    use super::{command, git};
    use crate::isolation::ran_in_child;
    use std::fs;
    use std::path::PathBuf;

    /// Run from a git hook, the inherited location variables name another
    /// repository; fixture commands must still act only on their own.
    #[test]
    fn fixture_commands_ignore_an_inherited_repository_location() {
        const DECOY: &str = "AIPERF_GIT_FIXTURE_DECOY";
        let decoy = tempfile::tempdir().expect("decoy");
        let decoy_git = decoy.path().join(".git");
        if ran_in_child(
            concat!(
                module_path!(),
                "::fixture_commands_ignore_an_inherited_repository_location"
            ),
            &[
                (DECOY, decoy.path().to_str()),
                ("GIT_DIR", decoy_git.to_str()),
                ("GIT_WORK_TREE", decoy.path().to_str()),
                ("GIT_INDEX_FILE", decoy_git.join("index").to_str()),
            ],
        ) {
            assert!(
                !decoy_git.exists(),
                "a fixture command initialized the inherited GIT_DIR"
            );
            return;
        }
        // In the child: the location variables name the parent's decoy.
        let decoy = PathBuf::from(std::env::var_os(DECOY).expect("decoy path"));
        assert_eq!(
            std::env::var_os("GIT_DIR"),
            Some(decoy.join(".git").into_os_string())
        );
        let scratch = tempfile::tempdir().expect("scratch");
        let repository = scratch.path();
        git(repository, &["init", "--quiet"]);
        fs::write(repository.join("tracked.txt"), "tracked\n").expect("tracked file");
        git(repository, &["add", "tracked.txt"]);
        git(repository, &["commit", "--quiet", "-m", "fixture"]);
        assert!(repository.join(".git/HEAD").is_file());
        assert_eq!(git(repository, &["ls-files"]), "tracked.txt");
        let status = command(repository)
            .args(["rev-parse", "--verify", "--quiet", "HEAD"])
            .status()
            .expect("run git");
        assert!(status.success());
        assert!(!decoy.join(".git").exists());
    }
}
