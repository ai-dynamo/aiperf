// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Git revision, dirtiness and rebuild triggers for the build script.
//!
//! The decision is a function of the checkout, returned as data, so the exact
//! `cargo:` directive set and the git command's environment policy are pinned
//! by fixture-repository tests (`tests/integration/build_git.rs`). The same
//! file is kept in the aiperf and mock-server packages: `cargo vendor` and
//! `cargo package` copy each package alone, so a build script cannot attach a
//! module from a sibling package.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Repository-location variables (exported, for instance, by a git hook that
/// starts cargo). Honoring them would stamp another repository's revision and
/// dirty flag, so every git command here clears them. Git runs with
/// `-C <crate dir>`, so discovery starts at the crate; the inherited
/// `GIT_CEILING_DIRECTORIES` is cleared too because a ceiling above that
/// directory would stop discovery before it reaches the checkout's `.git`. In a
/// checkout clearing it changes nothing; it only matters for builds outside
/// one, which degrade to no revision either way.
pub(crate) const LOCATION_ENV: [&str; 9] = [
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

/// What the build script stamps and watches for one crate directory.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct GitMetadata {
    /// Abbreviated HEAD revision; empty outside a checkout.
    pub(crate) sha: String,
    /// Tracked-file changes against HEAD (untracked files do not count).
    pub(crate) dirty: bool,
    /// Existing paths whose change must re-run the build script.
    pub(crate) rerun_if_changed: Vec<PathBuf>,
}

impl GitMetadata {
    /// The `cargo:rerun-if-changed` directives for the watched paths.
    pub(crate) fn rerun_directives(&self) -> Vec<String> {
        self.rerun_if_changed
            .iter()
            .map(|path| format!("cargo:rerun-if-changed={}", path.display()))
            .collect()
    }
}

/// Bake the git revision and working-tree dirtiness into the binary so
/// `--version` reports exactly which source it was built from.
///
/// The build script re-runs when HEAD moves (commit or checkout), when the
/// checked-out branch ref advances, or when the index changes (staging).
/// An unstaged edit to a source file re-runs nothing, so the dirty flag
/// lags until the next git operation or build-script re-run — watching the
/// whole package would instead force a full recompile on every touched
/// file. Untracked files do not count as dirty, matching `git describe
/// --dirty`. Outside a git checkout the revision degrades to empty and
/// `--version` prints the bare package version.
pub(crate) fn probe(dir: &Path) -> GitMetadata {
    let Some(git_dir) = git(dir, &["rev-parse", "--absolute-git-dir"]) else {
        return GitMetadata {
            sha: String::new(),
            dirty: false,
            rerun_if_changed: Vec::new(),
        };
    };
    let sha = git(dir, &["rev-parse", "--short=10", "HEAD"]).unwrap_or_default();
    // A failed dirtiness probe (e.g. an unreadable index) must not masquerade
    // as clean: fail closed and mark the revision dirty.
    let dirty = git(dir, &["status", "--porcelain", "--untracked-files=no"])
        .is_none_or(|status| !status.is_empty());
    let attached = git(dir, &["symbolic-ref", "-q", "HEAD"])
        .and_then(|reference| Some((reference, common_dir(dir)?)));
    GitMetadata {
        sha,
        dirty,
        rerun_if_changed: watched_paths(Path::new(&git_dir), attached),
    }
}

/// The existing rebuild triggers for a checkout whose git dir is `git_dir`;
/// `attached` names HEAD's branch and the common dir when HEAD is attached.
/// Cargo re-runs the build script on every build while a listed path is
/// missing, so only existing paths are returned.
pub(crate) fn watched_paths(git_dir: &Path, attached: Option<(String, PathBuf)>) -> Vec<PathBuf> {
    // The dirty flag reads the index, so it is watched; this is safe only
    // because `git_command` disables optional locks, so this script's own
    // `git status` never rewrites the index it watches.
    let mut paths = vec![git_dir.join("HEAD"), git_dir.join("index")];
    // The reftable ref backend (git >= 2.45) leaves `HEAD` and `refs/heads` as
    // constant stubs; its table list is rewritten on every ref update, so an
    // empty commit (which leaves the index untouched) is only visible there.
    // A linked worktree keeps its own HEAD in the worktree-local git dir, so
    // that list is always watched. Absent paths are skipped, so files-backend
    // repositories are unaffected.
    paths.push(git_dir.join("reftable").join("tables.list"));
    // The checked-out branch ref lives in the common dir and may be packed;
    // watch both the loose ref and the packed refs file when present. Only an
    // attached HEAD depends on the common dir: a detached linked worktree's
    // HEAD is entirely worktree-local, so the shared reftable list (rewritten
    // by every sibling worktree's ref update) is watched only here.
    if let Some((reference, common_dir)) = attached {
        if common_dir != git_dir {
            // Accepted trade-off: reftable has no per-ref file, so the narrowest
            // input naming this branch is the whole common table list. Any ref
            // update (a fetch, a sibling worktree's commit, auto-compaction)
            // therefore re-runs this script, much like the files backend's
            // shared `packed-refs`. The re-run is cheap and the stamped values
            // only change when HEAD's branch actually moved.
            paths.push(common_dir.join("reftable").join("tables.list"));
        }
        // A packed-only branch has no loose ref yet, and listing a missing
        // path would re-run this script on every build. The nearest existing
        // ancestor directory's mtime changes when the loose ref is created,
        // which is what the first commit or a reset on that branch does.
        let mut loose_ref = common_dir.join(&reference);
        while !loose_ref.exists() && loose_ref.pop() {}
        paths.push(loose_ref);
        paths.push(common_dir.join("packed-refs"));
    }
    paths.retain(|path| path.exists());
    paths
}

/// Resolve the git common dir as an absolute path. `--path-format=absolute`
/// needs git ≥ 2.31; older gits answer `--git-common-dir` relative to the
/// `-C` directory.
fn common_dir(dir: &Path) -> Option<PathBuf> {
    if let Some(common) = git(
        dir,
        &["rev-parse", "--path-format=absolute", "--git-common-dir"],
    ) {
        return Some(PathBuf::from(common));
    }
    let common = PathBuf::from(git(dir, &["rev-parse", "--git-common-dir"])?);
    Some(if common.is_absolute() {
        common
    } else {
        dir.join(common)
    })
}

/// The git command every probe runs: pinned to `dir` with `-C`, repository
/// location variables cleared, and optional locks disabled. Without
/// `GIT_OPTIONAL_LOCKS=0`, `git status` opportunistically rewrites the index
/// this script watches, so each build would dirty the next build's input.
pub(crate) fn git_command(dir: &Path) -> Command {
    let mut command = Command::new("git");
    for name in LOCATION_ENV {
        command.env_remove(name);
    }
    command.env("GIT_OPTIONAL_LOCKS", "0").arg("-C").arg(dir);
    command
}

/// Run a git command against the checkout containing `dir` and return its
/// stdout with the line terminator stripped (only the terminator — branch
/// names may legally end in Unicode whitespace). Every failure (no git
/// binary, not a checkout) is non-fatal: the binary simply reports no
/// revision.
fn git(dir: &Path, args: &[&str]) -> Option<String> {
    let output = git_command(dir).args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout)
        .ok()
        .map(|stdout| stdout.trim_end_matches(['\r', '\n']).to_owned())
}

#[cfg(test)]
mod tests {
    use super::{GitMetadata, LOCATION_ENV, git_command, probe};
    use aiperf_test_support::git_fixture;
    use std::ffi::OsStr;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::time::{Duration, SystemTime};

    fn run(repository: &Path, args: &[&str]) -> String {
        git_fixture::git(repository, args)
    }

    /// A scratch base with symlinks resolved, so it compares equal to the
    /// absolute paths git reports.
    fn scratch() -> (impl Sized, PathBuf) {
        let dir = aiperf_test_support::scratch::tempdir();
        let base = without_verbatim_prefix(dir.path().canonicalize().expect("canonical scratch"));
        (dir, base)
    }

    /// Windows canonicalization yields a verbatim `\\?\C:\...` path, while
    /// git reports `C:/...`; drop the prefix so both name the same drive path.
    fn without_verbatim_prefix(path: PathBuf) -> PathBuf {
        match path.to_str().and_then(|text| text.strip_prefix(r"\\?\")) {
            Some(plain) if !plain.starts_with("UNC\\") => PathBuf::from(plain),
            _ => path,
        }
    }

    /// Directive text with one separator, so a git-reported `C:/repo/.git`
    /// joined with `HEAD` compares equal to a `C:\repo\.git\HEAD` expectation.
    fn portable(line: String) -> String {
        line.replace('\\', "/")
    }

    /// A files-backend repository on branch `main` with one tracked file.
    fn repository(root: &Path) {
        fs::create_dir_all(root).expect("repository directory");
        run(root, &["init", "--quiet", "--initial-branch=main"]);
        commit_tracked(root);
    }

    fn commit_tracked(root: &Path) {
        fs::write(root.join("tracked.txt"), "tracked\n").expect("tracked file");
        run(root, &["add", "tracked.txt"]);
        run(root, &["commit", "--quiet", "-m", "fixture"]);
    }

    fn directives(metadata: &GitMetadata) -> Vec<String> {
        metadata
            .rerun_directives()
            .into_iter()
            .map(portable)
            .collect()
    }

    fn rerun(path: &Path) -> String {
        portable(format!("cargo:rerun-if-changed={}", path.display()))
    }

    #[test]
    fn git_command_clears_location_variables_and_disables_optional_locks() {
        let dir = Path::new("/crate/dir");
        let command = git_command(dir);
        let envs: Vec<(&OsStr, Option<&OsStr>)> = command.get_envs().collect();
        for name in LOCATION_ENV {
            assert!(
                envs.contains(&(OsStr::new(name), None)),
                "{name} is not removed: {envs:?}"
            );
        }
        assert!(envs.contains(&(OsStr::new("GIT_OPTIONAL_LOCKS"), Some(OsStr::new("0")))));
        let args: Vec<&OsStr> = command.get_args().collect();
        assert_eq!(args, [OsStr::new("-C"), dir.as_os_str()]);
    }

    #[test]
    fn loose_branch_ref_is_watched_with_head_and_index() {
        let (_scratch, base) = scratch();
        let root = base.join("repo");
        repository(&root);
        let git = root.join(".git");
        let metadata = probe(&root);
        assert_eq!(
            metadata.sha,
            run(&root, &["rev-parse", "--short=10", "HEAD"])
        );
        assert!(!metadata.dirty);
        assert_eq!(
            directives(&metadata),
            [
                rerun(&git.join("HEAD")),
                rerun(&git.join("index")),
                rerun(&git.join("refs/heads/main")),
            ]
        );
    }

    #[test]
    fn packed_branch_ref_watches_packed_refs_and_the_nearest_loose_ancestor() {
        let (_scratch, base) = scratch();
        let root = base.join("repo");
        repository(&root);
        run(&root, &["pack-refs", "--all"]);
        let git = root.join(".git");
        assert!(!git.join("refs/heads/main").exists());
        assert_eq!(
            directives(&probe(&root)),
            [
                rerun(&git.join("HEAD")),
                rerun(&git.join("index")),
                rerun(&git.join("refs/heads")),
                rerun(&git.join("packed-refs")),
            ]
        );
    }

    #[test]
    fn detached_head_watches_no_branch_ref() {
        let (_scratch, base) = scratch();
        let root = base.join("repo");
        repository(&root);
        run(&root, &["pack-refs", "--all"]);
        run(&root, &["checkout", "--quiet", "--detach"]);
        let git = root.join(".git");
        assert_eq!(
            directives(&probe(&root)),
            [rerun(&git.join("HEAD")), rerun(&git.join("index"))]
        );
    }

    #[test]
    fn linked_worktree_watches_its_own_head_and_the_shared_branch_ref() {
        let (_scratch, base) = scratch();
        let root = base.join("repo");
        repository(&root);
        let linked = base.join("linked");
        run(
            &root,
            &[
                "worktree",
                "add",
                "--quiet",
                "-b",
                "side",
                linked.to_str().expect("UTF-8"),
            ],
        );
        let local = root.join(".git/worktrees/linked");
        assert_eq!(
            directives(&probe(&linked)),
            [
                rerun(&local.join("HEAD")),
                rerun(&local.join("index")),
                rerun(&root.join(".git/refs/heads/side")),
            ]
        );

        let detached = base.join("detached");
        run(
            &root,
            &[
                "worktree",
                "add",
                "--quiet",
                "--detach",
                detached.to_str().expect("UTF-8"),
            ],
        );
        let detached_local = root.join(".git/worktrees/detached");
        assert_eq!(
            directives(&probe(&detached)),
            [
                rerun(&detached_local.join("HEAD")),
                rerun(&detached_local.join("index")),
            ]
        );

        // Reftable table lists are watched wherever they exist (planted here so
        // the emission is pinned even by a git without the reftable backend):
        // the worktree-local one always, the common one only while attached.
        let common_tables = plant_table_list(&root.join(".git"));
        let local_tables = plant_table_list(&local);
        let detached_tables = plant_table_list(&detached_local);
        assert_eq!(
            directives(&probe(&linked)),
            [
                rerun(&local.join("HEAD")),
                rerun(&local.join("index")),
                rerun(&local_tables),
                rerun(&common_tables),
                rerun(&root.join(".git/refs/heads/side")),
            ]
        );
        assert_eq!(
            directives(&probe(&detached)),
            [
                rerun(&detached_local.join("HEAD")),
                rerun(&detached_local.join("index")),
                rerun(&detached_tables),
            ]
        );
    }

    fn plant_table_list(git_dir: &Path) -> PathBuf {
        fs::create_dir_all(git_dir.join("reftable")).expect("reftable dir");
        let tables = git_dir.join("reftable/tables.list");
        fs::write(&tables, "0x1-0x1-aaaa.ref\n").expect("table list");
        tables
    }

    #[test]
    fn directory_outside_a_checkout_stamps_and_watches_nothing() {
        let (_scratch, base) = scratch();
        assert_eq!(
            probe(&base),
            GitMetadata {
                sha: String::new(),
                dirty: false,
                rerun_if_changed: Vec::new(),
            }
        );
    }

    #[test]
    fn tracked_change_is_dirty() {
        let (_scratch, base) = scratch();
        let root = base.join("repo");
        repository(&root);
        fs::write(root.join("tracked.txt"), "changed\n").expect("edit");
        assert!(probe(&root).dirty);
    }

    /// A stat-only change (same bytes, new mtime) is what makes `git status`
    /// refresh and rewrite the index when optional locks are enabled.
    #[test]
    fn probing_never_rewrites_the_watched_index() {
        let (_scratch, base) = scratch();
        let root = base.join("repo");
        repository(&root);
        let tracked = fs::File::options()
            .write(true)
            .open(root.join("tracked.txt"))
            .expect("tracked file");
        tracked
            .set_modified(SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000_000))
            .expect("set mtime");
        drop(tracked);
        let index = root.join(".git/index");
        let before = fs::read(&index).expect("index");
        assert!(!probe(&root).dirty);
        assert_eq!(fs::read(&index).expect("index"), before);
    }

    /// Skipped when this git cannot create reftable repositories (git < 2.45).
    #[test]
    fn reftable_repository_watches_its_table_list() {
        let (_scratch, base) = scratch();
        let root = base.join("repo");
        fs::create_dir_all(&root).expect("repository directory");
        let init = git_fixture::command(&root)
            .args([
                "init",
                "--quiet",
                "--initial-branch=main",
                "--ref-format=reftable",
            ])
            .output()
            .expect("run git");
        if !init.status.success() {
            let stderr = String::from_utf8_lossy(&init.stderr);
            let unsupported = ["unknown option", "unknown ref storage format"]
                .iter()
                .any(|marker| stderr.contains(marker));
            assert!(unsupported, "git init failed unexpectedly: {stderr}");
            return;
        }
        commit_tracked(&root);
        let git = root.join(".git");
        let tables = git.join("reftable/tables.list");
        let metadata = probe(&root);
        assert_eq!(
            directives(&metadata),
            [
                rerun(&git.join("HEAD")),
                rerun(&git.join("index")),
                rerun(&tables),
                // reftable keeps `refs/heads` as a constant stub file.
                rerun(&git.join("refs/heads")),
            ]
        );
        let before = fs::read(&tables).expect("table list");
        run(
            &root,
            &["commit", "--allow-empty", "--quiet", "-m", "empty"],
        );
        assert_ne!(fs::read(&tables).expect("table list"), before);
    }
}
