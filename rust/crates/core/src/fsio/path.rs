// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Path-resolution policy shared across the workspace (CLI, runtime,
//! endpoints).
//!
//! These helpers pin the native semantics of the Python oracle's
//! `Path.expanduser()` and its symlink walk for the path
//! fields AIPerf resolves locally. The deliberate divergences are no `~user` form and literal
//! fallback when no home is
//! known.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// Home directory used for `~` expansion: `HOME` (Unix) with a `USERPROFILE`
/// fallback so the tilde still resolves on Windows, where `HOME` is unset.
/// A set-but-empty value counts as unset for each variable, so an empty
/// `HOME` still falls through to `USERPROFILE`.
fn home_dir_os() -> Option<OsString> {
    std::env::var_os("HOME")
        .filter(|value| !value.is_empty())
        .or_else(|| std::env::var_os("USERPROFILE").filter(|value| !value.is_empty()))
}

/// The process home directory: `HOME`, then `USERPROFILE`, each ignoring a
/// set-but-empty value.
///
/// This is the same resolution [`expand_home_tilde`] applies, exposed for
/// callers that need the directory itself (the shell-completion install).
/// Unlike the oracle's `Path.home()` it has no passwd-database fallback when
/// neither variable is set; a caller that needs a home reports that instead.
#[must_use]
pub fn home_dir() -> Option<PathBuf> {
    home_dir_os().map(PathBuf::from)
}

/// Expand a leading `~` or `~/` against the process home directory.
///
/// This mirrors the oracle's `Path.expanduser()` for the two forms AIPerf
/// accepts: a bare `~` and a `~/`-prefixed path. Recorded divergences: the `~user`
/// form stays literal (the oracle resolves it through the passwd database,
/// which minimal containers lack); when `HOME` is unset the oracle falls back
/// to the passwd database (`pwd.getpwuid`), and when `HOME` is set but empty
/// the oracle honors the empty value and anchors at the filesystem root
/// (`~` → `/`, `~/a` → `/a` — CPython 3.11-3.13's `posixpath`:
/// `userhome = os.environ['HOME']`, then `(userhome + path[i:]) or sep`),
/// while this fails soft to the literal in both cases. When no home is
/// resolvable at all the oracle's `pathlib.Path.expanduser()` raises
/// `RuntimeError`, which its `safe_read_template_path` seam converts into a
/// rejected read; the literal pass-through lands in the same failure
/// direction, failing loudly at the later open. The Windows `~\` separator
/// spelling is not recognized.
pub fn expand_home_tilde(raw: &str) -> PathBuf {
    expand_home_tilde_with(raw, home_dir_os)
}

fn expand_home_tilde_with(raw: &str, home_dir: impl Fn() -> Option<OsString>) -> PathBuf {
    let rest = if raw == "~" {
        Some("")
    } else {
        raw.strip_prefix("~/")
    };
    match rest {
        Some(rest) => match home_dir() {
            Some(home) if !home.is_empty() => {
                let mut path = PathBuf::from(home);
                if !rest.is_empty() {
                    path.push(rest);
                }
                path
            }
            _ => PathBuf::from(raw),
        },
        None => PathBuf::from(raw),
    }
}

/// First symlinked component of `path`, walking from the outermost component
/// inward.
///
/// Returns the offending prefix (e.g. `/a/b` when `/a/b` is the symlink inside
/// `/a/b/c`) so callers can name it in an error. This is the native analogue
/// of the oracle's `safe_read_template_path` component walk: the oracle checks
/// leaf-first over `path` and its lexical parents; this walk checks the same
/// component set root-first, which additionally catches a symlinked parent
/// even when the leaf does not exist.
///
/// A component that cannot be stated (missing entry, permission error) ends
/// the walk and is not reported: anything deeper is unreachable through it,
/// and existence or legibility failures surface at the caller's subsequent
/// open with their own error. Returns `None` when no stated component is a
/// symlink.
pub fn first_symlink_component(path: &Path) -> Option<PathBuf> {
    let mut current = PathBuf::new();
    for component in path.components() {
        current.push(component.as_os_str());
        match std::fs::symlink_metadata(&current) {
            Ok(metadata) if metadata.file_type().is_symlink() => return Some(current),
            Ok(_) => {}
            Err(_) => return None,
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_home(home: &str) -> impl Fn() -> Option<OsString> + '_ {
        move || Some(OsString::from(home))
    }

    #[test]
    fn bare_tilde_expands_to_home() {
        assert_eq!(
            expand_home_tilde_with("~", with_home("/home/u")),
            PathBuf::from("/home/u")
        );
    }

    #[test]
    fn bare_tilde_slash_expands_to_home() {
        assert_eq!(
            expand_home_tilde_with("~/", with_home("/home/u")),
            PathBuf::from("/home/u")
        );
    }

    #[test]
    fn tilde_prefixed_path_expands_under_home() {
        assert_eq!(
            expand_home_tilde_with("~/a/b.txt", with_home("/home/u")),
            PathBuf::from("/home/u/a/b.txt")
        );
    }

    #[test]
    fn home_with_trailing_slash_does_not_double_separate() {
        assert_eq!(
            expand_home_tilde_with("~/a", with_home("/home/u/")),
            PathBuf::from("/home/u/a")
        );
    }

    #[test]
    fn tilde_user_form_stays_literal() {
        assert_eq!(
            expand_home_tilde_with("~root/x", with_home("/home/u")),
            PathBuf::from("~root/x")
        );
    }

    #[test]
    fn tilde_suffixed_word_stays_literal() {
        assert_eq!(
            expand_home_tilde_with("~x", with_home("/home/u")),
            PathBuf::from("~x")
        );
    }

    #[test]
    fn empty_and_non_tilde_paths_pass_through() {
        for raw in ["", "relative/dir", "/abs/~", "a/~/b"] {
            assert_eq!(
                expand_home_tilde_with(raw, with_home("/home/u")),
                PathBuf::from(raw),
                "{raw}"
            );
        }
    }

    #[test]
    fn missing_home_fails_soft_to_literal() {
        assert_eq!(expand_home_tilde_with("~", || None), PathBuf::from("~"));
        assert_eq!(expand_home_tilde_with("~/a", || None), PathBuf::from("~/a"));
    }

    #[test]
    fn empty_home_fails_soft_to_literal() {
        // Python's posixpath.expanduser honors a set-but-empty HOME literally,
        // expanding `~` to `/`; native deliberately treats empty as unknown
        // and fails soft to the literal instead of reading root-relative.
        let empty = || Some(OsString::new());
        assert_eq!(expand_home_tilde_with("~", empty), PathBuf::from("~"));
        assert_eq!(expand_home_tilde_with("~/a", empty), PathBuf::from("~/a"));
    }

    #[test]
    fn expand_home_tilde_uses_process_home() {
        if let Some(home) = home_dir_os() {
            assert_eq!(expand_home_tilde("~"), PathBuf::from(&home));
            let mut expected = PathBuf::from(home);
            expected.push("aiperf-tilde-probe");
            assert_eq!(expand_home_tilde("~/aiperf-tilde-probe"), expected);
        }
    }

    #[cfg(unix)]
    mod symlink_walk {
        use super::*;

        fn symlink(src: &Path, dst: &Path) {
            std::os::unix::fs::symlink(src, dst).expect("symlink");
        }

        /// Canonicalize the temp root so macOS's symlinked `/var` temp path
        /// does not trip the symlink-component walk.
        fn real_tempdir() -> (tempfile::TempDir, PathBuf) {
            let dir = tempfile::tempdir().expect("tempdir");
            let root = dir.path().canonicalize().expect("canonicalize tempdir");
            (dir, root)
        }

        #[test]
        fn plain_path_has_no_symlink_component() {
            let (_dir, root) = real_tempdir();
            let file = root.join("a").join("b.txt");
            std::fs::create_dir_all(file.parent().expect("parent")).expect("mkdir");
            std::fs::write(&file, b"x").expect("write");
            assert_eq!(first_symlink_component(&file), None);
        }

        #[test]
        fn symlink_leaf_is_reported() {
            let (_dir, root) = real_tempdir();
            let target = root.join("target.txt");
            std::fs::write(&target, b"x").expect("write");
            let link = root.join("link.txt");
            symlink(&target, &link);
            assert_eq!(first_symlink_component(&link), Some(link));
        }

        #[test]
        fn symlinked_parent_is_reported_as_its_prefix() {
            let (_dir, root) = real_tempdir();
            let real = root.join("real");
            std::fs::create_dir(&real).expect("mkdir");
            let link = root.join("link");
            symlink(&real, &link);
            let through = link.join("deep.txt");
            assert_eq!(first_symlink_component(&through), Some(link));
        }

        #[test]
        fn symlinked_parent_is_reported_even_when_leaf_is_missing() {
            let (_dir, root) = real_tempdir();
            let real = root.join("real");
            std::fs::create_dir(&real).expect("mkdir");
            let link = root.join("link");
            symlink(&real, &link);
            let missing = link.join("missing.txt");
            assert!(!missing.exists());
            assert_eq!(first_symlink_component(&missing), Some(link));
        }

        #[test]
        fn missing_path_walks_existing_prefix_and_stops() {
            let (_dir, root) = real_tempdir();
            let missing = root.join("gone").join("deeper.txt");
            assert_eq!(first_symlink_component(&missing), None);
        }

        #[test]
        fn dangling_symlink_is_still_a_symlink() {
            let (_dir, root) = real_tempdir();
            let link = root.join("dangling");
            symlink(Path::new("/nonexistent-aiperf-target"), &link);
            assert_eq!(first_symlink_component(&link), Some(link));
        }
    }
}
