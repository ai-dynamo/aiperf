# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Narrow source controls, not Rust validation or Cargo fingerprint proof."""

import re
import shutil
import subprocess
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OWNER = ROOT / "crates/aiperf"


def assert_root_seam(build, support, config, manifest):
    assert "fn workspace_root" not in build
    for source in (build, support.split("#[cfg(test)]")[0]):
        assert not re.search(r"\.(?:ancestors|parent)\s*\(", source)
        assert "current_dir(" not in source
        assert not re.search(r'\.join\s*\(\s*"\.\.', source)
    assert 'env::var_os("AIPERF_BUILD_SOURCE_ROOT")' in build
    assert "source_stamps(root_input.as_deref(), &manifest)?" in build
    assert "join compatibility must reject unknown identity" in support
    watch = "cargo:rerun-if-env-changed=AIPERF_BUILD_SOURCE_ROOT"
    assert watch in build
    assert build.index(watch) < build.index("source_stamps(")
    assert config["env"]["AIPERF_BUILD_SOURCE_ROOT"] == {
        "value": ".",
        "relative": True,
        "force": False,
    }
    watches = support.split("pub fn watched_paths", 1)[1].split(
        "pub fn lockfile_identity", 1
    )[0]
    for path in (
        "crates/aiperf/build.rs",
        "Cargo.toml",
        "Cargo.lock",
        ".cargo",
    ):
        assert f'root.join("{path}")' in watches
    # Build output and VCS state are never walked or watched, and the dev-only
    # packages left out are derived from the closure (never a dev-dependency
    # table), not hard-coded.
    assert 'name == ".git"' in support
    assert "fn dev_only_packages(" in support
    # Outside the shipped packages only the tracked `.gitignore` files apply,
    # identically on every host and in a gitless copy.
    for option in (
        ".git_ignore(true)",
        ".git_global(false)",
        ".git_exclude(false)",
        ".require_git(false)",
        ".ignore(false)",
        ".parents(false)",
    ):
        assert option in support, option
    assert "mock-server" not in support.split("#[cfg(test)]")[0]
    assert "test-support" not in support.split("#[cfg(test)]")[0]
    tables = support.split("const SHIPPED_DEPENDENCY_TABLES", 1)[1].split("];", 1)[0]
    assert '"dependencies"' in tables
    assert '"build-dependencies"' in tables
    assert "dev" not in tables
    assert manifest["build-dependencies"]["toml"] == {"workspace": True}
    assert manifest["build-dependencies"]["blake3"] == {"workspace": True}
    assert "toml::Value" in support
    assert "symlink_metadata" in support
    assert "canonicalize" in support
    # Bounded, single-handle manifest read: the type comes from the open handle,
    # so there is no check-then-use window, and the read is capped.
    assert "MAX_MANIFEST_BYTES" in support
    assert ".read_to_string(&mut text)" in support
    assert "fs::read_to_string" not in support


# The rejection behaviour lives in Rust, where it can actually run the validator.
# This list is the contract that the Rust suite still proves it.
REJECTION_TESTS = (
    "absent_root_selects_unavailable_stamps_without_discovery",
    "supplied_root_errors_never_become_unavailable_stamps",
    "owning_root_selects_recognized_stamps_and_watches",
    "malformed_and_foreign_roots_fail_without_discovery",
    "exact_package_membership_is_required",
    "required_entries_must_exist_with_the_exact_kind",
    "root_required_entry_and_caller_symlink_routes_are_rejected",
    "non_utf8_roots_and_source_paths_cannot_be_recognized",
)


def seam_inputs():
    return (
        # The stamping half of the build script; `build.rs` also embeds Git
        # metadata, which legitimately resolves paths from the working directory.
        (OWNER / "build_identity.rs").read_text(),
        (OWNER / "build_support.rs").read_text(),
        tomllib.loads((ROOT / ".cargo/config.toml").read_text()),
        tomllib.loads((OWNER / "Cargo.toml").read_text()),
    )


class DistributedBuildRootSourceTests(unittest.TestCase):
    def test_explicit_root_seam_and_full_watch_surface(self):
        assert_root_seam(*seam_inputs())

    def test_discovery_watch_config_and_parser_regressions_are_rejected(self):
        build, support, config, manifest = seam_inputs()
        assert_root_seam(build, support, config, manifest)
        mutations = [
            (build + "\nfn workspace_root() {}", support, config, manifest),
            (build + "\nmanifest.ancestors();", support, config, manifest),
            (build + '\nmanifest.join("../..");', support, config, manifest),
            (
                build.replace("cargo:rerun-if-env-changed=", "removed="),
                support,
                config,
                manifest,
            ),
            (build, support, {"env": {}}, manifest),
            (build, support, config, {**manifest, "build-dependencies": {}}),
        ]
        mutations.append(
            (
                build,
                support.replace(
                    '"dependencies", "build-dependencies"',
                    '"dependencies", "dev-dependencies", "build-dependencies"',
                    1,
                ),
                config,
                manifest,
            )
        )
        for path in (
            "crates/aiperf/build.rs",
            "Cargo.toml",
            "Cargo.lock",
            ".cargo",
        ):
            mutations.append(
                (
                    build,
                    support.replace(f'        root.join("{path}"),', "", 1),
                    config,
                    manifest,
                )
            )
        for index, args in enumerate(mutations):
            with (
                self.subTest(mutation=index),
                self.assertRaises((AssertionError, KeyError)),
            ):
                assert_root_seam(*args)

    def test_build_script_wires_the_stamp_and_engine_has_none(self):
        build = (OWNER / "build.rs").read_text()
        assert "mod build_identity;" in build
        assert "mod build_support;" in build
        assert "build_identity::emit();" in build
        main = (OWNER / "src/main.rs").read_text()
        assert '"/aiperf_build_identity.rs"' in main
        assert "build_identity::install();" in main
        # The engine library must not stamp: a stamp there recompiles the engine
        # and every dependent on each workspace source edit.
        engine = ROOT / "crates/engine"
        assert not (engine / "build.rs").exists()
        assert "build-dependencies" not in tomllib.loads(
            (engine / "Cargo.toml").read_text()
        )

    def test_rust_rejection_coverage_is_still_present(self):
        """This file cannot run the validator; make its loss visible here anyway.

        The source controls above are text guards, so on their own they would keep
        passing if the Rust suite that actually exercises the rejection paths were
        deleted or renamed. That suite is the only place rejection is proven
        (``cargo`` is not available to this file), so index it: a missing or
        renamed case fails here instead of disappearing quietly.
        """
        source = (OWNER / "tests/integration/build_identity.rs").read_text()
        # Match the `#[test]` attribute too: a case without its attribute still
        # has its `fn name(`, so a name-only check would pass while the case
        # does not run.
        missing = [
            name
            for name in REJECTION_TESTS
            if not re.search(rf"#\[test\]\s+fn {name}\(", source)
        ]
        assert missing == [], f"Rust rejection coverage disappeared: {missing}"
        # The rejection cases must exercise the real validator, not a stub.
        assert "owning_source_root(" in source
        assert "source_stamps(" in source


def rust_package_dir(path: Path) -> bool:
    """Whether `path` lies in a directory holding a Rust package manifest."""
    for parent in path.parents:
        manifest = ROOT / parent / "Cargo.toml"
        if parent != Path(".") and manifest.is_file():
            return "[package]" in manifest.read_text()
    return False


class IgnoredTrackedFileGuardTests(unittest.TestCase):
    def test_no_tracked_file_outside_rust_packages_is_gitignored(self):
        """The build identity applies `.gitignore` outside the shipped packages.

        A tracked file there that the ignore rules match would silently drop
        out of the distributed-join source identity, so none may exist. Inside
        Rust package directories ignore rules are not applied (tracked but
        ignored compiled sources exist there), so those are allowed.

        The exemption is every Rust package directory, a superset of the
        shipped closure the build script computes: it also exempts the
        dev-only packages, which the identity leaves out whole, and any other
        package fixture. Computing the exact closure here would need Cargo.
        """
        if shutil.which("git") is None:
            self.skipTest("git is not available")
        inside = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--is-inside-work-tree"],
            capture_output=True,
            text=True,
            check=False,
        )
        if inside.returncode != 0 or inside.stdout.strip() != "true":
            self.skipTest("not a git checkout")
        listed = subprocess.run(
            # Exactly the build script's rules: the `.gitignore` files only,
            # never `info/exclude` or a global excludes file.
            [
                "git",
                "-C",
                str(ROOT),
                "ls-files",
                "-ci",
                "--exclude-per-directory=.gitignore",
                "-z",
            ],
            capture_output=True,
            check=True,
        ).stdout.decode()
        offenders = [
            path
            for path in listed.split("\0")
            if path and not rust_package_dir(Path(path))
        ]
        assert offenders == [], (
            f"tracked but gitignored outside Rust packages: {offenders}"
        )


if __name__ == "__main__":
    unittest.main()
