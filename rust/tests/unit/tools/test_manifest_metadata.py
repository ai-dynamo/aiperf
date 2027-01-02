# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for workspace manifest metadata.

Two properties are load-bearing for the workspace:

- every member manifest carries a non-empty ``description``. Generated package
  listings read it, so a package without one would produce a blank entry;
- every member manifest carries a ``publish`` setting that resolves to
  ``false``. Cargo's default for an absent ``publish`` is "publishable", so a
  manifest that simply forgets the line would publish to crates.io by accident.

Both are checked against the real workspace and against fixtures that make each
check fail, so the check is proven to bite rather than merely to pass.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path

from tools.workspace_packages import discover_workspace_packages

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load(path: Path) -> dict[str, object]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def resolved_publish(
    package: Mapping[str, object], workspace_publish: object
) -> object:
    """Cargo's effective ``publish`` value for one ``[package]`` table.

    Returns the literal ``publish`` value, or the workspace's
    ``workspace.package.publish`` when the manifest inherits it with
    ``publish.workspace = true``. ``None`` means the key is absent, which Cargo
    treats as publishable — the case this check exists to catch.
    """
    publish = package.get("publish")
    if publish is None:
        return None
    if isinstance(publish, Mapping):
        if publish.get("workspace") is True:
            return workspace_publish
        return None
    return publish


def metadata_violations(root: Path) -> list[str]:
    """Every workspace manifest missing a description or a false publish.

    Reads the manifests ``discover_workspace_packages`` reports as visible to
    the policy gate (discovered packages plus declared members, minus
    ``workspace.exclude``), so a member that lives outside ``crates/`` is
    covered too.
    """
    root = root.resolve()
    root_manifest = _load(root / "Cargo.toml")
    workspace = root_manifest.get("workspace")
    workspace_publish: object = None
    if isinstance(workspace, Mapping):
        workspace_package = workspace.get("package")
        if isinstance(workspace_package, Mapping):
            workspace_publish = workspace_package.get("publish")

    violations: list[str] = []
    package_set = discover_workspace_packages(root)
    for manifest_path, name in sorted(
        package_set.workspace_manifests().items(), key=lambda item: item[1]
    ):
        package = _load(manifest_path).get("package")
        if not isinstance(package, Mapping):
            continue
        relative = manifest_path.relative_to(root)
        description = package.get("description")
        if not (isinstance(description, str) and description.strip()):
            violations.append(
                f"package '{name}' at {relative} has no non-empty description"
            )
        if resolved_publish(package, workspace_publish) is not False:
            violations.append(
                f"package '{name}' at {relative} has no publish setting that "
                f"resolves to false"
            )
    return violations


# --- real workspace ---------------------------------------------------------


def test_every_workspace_manifest_has_description_and_false_publish() -> None:
    """The real tree satisfies both metadata rules.

    The discovery guard is deliberate: if ``discover_workspace_packages`` ever
    returned nothing, ``metadata_violations`` would pass vacuously and this gate
    would report green while checking no manifest at all.
    """
    package_set = discover_workspace_packages(REPO_ROOT)
    members = package_set.member_manifests - package_set.excluded_manifests
    assert members, "workspace discovery found no member manifests"
    assert members <= set(package_set.workspace_manifests()), (
        "discovery missed a declared member manifest"
    )

    assert metadata_violations(REPO_ROOT) == []


# --- fixtures ---------------------------------------------------------------


def write(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")


def write_workspace(repo: Path, *, workspace_publish: str = "false") -> None:
    write(
        repo / "Cargo.toml",
        "[workspace]\n"
        'members = ["crates/alpha"]\n'
        "\n"
        "[workspace.package]\n"
        f"publish = {workspace_publish}\n",
    )


def write_crate(repo: Path, *, description: str | None, publish: str | None) -> None:
    manifest = '[package]\nname = "aiperf-alpha"\nversion = "0.1.0"\nedition = "2024"\n'
    if description is not None:
        manifest += f'description = "{description}"\n'
    if publish is not None:
        manifest += f"{publish}\n"
    write(repo / "crates" / "alpha" / "Cargo.toml", manifest)


def test_fixture_with_description_and_inherited_false_publish_passes(
    tmp_path: Path,
) -> None:
    write_workspace(tmp_path)
    write_crate(
        tmp_path, description="A fixture crate.", publish="publish.workspace = true"
    )

    assert metadata_violations(tmp_path) == []


def test_fixture_without_description_fails(tmp_path: Path) -> None:
    write_workspace(tmp_path)
    write_crate(tmp_path, description=None, publish="publish.workspace = true")

    violations = metadata_violations(tmp_path)

    assert any("description" in violation for violation in violations), violations


def test_fixture_without_publish_fails(tmp_path: Path) -> None:
    """An absent ``publish`` is Cargo's publishable default, so it must fail."""
    write_workspace(tmp_path)
    write_crate(tmp_path, description="A fixture crate.", publish=None)

    violations = metadata_violations(tmp_path)

    assert any("publish" in violation for violation in violations), violations


def test_fixture_with_publish_true_fails(tmp_path: Path) -> None:
    write_workspace(tmp_path)
    write_crate(tmp_path, description="A fixture crate.", publish="publish = true")

    violations = metadata_violations(tmp_path)

    assert any("publish" in violation for violation in violations), violations


def test_fixture_inheriting_a_true_workspace_publish_fails(tmp_path: Path) -> None:
    """``publish.workspace = true`` is only safe when the workspace says false."""
    write_workspace(tmp_path, workspace_publish="true")
    write_crate(
        tmp_path, description="A fixture crate.", publish="publish.workspace = true"
    )

    violations = metadata_violations(tmp_path)

    assert any("publish" in violation for violation in violations), violations


def test_fixture_with_a_registry_list_fails(tmp_path: Path) -> None:
    """A registry allowlist is a publish setting, but not a false one."""
    write_workspace(tmp_path)
    write_crate(
        tmp_path,
        description="A fixture crate.",
        publish='publish = ["some-registry"]',
    )

    violations = metadata_violations(tmp_path)

    assert any("publish" in violation for violation in violations), violations
