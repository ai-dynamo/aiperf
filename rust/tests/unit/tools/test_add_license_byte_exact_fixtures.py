# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The add-license hook must leave byte-exact vendored corpora alone.

``tools/add_copyright.py`` prepends an SPDX header to Markdown and YAML files.
The vendored PinchBench corpora are upstream bytes. ``decode_pinch_task_file``
(``crates/workloads/src/input/graph_input.rs``) strips YAML frontmatter only when a
task Markdown begins with ``---\\n``; a prepended ``<!--`` comment makes the
decoder parse the whole document as YAML, so the corpus cannot be staged at all.

The license hook's exclusion is the only thing standing between a corpus and
that corruption. This test discovers every ``recorded_agent_replay`` corpus by
directory name rather than hard-coding one path, so a third corpus added under
that tree is covered without editing this file. It fails if an exclusion is
removed, and it fails if someone "repairs" a header by editing a corpus file
instead of restoring the vendored bytes.
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

from tools import add_copyright
from tools.repo_layout import REPO_ROOT as REPOSITORY_ROOT
from tools.workspace_packages import discover_workspace_packages

REPO_ROOT = Path(__file__).resolve().parents[3]

# Discovered by directory name, not by full path, so a third corpus is covered.
CORPUS_DIR_NAME = "recorded_agent_replay"

# Documents whose leading bytes matter: a prepended comment breaks YAML
# frontmatter detection (``.md``/``.yml``) and changes hash-pinned bytes. A
# ``.py`` or ``.sh`` header is a syntactically valid comment, so those suffixes
# are deliberately not covered here.
CORPUS_SUFFIXES = frozenset({".md", ".yml", ".yaml"})

# Stable content identities for the two hash-pinned corpora. The graph replay
# corpus has the same top-level directory name but contains neither marker, so
# it cannot make either lookup ambiguous. Owners come from the approved map;
# package names, topic paths and package-internal fixture layouts may all move.
KNOWN_CORPUS_IDENTITIES = (
    ("aiperf", Path("pinch_task_pack")),
    ("workloads", Path("benchmark/pinchbench")),
)


def known_corpus_roots(root: Path | None = None) -> frozenset[str]:
    """Resolve the known corpora through each package's declared owner."""
    root = REPO_ROOT if root is None else root
    document = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
    declared_owners = document["workspace"]["metadata"]["aiperf"]["owners"]
    discovered = discover_workspace_packages(root)
    assert not discovered.errors, discovered.errors
    manifests = discovered.workspace_manifests()
    resolved: set[str] = set()
    for owner, marker in KNOWN_CORPUS_IDENTITIES:
        candidates: set[Path] = set()
        for manifest, package in manifests.items():
            declared = declared_owners.get(package)
            owners = {declared} if isinstance(declared, str) else set(declared or [])
            if owner not in owners:
                continue
            candidates.update(
                path
                for path in manifest.parent.glob(f"**/{CORPUS_DIR_NAME}")
                if path.is_dir() and (path / marker).is_dir()
            )
        assert len(candidates) == 1, (
            f"expected one {CORPUS_DIR_NAME} corpus containing {marker} in an "
            f"{owner}-owned package, found {sorted(candidates)}"
        )
        corpus = candidates.pop()
        resolved.add(corpus.relative_to(root).as_posix())
    return frozenset(resolved)


# Asserted as a subset so discovery cannot pass vacuously if a corpus moves.
KNOWN_CORPORA = known_corpus_roots()


# The hook that licenses native files: a dedicated ``add-license-rust`` hook when
# the repository root also holds other products, otherwise ``add-license``.
LICENSE_HOOK_IDS = ("add-license-rust", "add-license")


def add_license_exclude() -> re.Pattern[str]:
    """The native license hook's exclusion pattern, as pre-commit applies it."""
    config = yaml.safe_load((REPOSITORY_ROOT / ".pre-commit-config.yaml").read_text())
    hooks = {hook["id"]: hook for repo in config["repos"] for hook in repo["hooks"]}
    for hook_id in LICENSE_HOOK_IDS:
        if hook_id in hooks:
            return re.compile(hooks[hook_id]["exclude"])
    raise AssertionError("no native add-license hook is configured")


def corpus_roots() -> list[Path]:
    """Every ``recorded_agent_replay`` corpus directory in the repository."""
    return sorted(
        path for path in REPO_ROOT.glob(f"crates/**/{CORPUS_DIR_NAME}") if path.is_dir()
    )


def corpus_files() -> list[Path]:
    """Corpus documents ``add_copyright`` would rewrite if the hook ran on them."""
    return sorted(
        path
        for root in corpus_roots()
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix in CORPUS_SUFFIXES
        and add_copyright.get_handler(str(path)) is not None
    )


def task_markdown_files() -> list[Path]:
    """Corpus task Markdown, whose first bytes the Pinch decoder requires."""
    return sorted(
        path
        for root in corpus_roots()
        for path in root.rglob("tasks/*.md")
        if path.is_file()
    )


def test_the_discovered_corpora_include_the_known_ones() -> None:
    """Guard against a vacuous pass if corpus discovery finds nothing."""
    found = {root.relative_to(REPO_ROOT).as_posix() for root in corpus_roots()}
    assert found >= KNOWN_CORPORA, (
        f"corpus discovery missed a known corpus: {sorted(KNOWN_CORPORA - found)}"
    )


def test_the_corpora_contain_files_the_hook_would_rewrite() -> None:
    """Guard against a vacuous exclusion: the corpora must be exposed."""
    handled = corpus_files()
    assert {path.suffix for path in handled} >= {".md", ".yml"}, (
        f"no handled corpus documents found; handled={handled}"
    )


@pytest.mark.parametrize(
    "path",
    corpus_files(),
    ids=lambda path: path.relative_to(REPO_ROOT).as_posix(),
)
def test_the_add_license_hook_excludes_every_handled_corpus_file(path: Path) -> None:
    # The hook runs from the repository root and sees repository-relative paths.
    relative = path.relative_to(REPOSITORY_ROOT).as_posix()
    assert add_license_exclude().search(relative), (
        f"{relative} is a byte-exact vendored corpus file; add-license would "
        "prepend an SPDX header and break both the pinned upstream bytes and "
        "the `---` frontmatter the Pinch task decoder requires"
    )


@pytest.mark.parametrize(
    "path",
    task_markdown_files(),
    ids=lambda path: path.relative_to(REPO_ROOT).as_posix(),
)
def test_task_markdown_still_opens_with_its_frontmatter_fence(path: Path) -> None:
    """The decoder only strips frontmatter from a document starting ``---\\n``."""
    assert path.read_text(encoding="utf-8").startswith("---\n"), (
        f"{path.relative_to(REPO_ROOT).as_posix()} does not start with `---`; "
        "a prepended header has corrupted it"
    )


def test_owner_mapped_corpora_survive_moves_and_modified_bytes_still_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A moved corpus remains discovered, and a prepended header remains fatal."""
    (tmp_path / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["crates/aiperf", "crates/workloads"]\n'
        "[workspace.metadata.aiperf.owners]\n"
        'aiperf = "aiperf"\n'
        'aiperf-workloads = "workloads"\n',
        encoding="utf-8",
    )
    for directory, package in (
        ("aiperf", "aiperf"),
        ("workloads", "aiperf-workloads"),
    ):
        manifest = tmp_path / "crates" / directory / "Cargo.toml"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(
            f'[package]\nname = "{package}"\nversion = "0.1.0"\nedition = "2024"\n',
            encoding="utf-8",
        )

    cli_corpus = (
        tmp_path / "crates/aiperf/fixtures/cli/recorded_agent_replay/pinch_task_pack"
    )
    input_corpus = (
        tmp_path
        / "crates/workloads/tests/input/fixtures/recorded_agent_replay"
        / "benchmark/pinchbench"
    )
    tasks: list[Path] = []
    for corpus in (cli_corpus, input_corpus):
        task = corpus / "tasks/task.md"
        task.parent.mkdir(parents=True)
        task.write_text("---\ntitle: pinned\n", encoding="utf-8")
        tasks.append(task)

    monkeypatch.setattr(sys.modules[__name__], "REPO_ROOT", tmp_path)
    expected = frozenset(
        {
            "crates/aiperf/fixtures/cli/recorded_agent_replay",
            "crates/workloads/tests/input/fixtures/recorded_agent_replay",
        }
    )
    assert known_corpus_roots() == expected
    assert {
        path.relative_to(tmp_path).as_posix() for path in corpus_roots()
    } == expected

    # The positive discovery above proves this failure is about the changed
    # bytes, not about an empty or stale corpus path after the move.
    tasks[1].write_text("<!-- SPDX header -->\n---\ntitle: pinned\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="does not start with `---`"):
        test_task_markdown_still_opens_with_its_frontmatter_fence(tasks[1])
