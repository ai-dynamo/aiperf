# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Selector gate red/green fixtures: one per rule, without Cargo."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools import check_package_selectors as gate

CORE_MANIFEST = """\
[package]
name = "aiperf-core"
version = "0.1.0"

[features]
default = []
test-support = []
"""

ACCURACY_MANIFEST = """\
[package]
name = "aiperf-accuracy"
version = "0.1.0"
autobins = false

[features]
test-support = []

[dependencies]
serde = { version = "1", optional = true }

[[bin]]
name = "declared"
path = "tools/declared.rs"
"""


def write(root: Path, relative: str, text: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def workspace(root: Path) -> Path:
    """Two members, each with a lib and an `integration` test target."""
    write(
        root,
        "Cargo.toml",
        '[workspace]\nmembers = ["crates/core", "crates/accuracy"]\nresolver = "3"\n',
    )
    write(
        root,
        "Cargo.lock",
        "version = 4\n"
        '[[package]]\nname = "aiperf-core"\nversion = "0.1.0"\n'
        '[[package]]\nname = "aiperf-accuracy"\nversion = "0.1.0"\n'
        '[[package]]\nname = "sha2"\nversion = "0.10.0"\n',
    )
    write(root, "crates/core/Cargo.toml", CORE_MANIFEST)
    write(
        root,
        "crates/core/src/lib.rs",
        "pub mod protocol;\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn smoke() {}\n}\n",
    )
    write(
        root,
        "crates/core/src/protocol.rs",
        "pub mod runner_v2;\n",
    )
    write(
        root,
        "crates/core/src/protocol/runner_v2.rs",
        "#[test]\nfn request_round_trips() {}\n",
    )
    write(
        root,
        "crates/core/tests/integration.rs",
        '#[path = "integration/clock.rs"]\nmod clock_integration;\n'
        "mod inline_suite {\n    mod nested;\n}\n",
    )
    write(
        root,
        "crates/core/tests/integration/clock.rs",
        "#[test]\nfn sleep_ns_waits_at_least_requested() {}\n",
    )
    write(
        root,
        "crates/core/tests/inline_suite/nested.rs",
        "#[test]\nfn nested_case() {}\n",
    )
    write(root, "crates/accuracy/Cargo.toml", ACCURACY_MANIFEST)
    write(root, "crates/accuracy/src/lib.rs", "pub mod graders;\n")
    write(root, "crates/accuracy/src/graders.rs", "#[test]\nfn grade() {}\n")
    write(root, "crates/accuracy/tests/integration.rs", "mod graders_suite;\n")
    write(
        root,
        "crates/accuracy/tests/graders_suite.rs",
        "#[test]\nfn a_grader() {}\n",
    )
    # Auto-discovered targets: a flat `src/bin` file, a directory bin with
    # `main.rs`, and one example and one bench. `aiperf-accuracy` sets
    # `autobins = false`, so only its declared `[[bin]]` is a target and the
    # sibling `src/bin/ignored.rs` is not.
    write(root, "crates/core/src/bin/probe.rs", "fn main() {}\n")
    write(root, "crates/core/src/bin/worker/main.rs", "fn main() {}\n")
    write(root, "crates/core/examples/sample.rs", "fn main() {}\n")
    write(root, "crates/core/benches/throughput.rs", "fn main() {}\n")
    write(root, "crates/accuracy/src/bin/ignored.rs", "fn main() {}\n")
    write(root, "crates/accuracy/tools/declared.rs", "fn main() {}\n")
    makefile(root, "cargo metadata --format-version 1")
    return root


def makefile(root: Path, recipe: str, prelude: str = "") -> None:
    write(root, "Makefile", f"{prelude}target:\n\t{recipe}\n")


def kinds(root: Path) -> list[tuple[str, str]]:
    return [(finding.kind, finding.text) for finding in gate.check(root)]


@pytest.mark.parametrize(
    "inline",
    [
        "mod kube { pub use aiperf_cli::kube::deployment; }\n",
        # A closing brace on a line of its own holds no `mod` or `path`
        # substring; skipping it would leave the later declarations inside
        # the inline module.
        "mod kube {\n    pub fn x() {\n        let a = 1;\n    }\n}\n",
    ],
)
def test_inline_module_closes_before_later_modules(tmp_path: Path, inline: str) -> None:
    path = write(
        tmp_path,
        "integration.rs",
        inline
        + '#[path = "integration/agent_retry_schema.rs"]\n'
        + "mod agent_retry_schema;\n"
        + "mod later;\n",
    )
    assert gate.ModuleIndex._parse(path, True).mods.keys() == {
        "kube",
        "agent_retry_schema",
        "later",
    }


def test_empty_workspace_is_not_a_vacuous_pass(tmp_path: Path) -> None:
    write(tmp_path, "Cargo.toml", "[workspace]\nmembers = []\n")
    with pytest.raises(gate.WorkspaceError, match="no workspace packages"):
        gate.scan(tmp_path)


def test_no_scanned_automation_is_not_a_vacuous_pass(tmp_path: Path) -> None:
    workspace(tmp_path)
    (tmp_path / "Makefile").unlink()
    with pytest.raises(gate.WorkspaceError, match="no automation commands scanned"):
        gate.scan(tmp_path)


def test_no_examined_selector_is_not_a_vacuous_pass(tmp_path: Path) -> None:
    workspace(tmp_path)
    with pytest.raises(gate.WorkspaceError, match="no package selectors examined"):
        gate.scan(tmp_path)


GREEN_RECIPES = [
    "cargo test -p aiperf-core --test integration",
    "cargo test --workspace --exclude aiperf-accuracy --no-fail-fast",
    "cargo test -p aiperf-accuracy -p aiperf-core --features aiperf-accuracy/test-support",
    "cargo test -p aiperf-accuracy --features serde",
    "cargo test -p aiperf-core -Ftest-support",
    "cargo test -p aiperf-core --bin probe",
    "cargo test -p aiperf-core --bin worker",
    "cargo test -p aiperf-core --example sample",
    "cargo test -p aiperf-core --bench throughput",
    "cargo test -p aiperf-accuracy --bin declared",
    "cargo test -p aiperf-core --lib -- protocol::runner_v2::request_round_trips",
    "cargo test -p aiperf-core --test integration -- --exact clock_integration::sleep_ns_waits_at_least_requested",
    "cargo test -p aiperf-core --test integration inline_suite::nested::nested_case",
    "cargo test -p aiperf-core --lib -- tests::",
    "cargo build -p sha2",
    "python3 tools/cargo_test_suites.py --suite clock_integration --suite inline_suite::nested -- cargo test -p aiperf-core --test integration",
    "cargo test -p $(PACKAGE) --features $(FEATURES) -- unknown_module::x && cargo test -p aiperf-core --lib",
]


@pytest.mark.parametrize("recipe", GREEN_RECIPES)
def test_live_selectors_pass(tmp_path: Path, recipe: str) -> None:
    makefile(workspace(tmp_path), recipe)
    assert gate.check(tmp_path) == []


def test_sibling_after_inline_module_resolves_at_the_target_root(
    tmp_path: Path,
) -> None:
    """An ordinary closing brace still closes the inline module scope."""
    workspace(tmp_path)
    write(
        tmp_path,
        "crates/core/tests/integration.rs",
        "mod inline_suite {\n    #[test]\n    fn nested_case() {}\n}\nmod sibling_suite;\n",
    )
    write(
        tmp_path,
        "crates/core/tests/sibling_suite.rs",
        "#[test]\nfn sibling_case() {}\n",
    )
    makefile(
        tmp_path,
        "python3 tools/cargo_test_suites.py --suite sibling_suite -- "
        "cargo test -p aiperf-core --test integration && "
        "cargo test -p aiperf-core --test integration sibling_suite::sibling_case",
    )
    assert gate.check(tmp_path) == []

    makefile(
        tmp_path,
        "python3 tools/cargo_test_suites.py --suite missing_suite -- "
        "cargo test -p aiperf-core --test integration && "
        "cargo test -p aiperf-core --test integration missing_suite::missing_case",
    )
    findings = kinds(tmp_path)
    assert len(findings) == 2
    assert set(findings) == {
        ("suite", "missing_suite"),
        ("filter", "missing_suite::missing_case"),
    }


@pytest.mark.parametrize(
    ("recipe", "expected"),
    [
        # Rule 1: -p / --package / --exclude name a member.
        ("cargo test -p aiperf-fsio --lib", [("package", "aiperf-fsio")]),
        ("cargo clippy --package aiperf-gone", [("package", "aiperf-gone")]),
        (
            "cargo test --workspace --exclude aiperf-clock-runtime",
            [("exclude", "aiperf-clock-runtime")],
        ),
        # Rule 2: --test exists in the selected package; ambiguous without -p.
        ("cargo test -p aiperf-core --test e2e", [("test-target", "e2e")]),
        ("cargo test --test integration", [("test-ambiguous", "integration")]),
        # Rule 3: --bin/--example/--bench names a target of the selection.
        ("cargo test -p aiperf-core --bin gone", [("target", "gone")]),
        ("cargo test -p aiperf-core --example gone", [("target", "gone")]),
        ("cargo test -p aiperf-core --bench gone", [("target", "gone")]),
        # `autobins = false` turns auto discovery off for that package, so the
        # sibling `src/bin/ignored.rs` is not a target.
        ("cargo test -p aiperf-accuracy --bin ignored", [("target", "ignored")]),
        # Rule 3: --suite resolves in the selected target (heuristic).
        (
            "python3 tools/cargo_test_suites.py --suite clock_gone -- cargo test -p aiperf-core --test integration",
            [("suite", "clock_gone")],
        ),
        (
            "python3 tools/cargo_test_suites.py --suite protocol::runner_v3 -- cargo test -p aiperf-core --lib",
            [("suite", "protocol::runner_v3")],
        ),
        # Rule 4: every --features entry is defined by the selection.
        (
            "cargo test -p aiperf-core --features test-support,full",
            [("feature", "full")],
        ),
        (
            "cargo test -p aiperf-core --features aiperf-accuracy/test-support",
            [("feature", "aiperf-accuracy/test-support")],
        ),
        # The attached short form is the same selector: Cargo accepts `-Ffull`.
        ("cargo test -p aiperf-core -Ffull", [("feature", "full")]),
        # Rule 6: a bare `::` filter whose first segment names no module.
        (
            "cargo test -p aiperf-core --lib -- fsio::windows_nt::tests",
            [("filter", "fsio::windows_nt::tests")],
        ),
    ],
)
def test_each_rule_reports_its_stale_selector(
    tmp_path: Path, recipe: str, expected: list[tuple[str, str]]
) -> None:
    makefile(workspace(tmp_path), recipe)
    assert kinds(tmp_path) == expected


def test_auto_target_discovery_matches_the_cargo_layouts(tmp_path: Path) -> None:
    """A target needs no manifest table: Cargo's layouts are discovered.

    `src/bin/<name>.rs`, `src/bin/<name>/main.rs`, `examples/<name>.rs` and
    `benches/<name>.rs` are targets. `autobins = false` turns that off for one
    package only, so its declared `[[bin]]` survives while the sibling auto bin
    does not.
    """
    workspace(tmp_path)
    packages = gate.load_workspace(tmp_path).packages
    assert set(packages["aiperf-core"].targets["bin"]) == {"probe", "worker"}
    assert set(packages["aiperf-core"].targets["example"]) == {"sample"}
    assert set(packages["aiperf-core"].targets["bench"]) == {"throughput"}
    assert set(packages["aiperf-accuracy"].targets["bin"]) == {"declared"}


def test_the_ambiguity_rule_counts_every_test_selector_it_classifies(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A clean ambiguity check is visible in `checked`, not only in a finding.

    An explicit `-p` caps the selection, so it cannot over-select; the rule still
    classified that `--test`, and the report must show the rule ran. Counting
    only the implicit case left a clean run printing `test-ambiguous: 0`, which
    is indistinguishable from the rule never running at all.
    """
    makefile(workspace(tmp_path), "cargo test --test integration")
    assert gate.main(["--root", str(tmp_path), "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["checked"]["test-ambiguous"] == 1
    assert report["counts"]["test-ambiguous"] == 1

    makefile(tmp_path, "cargo test -p aiperf-core --test integration")
    assert gate.main(["--root", str(tmp_path), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["checked"]["test-ambiguous"] == 1
    assert report["counts"]["test-ambiguous"] == 0


def test_silent_zero_test_filter_is_reported(tmp_path: Path) -> None:
    """The SILENT case: libtest exits 0 running zero tests, so only the gate sees it.

    A filter such as `config_validate::` that names no module of the integration
    harness still exits 0 having run nothing.
    """
    # The workspace is the native tree; workflows live at the repository root.
    root = tmp_path / "rust"
    workspace(root)
    write(
        tmp_path,
        ".github/workflows/ci.yml",
        "jobs:\n  t:\n    steps:\n      - run: |\n"
        "          cargo test -p aiperf-core --test integration --locked config_validate::\n",
    )
    [finding] = gate.check(root)
    assert finding.kind == "filter"
    assert finding.consequence == "silent"
    assert finding.heuristic
    assert finding.file == ".github/workflows/ci.yml"
    assert finding.line == 5
    assert "libtest exits 0" in finding.reason


def test_profile_package_tables_name_members_or_locked_packages(tmp_path: Path) -> None:
    workspace(tmp_path)
    write(
        tmp_path,
        ".cargo/config.toml",
        "[profile.test]\ndebug = 1\n\n"
        "[profile.test.package.aiperf-core]\nopt-level = 2\n\n"
        "[profile.test.package.sha2]\nopt-level = 2\n\n"
        '[profile.test.package."*"]\nopt-level = 0\n\n'
        "[profile.test.package.aiperf-report-io]\nopt-level = 2\n",
    )
    [finding] = gate.check(tmp_path)
    assert (finding.file, finding.line, finding.kind, finding.text) == (
        ".cargo/config.toml",
        13,
        "profile-package",
        "aiperf-report-io",
    )
    assert finding.consequence == "silent"


def test_dockerfile_selectors_are_state_checked(tmp_path: Path) -> None:
    """The image build's `-p` is a selector; a package not in the workspace fails here.

    The Dockerfile is read as shell text, so an unresolved build argument
    (`--profile "${CARGO_BUILD_PROFILE}"`) is skipped rather than guessed at,
    while the literal package name after it is still checked.
    """
    workspace(tmp_path)
    write(
        tmp_path,
        "Dockerfile",
        'FROM scratch\nRUN cargo build --locked --profile "${CARGO_BUILD_PROFILE}" '
        "-p aiperf-core \\\n    && mkdir -p /out\n",
    )
    assert gate.check(tmp_path) == []
    assert gate.scan(tmp_path)[1]["package"] == 1

    write(
        tmp_path,
        "Dockerfile",
        "FROM scratch\nRUN cargo build --locked --release -p aiperf-mock-server\n",
    )
    [finding] = gate.check(tmp_path)
    assert (finding.file, finding.line, finding.kind, finding.text) == (
        "Dockerfile",
        2,
        "package",
        "aiperf-mock-server",
    )


def test_pyproject_maturin_manifest_path_names_a_member(tmp_path: Path) -> None:
    """The wheel build's manifest path is a selector, not free text.

    A path that still resolves but names no workspace member is reported too:
    member scoping is the rule, not file existence.
    """
    workspace(tmp_path)
    write(
        tmp_path,
        "pyproject.toml",
        '[tool.maturin]\nmanifest-path = "crates/core/Cargo.toml"\n',
    )
    assert gate.check(tmp_path) == []
    assert gate.scan(tmp_path)[1]["manifest"] == 1

    write(
        tmp_path,
        "outside/Cargo.toml",
        '[package]\nname = "outside"\nversion = "0.1.0"\n',
    )
    write(
        tmp_path,
        "pyproject.toml",
        '[tool.maturin]\nmanifest-path = "outside/Cargo.toml"\n',
    )
    [finding] = gate.check(tmp_path)
    assert (finding.file, finding.line, finding.kind, finding.text) == (
        "pyproject.toml",
        2,
        "manifest",
        "outside/Cargo.toml",
    )

    write(
        tmp_path,
        "pyproject.toml",
        '[tool.maturin]\nmanifest-path = "crates/gone/Cargo.toml"\n',
    )
    [finding] = gate.check(tmp_path)
    assert (finding.kind, finding.text) == ("manifest", "crates/gone/Cargo.toml")


def test_make_expansion_attributes_suites_to_their_definition(tmp_path: Path) -> None:
    """Suites in a `$(call)` argument or a conditional variable are still selectors."""
    workspace(tmp_path)
    write(
        tmp_path,
        "Makefile",
        "CARGO ?= cargo\n"
        "PACKAGE ?=\n"
        "suite_test = tools/cargo_test_suites.py $(foreach suite,$(1),--suite $(suite))"
        " -- $(CARGO) test -p aiperf-core --test integration\n"
        "linux_suites = $(if $(filter Linux,$(OS)),--suite clock_integration \\\n"
        "\t--suite linux_gone)\n"
        "a:\n"
        "\t$(call suite_test,clock_integration inline_gone)\n"
        "b:\n"
        "\tpython3 tools/cargo_test_suites.py $(linux_suites) -- $(CARGO) test -p aiperf-core --test integration\n"
        "c:\n"
        "\t$(CARGO) test $(if $(strip $(PACKAGE)),-p $(PACKAGE),--workspace) --no-fail-fast\n",
    )
    found = {(f.kind, f.text, f.line) for f in gate.check(tmp_path)}
    assert found == {("suite", "inline_gone", 7), ("suite", "linux_gone", 5)}


def test_an_angular_placeholder_is_not_read_as_a_selector(tmp_path: Path) -> None:
    """`cargo test --test <name>` in prose is a template, not a stale target.

    A tool docstring can document standalone-test registration with that
    placeholder. The redirect scanner must not consume `<name>` as a redirect
    target and report the next prose word (`still`) as a target name. A literal
    stale selector beside the placeholder must still be reported, so the
    scanner cannot pass by dropping the whole docstring.
    """
    workspace(tmp_path)
    write(
        tmp_path,
        "tools/prose.py",
        '"""cargo test --test <name> still selects exactly that binary.\n\n'
        "    cargo test -p aiperf-old --lib\n"
        '"""\n',
    )
    assert {(finding.kind, finding.text) for finding in gate.check(tmp_path)} == {
        ("package", "aiperf-old")
    }


def test_python_argv_lists_and_docstrings_are_scanned(tmp_path: Path) -> None:
    workspace(tmp_path)
    write(
        tmp_path,
        "tools/producer.py",
        '"""Usage:\n\n    cargo test -p aiperf-old --lib\n"""\n'
        "BUILD = (\n"
        '    "cargo",\n'
        '    "test",\n'
        '    "-p",\n'
        '    "aiperf-core",\n'
        '    "--test",\n'
        '    "e2e",\n'
        ")\n"
        'DYNAMIC = ["cargo", "test", "-p", PACKAGE, "--test", "anything"]\n',
    )
    found = {(f.kind, f.text, f.line) for f in gate.check(tmp_path)}
    assert found == {("package", "aiperf-old", 3), ("test-target", "e2e", 11)}


def test_cli_modes_and_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    makefile(workspace(tmp_path), "cargo test -p aiperf-fsio --lib")
    assert gate.main(["--root", str(tmp_path)]) == 1
    line = capsys.readouterr().out.strip()
    assert (
        line == "Makefile:2: package: aiperf-fsio -> no workspace member has this name"
    )

    assert gate.main(["--root", str(tmp_path), "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["counts"]["package"] == 1
    assert report["checked"]["package"] == 1
    assert report["findings"][0]["consequence"] == "loud"

    assert gate.main(["--root", str(tmp_path), "--markdown"]) == 1
    assert "## Most dangerous (1)" in capsys.readouterr().out

    makefile(tmp_path, "cargo test -p aiperf-core --lib")
    assert gate.main(["--root", str(tmp_path), "--check"]) == 0


def test_unreadable_workspace_fails_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write(tmp_path, "Cargo.toml", "[workspace\n")
    assert gate.main(["--root", str(tmp_path)]) == 2
    assert "check_package_selectors" in capsys.readouterr().err


def test_rust_usage_comments_name_declared_targets(tmp_path: Path) -> None:
    """A crate move that prefixes a target leaves `--bench old` usage comments stale.

    Doc and line comments in `crates/**/*.rs` are checked; a live name, a
    `<placeholder>`, and a string literal in code are not findings.
    """
    workspace(tmp_path)
    makefile(tmp_path, "cargo test -p aiperf-core --lib")
    write(
        tmp_path,
        "crates/core/benches/throughput.rs",
        "//! Run with `cargo bench -p aiperf-core --bench throughput`.\n"
        "//! Old: `cargo bench -p aiperf-core --bench render`.\n"
        "//! Template: `cargo bench --bench <name>`.\n"
        "/// cargo run -p aiperf-core\n"
        "///   --release --example=gone_example -- --self-test\n"
        "    // cargo run --example sample\n"
        'const S: &str = "--bench not_a_comment";\n'
        "fn main() {}\n",
    )
    found = {(f.kind, f.text, f.file, f.line) for f in gate.check(tmp_path)}
    assert found == {
        ("doc-target", "render", "crates/core/benches/throughput.rs", 2),
        ("doc-target", "gone_example", "crates/core/benches/throughput.rs", 5),
    }
    assert gate.scan(tmp_path)[1]["doc-target"] == 4


def test_comment_lines_are_not_selectors(tmp_path: Path) -> None:
    # The workspace is the native tree; workflows live at the repository root.
    root = tmp_path / "rust"
    workspace(root)
    write(
        tmp_path,
        ".github/workflows/ci.yml",
        "# comment: cargo test -p aiperf-fsio\n"
        "jobs:\n  t:\n    steps:\n      - run: cargo test -p aiperf-core # not -p aiperf-x\n",
    )
    assert gate.check(root) == []
