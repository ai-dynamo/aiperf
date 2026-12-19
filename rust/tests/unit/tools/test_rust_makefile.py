# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise toolbox command dispatch without compiling or running workloads."""

from __future__ import annotations

import ast
import json
import math
import os
import re
import select
import shlex
import shutil
import signal
import subprocess
import sys
import tomllib
from collections.abc import Callable, Iterator
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from typing import Any

import orjson
import pytest
import yaml

from tools import (
    build_input_freshness,
    cargo_test_suites,
    rust_env_docs,
    workspace_packages,
)
from tools.repo_layout import REPO_ROOT as REPOSITORY_ROOT

ROOT = Path(__file__).resolve().parents[3]
RUSTUP_STEP = "Install the Rust toolchain pinned in rust-toolchain.toml"


def crate_directory(package: str) -> str:
    """The crate directory that declares `package`, relative to the repository.

    Reading the directory off the manifest that declares the package, rather
    than deriving it from the package name, keeps these tests independent of
    where the workspace puts a crate.
    """
    discovered = workspace_packages.discover_workspace_packages(ROOT)
    for manifest, name in discovered.packages.items():
        if name == package:
            return manifest.parent.relative_to(ROOT).as_posix()
    raise AssertionError(f"no crate manifest declares package {package!r}")


def suite_tests_dir(package: str, root: str | None) -> str:
    """The test directory holding the modules of a `<root>` integration suite.

    A merged package's suites sit under a `<module>_integration` root that the
    package's `tests/integration.rs` attaches with `#[path]`; the declaration,
    not the root name, locates the directory (`resolve/planner/integration.rs`
    for `planner_integration`).
    """
    if not root:
        return "tests/integration"
    harness = (ROOT / crate_directory(package) / "tests/integration.rs").read_text()
    declared = re.search(
        r'#\[path = "([^"]+)"\]\s*(?:#\[[^\]]*\]\s*)*(?:pub\(crate\) )?mod '
        rf"{re.escape(root)};",
        harness,
    )
    assert declared, (package, root)
    return f"tests/{declared.group(1).removesuffix('.rs')}"


@pytest.fixture
def toolbox(
    tmp_path: Path,
) -> Callable[..., tuple[subprocess.CompletedProcess[str], list[list[str]]]]:
    """Record tool argv and propagate a deliberate Clippy failure."""
    if sys.platform == "win32":
        pytest.skip(
            "Make/Bash dispatch uses POSIX executables; source CI guards still run"
        )
    log = tmp_path / "commands.jsonl"
    tool = tmp_path / "fake-tool"
    tool.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "if os.environ.get('MAKE_RECORD_ENV'):\n"
        "    print('ENV_RECORD ' + json.dumps(os.environ.get('CARGO_TARGET_DIR')))\n"
        "with open(os.environ['MAKE_TOOL_LOG'], 'a') as f:\n"
        "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "if 'clippy' in sys.argv and os.environ.get('MAKE_FAIL_CLIPPY'):\n"
        "    sys.exit(19)\n"
        "if os.environ.get('MAKE_FAIL_TOKEN') in sys.argv[1:]:\n"
        "    sys.exit(23)\n"
        "if '--list' in sys.argv and '--exact' in sys.argv and '--ignored' not in sys.argv:\n"
        "    print(sys.argv[sys.argv.index('--exact') + 1] + ': test')\n"
        "if '--list' in sys.argv and '--ignored' in sys.argv:\n"
        "    for case in os.environ.get('MAKE_DOCKER_IGNORED_CASES', '').split():\n"
        "        print(case + ': test')\n"
    )
    tool.chmod(0o755)

    def invoke(
        *goals: str,
        fail: bool = False,
        fail_token: str | None = None,
        record_env: bool = False,
        list_docker_cases: bool = False,
    ):
        env = dict(os.environ, MAKE_TOOL_LOG=str(log))
        # Pin the live PID-1 capability probe: the Make target runs the real
        # `unshare` probe and fails closed when CI=true, so the host's namespace
        # support and the ambient CI variable must not choose the executed branch.
        # Goals that exercise the unavailable branches override these explicitly.
        env["CI"] = "false"
        env["NATIVE_PARENT_CLEANUP_UNSHARE"] = "true"
        env.pop("MAKE_DOCKER_IGNORED_CASES", None)
        if list_docker_cases:
            env["MAKE_DOCKER_IGNORED_CASES"] = " ".join(
                re.findall(
                    r"\be2e::\w+::\w+",
                    (ROOT / "tools/ci_docker_tests.mk").read_text(),
                )
            )
        # Do not inherit jobserver flags or unrelated caller variable overrides.
        env.pop("MAKEFLAGS", None)
        env.pop("MFLAGS", None)
        env.pop("MAKELEVEL", None)
        if fail:
            env["MAKE_FAIL_CLIPPY"] = "1"
        if fail_token:
            env["MAKE_FAIL_TOKEN"] = fail_token
        if record_env:
            env["MAKE_RECORD_ENV"] = "1"
        result = subprocess.run(
            [
                "make",
                "--no-print-directory",
                *goals,
                *(f"{name}={tool}" for name in ("CARGO", "PYTHON", "UV")),
            ],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        commands = (
            [orjson.loads(line) for line in log.read_text().splitlines()]
            if log.exists()
            else []
        )
        return result, commands

    return invoke


@pytest.mark.parametrize("override,expected", [(None, "3.13"), ("3.11", "3.11")])
def test_setup_python_default_and_override(
    toolbox, monkeypatch, override, expected
) -> None:
    """Setup selects Python 3.13 by default and retains explicit version overrides."""
    monkeypatch.delenv("PYTHON_VERSION", raising=False)
    goals = ["setup"]
    if override is not None:
        goals.append(f"PYTHON_VERSION={override}")
    result, commands = toolbox(*goals)
    assert result.returncode == 0, result.stderr
    assert commands[-1][-2:] == ["--python", expected]


@pytest.mark.parametrize("target", ["build", "check", "clippy", "test", "bench", "doc"])
def test_scoped_locked_commands(toolbox, target: str) -> None:
    """Package, profile and feature knobs reach Cargo consistently."""
    result, commands = toolbox(
        target,
        "PACKAGE=aiperf-report-io",
        "PROFILE=release",
        "FEATURES=one,two",
        "NO_DEFAULT_FEATURES=1",
    )
    assert result.returncode == 0, result.stderr
    argv = commands[-1]
    for option in ("--locked", "-p", "aiperf-report-io", "--profile", "release"):
        assert option in argv
    assert argv[argv.index("--features") + 1] == "one,two"
    assert "--no-default-features" in argv


def test_native_cargo_profile_defaults(toolbox) -> None:
    """Do not force debug benchmarks or debug installations."""
    for target in ("build", "test", "bench", "install"):
        result, commands = toolbox(target)
        assert result.returncode == 0, result.stderr
        assert "--profile" not in commands[-1]


@pytest.mark.parametrize(
    "target,expected",
    [
        ("docker", ["build", "-t", "aiperf:local", "."]),
        # The runtime stage's ENTRYPOINT is `bash -c`, so a bare `docker run`
        # would invoke bash with no command and exit 2. The default form must
        # supply one, and it must arrive as a SINGLE argv element.
        ("docker-run", ["run", "-it", "--rm", "aiperf:local", "aiperf --help"]),
    ],
)
def test_image_targets_build_and_run_the_repository_dockerfile(
    toolbox, target: str, expected: list[str]
) -> None:
    """`make docker` builds the image the Kubernetes docs deploy.

    The Python reference exposed this pair through its Makefile; the Rust
    toolbox builds the same repository Dockerfile at its default `runtime`
    stage, so the default identity is the documented `aiperf:local`.
    """
    result, commands = toolbox(target, "DOCKER=$(PYTHON)")
    assert result.returncode == 0, result.stderr
    assert commands == [expected]


def test_docker_run_forwards_args_as_one_shell_command(toolbox) -> None:
    """ARGS reaches the `bash -c` entrypoint intact, not just its first word.

    A plain argument list would make bash run only `aiperf` and treat the rest
    as `$0`/`$1`, silently dropping `profile --help`.
    """
    result, commands = toolbox(
        "docker-run", "DOCKER=$(PYTHON)", "ARGS=aiperf profile --help"
    )
    assert result.returncode == 0, result.stderr
    assert commands == [["run", "-it", "--rm", "aiperf:local", "aiperf profile --help"]]


def test_docker_run_flags_are_overridable_without_a_tty(toolbox) -> None:
    """CI and piped runs can drop `-it`, which Docker refuses without a TTY."""
    result, commands = toolbox(
        "docker-run", "DOCKER=$(PYTHON)", "DOCKER_RUN_FLAGS=--rm"
    )
    assert result.returncode == 0, result.stderr
    assert commands == [["run", "--rm", "aiperf:local", "aiperf --help"]]


def test_image_build_keeps_the_context_last_and_honors_overrides(toolbox) -> None:
    """ARGS must not displace the build context, which Docker reads positionally."""
    result, commands = toolbox(
        "docker",
        "DOCKER=$(PYTHON)",
        "DOCKER_IMAGE_NAME=registry.example/aiperf",
        "DOCKER_IMAGE_TAG=1.2.3",
        "ARGS=--target runtime",
    )
    assert result.returncode == 0, result.stderr
    assert commands == [
        ["build", "-t", "registry.example/aiperf:1.2.3", "--target", "runtime", "."]
    ]


def test_test_harness_arguments(toolbox) -> None:
    """Harness options follow the separator instead of reaching Cargo."""
    result, commands = toolbox("test", "FILTER=some_test", "TEST_ARGS=--nocapture")
    assert result.returncode == 0, result.stderr
    argv = commands[-1]
    assert "some_test" in argv
    assert argv.index("--nocapture") > argv.index("--")


def test_verify_is_fail_fast_even_with_parallel_make(toolbox) -> None:
    """A lint failure stops the aggregate before any tests start."""
    result, commands = toolbox("-j8", "verify", fail=True)
    assert result.returncode != 0
    assert "clippy" in commands[-1]
    assert not any("test" in command for command in commands)


@pytest.mark.parametrize(
    "workflow",
    [
        "rust-python-tests-platform.yml",
        "rust-python-tests.yml",
        "rust-kubernetes-tests.yml",
        "rust-kubernetes-audit-tests.yml",
        "rust-kubernetes-chaos-tests.yml",
    ],
)
def test_python_native_install_jobs_bootstrap_before_sync(workflow: str) -> None:
    """Provision native build dependencies before any native Python build.

    That covers the make-based installs and the unit-test wheel producer's
    ``uv build``; the unit-test consumers only install the prebuilt wheel.
    """
    document = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows" / workflow).read_text()
    )
    checked = 0
    for job in document["jobs"].values():
        steps = job.get("steps", [])
        installs = [
            index
            for index, step in enumerate(steps)
            if re.search(
                # Root-level jobs reach the native Makefile with `make -C rust`.
                r"make (?:-C rust )?(?:first-time-setup|ci-install)\b|\buv build\b",
                str(step.get("run", "")),
            )
        ]
        for index in installs:
            assert any(
                step.get("uses") == "./.github/actions/setup-aiperf-tools"
                for step in steps[:index]
            ), (workflow, index)
            checked += 1
    assert checked, workflow


def _assert_workflow_rust_toolchains_match_pin(
    root: Path, github: Path | None = None
) -> dict[str, int]:
    """Check supported CI setup paths; fail closed on unsupported shell forms.

    ``root`` holds the toolchain pin and Dockerfiles; ``github`` defaults to
    ``root / ".github"`` for flat fixtures and is the repository's for the tree.
    """
    pin = tomllib.loads((root / "rust-toolchain.toml").read_text())["toolchain"][
        "channel"
    ]
    github = github or root / ".github"
    documents = sorted((github / "workflows").glob("*.yml"))
    documents += sorted((github / "workflows").glob("*.yaml"))
    documents += sorted((github / "actions").rglob("action.yml"))
    documents += sorted((github / "actions").rglob("action.yaml"))
    dockerfiles = sorted(
        path
        for path in root.rglob("Dockerfile*")
        if path.is_file()
        and not any(part.startswith(".") for part in path.relative_to(root).parts)
    )
    assert documents

    action_installs = 0
    direct_installs = 0
    docker_installs = 0

    def shown(path: Path) -> Path:
        # Workflows live under the repository's .github, outside ``root``
        # (rust/) for the real tree, so name them absolutely.
        return path.relative_to(root) if path.is_relative_to(root) else path

    def check_version(path: Path, description: str, version: object) -> None:
        # Every build compiler must use the workspace pin.
        assert version == pin, (
            f"{shown(path)} {description} installs {version!r}; "
            f"expected workspace Rust toolchain {pin!r}"
        )

    def executable(word: str) -> str:
        name = word.replace("\\", "/").rsplit("/", 1)[-1].lower()
        return name.removesuffix(".exe")

    def shell_words(
        script: str, dockerfile: bool = False
    ) -> tuple[list[str], list[str], list[str]]:
        def heredoc_start(line: str) -> tuple[str, bool, str, str, bool] | None:
            quote = None
            word_start = True
            index = 0
            while index < len(line):
                char = line[index]
                if quote == "'":
                    if char == "'":
                        quote = None
                    index += 1
                    continue
                if char == "\\" and index + 1 < len(line):
                    if line[index + 1] not in {"\n", "\r"}:
                        word_start = False
                    index += 2
                    continue
                if quote == '"':
                    if char == '"':
                        quote = None
                    index += 1
                    continue
                if char in {"'", '"'}:
                    quote = char
                    word_start = False
                    index += 1
                    continue
                if char == "#" and word_start:
                    return None
                if (
                    line.startswith("<<", index)
                    and not line.startswith("<<<", index)
                    and (index == 0 or line[index - 1] != "<")
                ):
                    match = re.match(
                        r"<<(?P<dash>-?)\s*(?P<quote>['\"]?)"
                        r"(?P<tag>[A-Za-z_]\w*)(?P=quote)",
                        line[index:],
                    )
                    if match:
                        return (
                            match.group("tag"),
                            bool(match.group("dash")),
                            line[:index],
                            line[index + match.end() :],
                            bool(match.group("quote")),
                        )
                word_start = char.isspace() or char in ";&|()<>"
                index += 1
            return None

        def normalize_newlines(text: str) -> str:
            normalized: list[str] = []
            quote = None
            comment = False
            word_start = True
            index = 0
            while index < len(text):
                char = text[index]
                newline = char == "\n" or (
                    char == "\r" and index + 1 < len(text) and text[index + 1] == "\n"
                )
                if comment:
                    if newline:
                        comment = False
                        normalized.append(";")
                        word_start = True
                    index += 2 if char == "\r" and newline else 1
                    continue
                if quote == "'":
                    normalized.append(char)
                    if char == "'":
                        quote = None
                    index += 1
                    continue
                if char == "\\" and index + 1 < len(text):
                    following = text[index + 1]
                    if following == "\n":
                        index += 2
                    elif following == "\r" and text[index + 1 : index + 3] == "\r\n":
                        index += 3
                    else:
                        normalized.extend((char, following))
                        word_start = False
                        index += 2
                    continue
                if quote == '"':
                    normalized.append(char)
                    if char == '"':
                        quote = None
                    index += 1
                    continue
                if char in {"'", '"'}:
                    quote = char
                elif char == "#" and word_start:
                    comment = True
                    index += 1
                    continue
                elif newline:
                    normalized.append(";")
                    word_start = True
                    index += 2 if char == "\r" else 1
                    continue
                normalized.append(char)
                word_start = char.isspace() or char in ";&|()<>"
                index += 1
            return "".join(normalized)

        def split_command(text: str) -> list[str]:
            lexer = shlex.shlex(text, posix=True, punctuation_chars=True)
            lexer.whitespace_split = True
            # Newline normalization already removes comments at shell word
            # boundaries. A second comment pass would truncate ${var#suffix}.
            lexer.commenters = ""
            return list(lexer)

        def executable_expansions(text: str, literal_data: bool = False) -> list[str]:
            """Extract command substitutions executed in shell text or heredoc data."""

            def parenthesized(start: int) -> tuple[str, int, list[str]]:
                depth = 1
                quote = None
                comment = False
                word_start = True
                command_start = True
                time_prefix = False
                case_stack: list[dict[str, bool]] = []
                contexts: list[tuple[str | None, bool, bool]] = []
                nested: list[str] = []
                cursor = start + 2
                while cursor < len(text) and depth:
                    char = text[cursor]
                    newline = char == "\n" or (
                        char == "\r"
                        and cursor + 1 < len(text)
                        and text[cursor + 1] == "\n"
                    )
                    in_case_pattern = bool(case_stack and case_stack[-1]["pattern"])
                    if comment:
                        if newline:
                            comment = False
                            word_start = True
                            command_start = True
                        cursor += 2 if char == "\r" and newline else 1
                        continue
                    if quote == "'":
                        if char == "'":
                            quote = None
                        cursor += 1
                        continue
                    if char == "\\" and cursor + 1 < len(text):
                        following = text[cursor + 1]
                        if following == "\n":
                            cursor += 2
                        elif (
                            following == "\r"
                            and text[cursor + 1 : cursor + 3] == "\r\n"
                        ):
                            cursor += 3
                        else:
                            if in_case_pattern:
                                case_stack[-1]["pattern_start"] = False
                            word_start = False
                            command_start = False
                            cursor += 2
                        continue
                    if quote == '"':
                        if char == '"':
                            quote = None
                            cursor += 1
                            continue
                        if char == "`":
                            command, cursor, deeper = backticked(cursor)
                            nested.append(command)
                            nested.extend(deeper)
                            word_start = False
                            command_start = False
                            continue
                        if text.startswith("$(", cursor):
                            command, cursor, deeper = parenthesized(cursor)
                            nested.append(command)
                            nested.extend(deeper)
                            word_start = False
                            command_start = False
                            continue
                        cursor += 1
                        continue
                    if (
                        in_case_pattern
                        and case_stack[-1]["pattern_start"]
                        and re.match(r"esac(?=\s|[);&|]|$)", text[cursor:])
                    ):
                        case_stack.pop()
                        cursor += 4
                        word_start = False
                        command_start = False
                        continue
                    if (
                        not in_case_pattern
                        and command_start
                        and time_prefix
                        and re.match(r"-p(?=\s|$)", text[cursor:])
                    ):
                        cursor += 2
                        word_start = False
                        command_start = True
                        time_prefix = False
                        continue
                    if not in_case_pattern and command_start and not char.isspace():
                        time_prefix = False
                        if re.match(r"case(?=\s|$)", text[cursor:]):
                            case_stack.append(
                                {
                                    "header": True,
                                    "pattern": False,
                                    "pattern_start": False,
                                    "pattern_depth": 0,
                                }
                            )
                            cursor += 4
                            word_start = False
                            command_start = False
                            continue
                        if case_stack and re.match(
                            r"esac(?=\s|[);&|]|$)", text[cursor:]
                        ):
                            case_stack.pop()
                            cursor += 4
                            word_start = False
                            command_start = False
                            continue
                        keyword = re.match(
                            r"(?:if|then|elif|else|while|until|do|time)"
                            r"(?=\s|[);&|]|$)",
                            text[cursor:],
                        )
                        if keyword:
                            cursor += len(keyword.group(0))
                            word_start = False
                            command_start = True
                            time_prefix = keyword.group(0) == "time"
                            continue
                        if char in {"!", "{", "}"}:
                            cursor += 1
                            word_start = True
                            command_start = True
                            continue
                        command_start = False
                    if (
                        case_stack
                        and case_stack[-1]["header"]
                        and word_start
                        and re.match(r"in(?=\s|$)", text[cursor:])
                    ):
                        case_stack[-1]["header"] = False
                        case_stack[-1]["pattern"] = True
                        case_stack[-1]["pattern_start"] = True
                        case_stack[-1]["pattern_depth"] = 0
                        cursor += 2
                        word_start = False
                        continue
                    if char in {"'", '"'}:
                        if in_case_pattern:
                            case_stack[-1]["pattern_start"] = False
                        quote = char
                        word_start = False
                        cursor += 1
                        continue
                    if char == "#" and word_start:
                        comment = True
                        cursor += 1
                        continue
                    if (
                        in_case_pattern
                        and not char.isspace()
                        and char not in {"(", ")"}
                    ):
                        case_stack[-1]["pattern_start"] = False
                    if newline:
                        word_start = True
                        command_start = True
                        cursor += 2 if char == "\r" else 1
                        continue
                    if char == "`":
                        command, cursor, deeper = backticked(cursor)
                        nested.append(command)
                        nested.extend(deeper)
                        word_start = False
                        command_start = False
                        continue
                    if text.startswith("$(", cursor):
                        command, cursor, deeper = parenthesized(cursor)
                        nested.append(command)
                        nested.extend(deeper)
                        word_start = False
                        command_start = False
                        continue
                    if in_case_pattern and char == "(":
                        if case_stack[-1]["pattern_start"]:
                            case_stack[-1]["pattern_start"] = False
                        else:
                            case_stack[-1]["pattern_depth"] += 1
                        word_start = False
                        command_start = False
                        cursor += 1
                        continue
                    if in_case_pattern and char == ")":
                        if case_stack[-1]["pattern_depth"]:
                            case_stack[-1]["pattern_depth"] -= 1
                            word_start = False
                            command_start = False
                        else:
                            case_stack[-1]["pattern"] = False
                            word_start = True
                            command_start = True
                        cursor += 1
                        continue
                    if char == "(":
                        contexts.append((quote, comment, word_start))
                        depth += 1
                        quote = None
                        comment = False
                        word_start = True
                        command_start = True
                        cursor += 1
                        continue
                    if char == ")":
                        depth -= 1
                        if depth:
                            quote, comment, word_start = contexts.pop()
                        cursor += 1
                        continue
                    if case_stack and not in_case_pattern:
                        terminator = next(
                            (
                                token
                                for token in (";;&", ";;", ";&")
                                if text.startswith(token, cursor)
                            ),
                            None,
                        )
                        if terminator:
                            case_stack[-1]["pattern"] = True
                            case_stack[-1]["pattern_start"] = True
                            case_stack[-1]["pattern_depth"] = 0
                            word_start = True
                            command_start = True
                            cursor += len(terminator)
                            continue
                    word_start = char.isspace() or char in ";&|<>"
                    if char in ";|&" and not in_case_pattern:
                        command_start = True
                    cursor += 1
                if depth or case_stack:
                    raise ValueError("unterminated command substitution")
                return text[start + 2 : cursor - 1], cursor, nested

            def backticked(start: int) -> tuple[str, int, list[str]]:
                cursor = start + 1
                while cursor < len(text):
                    if text[cursor] == "\\" and cursor + 1 < len(text):
                        cursor += 2
                        continue
                    if text[cursor] == "`":
                        # Backquoted substitutions de-escape $, backticks, and
                        # backslashes before executing the enclosed command.
                        raw_content = text[start + 1 : cursor]
                        content: list[str] = []
                        unescape = 0
                        while unescape < len(raw_content):
                            char = raw_content[unescape]
                            if char == "\\" and unescape + 1 < len(raw_content):
                                following = raw_content[unescape + 1]
                                if following in {"$", "`", "\\"}:
                                    content.append(following)
                                    unescape += 2
                                    continue
                                if following == "\n":
                                    unescape += 2
                                    continue
                                if (
                                    following == "\r"
                                    and raw_content[unescape + 1 : unescape + 3]
                                    == "\r\n"
                                ):
                                    unescape += 3
                                    continue
                            content.append(char)
                            unescape += 1
                        command = "".join(content)
                        return (
                            command,
                            cursor + 1,
                            executable_expansions(command),
                        )
                    cursor += 1
                raise ValueError("unterminated backtick substitution")

            expansions: list[str] = []
            quote = None
            comment = False
            word_start = True
            index = 0
            while index < len(text):
                char = text[index]
                newline = char == "\n" or (
                    char == "\r" and index + 1 < len(text) and text[index + 1] == "\n"
                )
                if not literal_data:
                    if comment:
                        if newline:
                            comment = False
                            word_start = True
                        index += 2 if char == "\r" and newline else 1
                        continue
                    if quote == "'":
                        if char == "'":
                            quote = None
                        index += 1
                        continue
                    if char == "\\" and index + 1 < len(text):
                        following = text[index + 1]
                        if following == "\n":
                            index += 2
                        elif (
                            following == "\r" and text[index + 1 : index + 3] == "\r\n"
                        ):
                            index += 3
                        else:
                            word_start = False
                            index += 2
                        continue
                    if quote == '"':
                        if char == '"':
                            quote = None
                            word_start = False
                            index += 1
                            continue
                    elif char in {"'", '"'}:
                        quote = char
                        word_start = False
                        index += 1
                        continue
                    elif char == "#" and word_start:
                        comment = True
                        index += 1
                        continue
                    elif newline:
                        word_start = True
                        index += 2 if char == "\r" else 1
                        continue
                if char == "\\" and index + 1 < len(text):
                    index += 2
                    continue
                if text.startswith("$(", index):
                    command, index, nested = parenthesized(index)
                    expansions.append(command)
                    expansions.extend(nested)
                    word_start = False
                    continue
                if char == "`":
                    command, index, nested = backticked(index)
                    expansions.append(command)
                    expansions.extend(nested)
                    word_start = False
                    continue
                if not literal_data:
                    word_start = char.isspace() or char in ";&|()<>"
                    if quote == '"':
                        word_start = False
                index += 1
            return expansions

        def trailing_backslash(text: str) -> bool:
            quote = None
            comment = False
            word_start = True
            trailing = False
            index = 0
            while index < len(text):
                char = text[index]
                newline = char == "\n" or (
                    char == "\r" and index + 1 < len(text) and text[index + 1] == "\n"
                )
                if comment:
                    if newline:
                        comment = False
                        word_start = True
                        trailing = False
                    index += 2 if char == "\r" and newline else 1
                    continue
                if quote == "'":
                    if char == "'":
                        quote = None
                    trailing = False
                    index += 1
                    continue
                if char == "\\" and index + 1 < len(text):
                    following = text[index + 1]
                    if following == "\n":
                        trailing = True
                        index += 2
                    elif following == "\r" and text[index + 1 : index + 3] == "\r\n":
                        trailing = True
                        index += 3
                    else:
                        trailing = False
                        word_start = False
                        index += 2
                    continue
                if quote == '"':
                    if char == '"':
                        quote = None
                    trailing = False
                    index += 1
                    continue
                if char in {"'", '"'}:
                    quote = char
                elif char == "#" and word_start:
                    comment = True
                    index += 1
                    trailing = False
                    continue
                elif newline:
                    word_start = True
                    trailing = False
                    index += 2 if char == "\r" else 1
                    continue
                else:
                    trailing = False
                word_start = char.isspace() or char in ";&|()<>"
                index += 1
            return trailing

        lines = script.splitlines(keepends=True)
        without_bodies: list[str] = []
        payloads: list[str] = []
        index = 0
        while index < len(lines):
            heredoc_line = index
            line = lines[index]
            without_bodies.append(line)
            start = heredoc_start(line)
            if start is None:
                index += 1
                continue
            tag, strip_tabs, prefix, suffix, delimiter_quoted = start
            index += 1
            command_prefix = prefix
            instruction_start = heredoc_line
            while instruction_start > 0 and lines[instruction_start - 1].rstrip(
                "\r\n"
            ).endswith("\\"):
                instruction_start -= 1
            command_prefix = "".join(lines[instruction_start:heredoc_line]) + prefix

            while index < len(lines) and trailing_backslash(command_prefix + suffix):
                without_bodies.append(lines[index])
                suffix += lines[index]
                index += 1

            body: list[str] = []
            while index < len(lines):
                candidate = lines[index].rstrip("\r\n")
                if strip_tabs:
                    candidate = candidate.lstrip("\t")
                if candidate == tag:
                    break
                body.append(lines[index])
                index += 1
            else:
                raise ValueError(f"unterminated heredoc {tag!r}")
            index += 1

            prefix_words = split_command(normalize_newlines(command_prefix))
            operator_words = split_command(normalize_newlines(command_prefix + suffix))
            executes_body = (
                dockerfile
                and prefix_words
                and prefix_words[0].upper() == "RUN"
                and all(word.startswith("--") for word in prefix_words[1:])
            )
            trailing = operator_words.copy()
            while trailing and re.fullmatch(r";+", trailing[-1]):
                trailing.pop()
            # Logical-list operators sequence commands but do not feed the
            # heredoc to the next shell; only | and |& establish that pipe.
            continues_pipeline = bool(
                trailing and re.fullmatch(r"\|&?;*", trailing[-1])
            )
            post_delimiter_shell = False
            post_index = index
            post_command = ""
            while continues_pipeline:
                if post_index >= len(lines):
                    if post_command:
                        post_words = split_command(normalize_newlines(post_command))
                        post_delimiter_shell = any(
                            executable(word) in {"bash", "sh", "zsh", "dash"}
                            for word in post_words
                        )
                    break
                stripped = lines[post_index].strip()
                if not post_command and (not stripped or stripped.startswith("#")):
                    post_index += 1
                    continue
                post_command += lines[post_index]
                post_index += 1
                if trailing_backslash(post_command):
                    continue
                try:
                    post_words = split_command(normalize_newlines(post_command))
                except ValueError as error:
                    if str(error) == "No closing quotation":
                        continue
                    raise
                post_delimiter_shell = any(
                    executable(word) in {"bash", "sh", "zsh", "dash"}
                    for word in post_words
                )
                break
            consumed_by_shell = (
                any(
                    executable(word) in {"bash", "sh", "zsh", "dash"}
                    for word in operator_words
                )
                or post_delimiter_shell
            )
            writes_github_env = any(
                "GITHUB_ENV" in word for word in operator_words
            ) and (
                any(executable(word) == "tee" for word in operator_words)
                or any(re.fullmatch(r"(?:\d+)?>>?", word) for word in operator_words)
            )
            body_text = "".join(body)
            if executes_body or consumed_by_shell:
                payloads.append(body_text)
            else:
                if writes_github_env:
                    environment_payload = "".join(
                        line
                        for line in body
                        if re.match(r"^\s*RUSTUP_TOOLCHAIN\s*=", line)
                    )
                    if environment_payload:
                        payloads.append(environment_payload)
                if not delimiter_quoted:
                    payloads.extend(executable_expansions(body_text, literal_data=True))

        lexer = shlex.shlex(
            normalize_newlines("".join(without_bodies)),
            posix=True,
            punctuation_chars=True,
        )
        lexer.whitespace_split = True
        lexer.commenters = ""
        return list(lexer), payloads, executable_expansions("".join(without_bodies))

    def toolchain_arguments(words: list[str], index: int) -> list[str]:
        options_with_values = {
            "--profile",
            "--component",
            "-c",
            "--target",
            "-t",
            "--default-host",
        }
        versions: list[str] = []
        while index < len(words):
            word = words[index]
            if re.fullmatch(r"[;&|()<>]+", word):
                break
            if word in options_with_values:
                index += 2
                continue
            if word.startswith("-"):
                index += 1
                continue
            versions.append(word)
            index += 1
        return versions

    def check_run(path: Path, node: dict[object, object]) -> None:
        nonlocal direct_installs
        run = node.get("run")
        if not isinstance(run, str) or not re.search(
            r"\brustup(?:\.exe)?\b|--default-toolchain|RUSTUP_TOOLCHAIN|"
            r"\bcargo(?:\.exe)?\b",
            run,
            re.IGNORECASE,
        ):
            return
        scripts = [run]
        while scripts:
            try:
                script = scripts.pop()
                words, payloads, script_expansions = shell_words(
                    script, dockerfile=path.name.startswith("Dockerfile")
                )
                scripts.extend(payloads)
                scripts.extend(script_expansions)
            except ValueError as error:
                raise AssertionError(
                    f"{shown(path)} run step cannot be parsed for "
                    f"the Rust toolchain audit: {error}"
                ) from error
            for index, word in enumerate(words):
                if word.startswith("RUSTUP_TOOLCHAIN="):
                    check_version(
                        path,
                        "shell RUSTUP_TOOLCHAIN",
                        word.partition("=")[2],
                    )

                command = executable(word)
                if (
                    re.fullmatch(r"-[A-Za-z]*c[A-Za-z]*", word)
                    and index + 1 < len(words)
                    and any(
                        executable(previous) in {"bash", "sh", "zsh", "dash"}
                        for previous in words[:index]
                    )
                ):
                    scripts.append(words[index + 1])
                if command == "cargo" and index + 1 < len(words):
                    selector = words[index + 1]
                    if selector.startswith("+"):
                        check_version(path, "cargo selector", selector[1:])

                operation = None
                argument = index + 1
                if command == "rustup" and index + 1 < len(words):
                    while argument < len(words) and (
                        words[argument] in {"-v", "--verbose", "-q", "--quiet"}
                        or re.fullmatch(r"-[vq]+", words[argument])
                    ):
                        argument += 1
                    if argument < len(words) and words[argument].startswith("+"):
                        check_version(
                            path,
                            "rustup selector",
                            words[argument][1:],
                        )
                        continue
                    if argument < len(words):
                        subcommand = words[argument]
                        argument += 1
                        if subcommand in {"install", "update", "default", "run"}:
                            operation = subcommand
                        elif (
                            subcommand == "toolchain"
                            and argument < len(words)
                            and words[argument] in {"install", "add", "update"}
                        ):
                            operation = "install"
                            argument += 1
                        elif (
                            subcommand == "override"
                            and argument < len(words)
                            and words[argument] in {"set", "add"}
                        ):
                            operation = "override"
                            argument += 1
                elif word == "--default-toolchain" and index + 1 < len(words):
                    operation = "default-toolchain"
                elif word.startswith("--default-toolchain="):
                    version = word.partition("=")[2]
                    if version != "none":
                        if version == pin:
                            direct_installs += 1
                        check_version(path, "run step", version)
                    continue
                if operation is None:
                    continue

                versions = toolchain_arguments(words, argument)
                if operation not in {"install", "update"}:
                    versions = versions[:1]
                for version in versions:
                    if operation == "default-toolchain" and version == "none":
                        continue
                    if (
                        operation in {"install", "update", "default-toolchain"}
                        and version == pin
                    ):
                        direct_installs += 1
                    check_version(path, "run step", version)

    def check_dockerfile(path: Path) -> None:
        nonlocal docker_installs
        text = path.read_text()
        check_run(path, {"run": text})
        for line in text.splitlines():
            env = re.match(r"\s*ENV\s+RUSTUP_TOOLCHAIN\s+(.+)$", line, re.IGNORECASE)
            if env:
                values, _, _ = shell_words(env.group(1))
                if values:
                    check_version(path, "Docker ENV", values[0])
        for match in re.finditer(
            r"(?im)^\s*FROM\s+(?:--platform=\S+\s+)?(?:\S+/)?rust"
            r"(?::(?P<tag>[^\s@]+))?(?=\s|@|$)",
            text,
        ):
            tag = match.group("tag")
            valid = tag == pin or (tag is not None and tag.startswith(f"{pin}-"))
            assert valid, (
                f"{path.relative_to(root)} FROM rust installs {tag!r}; "
                f"expected workspace Rust toolchain {pin!r}"
            )
            docker_installs += 1

    def visit(path: Path, node: object) -> None:
        nonlocal action_installs
        if isinstance(node, dict):
            if node.get("name") == RUSTUP_STEP:
                # The generated rustup step (rust-ci.yml, setup-aiperf-tools) reads
                # the pin from rust-toolchain.toml itself; prove that shape and do
                # not parse its `"${channel}"` argument as a literal toolchain.
                script = node.get("run", "")
                assert "rust-toolchain.toml)" in script, path
                assert 'rustup toolchain install "${channel}"' in script, path
                assert 'rustup default "${channel}"' in script, path
                action_installs += 1
                return
            uses = node.get("uses")
            if isinstance(uses, str) and uses.startswith("dtolnay/rust-toolchain@"):
                action_installs += 1
                with_inputs = node.get("with")
                check_version(
                    path,
                    f"step using {uses}",
                    with_inputs.get("toolchain")
                    if isinstance(with_inputs, dict)
                    else None,
                )
            if "RUSTUP_TOOLCHAIN" in node:
                check_version(
                    path,
                    "RUSTUP_TOOLCHAIN",
                    node["RUSTUP_TOOLCHAIN"],
                )
            check_run(path, node)
            for value in node.values():
                visit(path, value)
        elif isinstance(node, list):
            for value in node:
                visit(path, value)

    for path in documents:
        visit(path, yaml.safe_load(path.read_text()))
    for path in dockerfiles:
        check_dockerfile(path)

    # Keep this guard non-vacuous if setup files move or change shape.
    assert action_installs > 0
    assert direct_installs > 0
    return {
        "action": action_installs,
        "direct": direct_installs,
        "docker": docker_installs,
    }


def test_workflow_rust_toolchains_match_workspace_pin() -> None:
    """The shipped-wheel compiler cannot drift independently of the root pin."""
    counts = _assert_workflow_rust_toolchains_match_pin(
        ROOT, REPOSITORY_ROOT / ".github"
    )
    assert counts["docker"] > 0


def _write_toolchain_guard_fixture(root: Path, step: str) -> None:
    workflow = root / ".github/workflows" / "toolchain.yml"
    workflow.parent.mkdir(parents=True)
    workflow.write_text(
        "jobs:\n"
        "  build:\n"
        "    steps:\n"
        "      - run: rustup install 1.100.0\n"
        f"      - {step}\n"
    )
    (root / "rust-toolchain.toml").write_text('[toolchain]\nchannel = "1.100.0"\n')
    # Keep the action non-vacuity assertion independent of the workflow mutant
    # and the repository's current pin, so each control tests its own input.
    action = root / ".github/actions/setup-aiperf-tools/action.yml"
    action.parent.mkdir(parents=True)
    action.write_text(
        """runs:
  using: composite
  steps:
    - uses: dtolnay/rust-toolchain@master
      with:
        toolchain: 1.100.0
"""
    )


@pytest.mark.parametrize(
    "step",
    [
        """uses: dtolnay/rust-toolchain@master
        with:
          toolchain: stable""",
        """uses: dtolnay/rust-toolchain@master
        with:
          toolchain: nightly-2026-10-17""",
        """uses: dtolnay/rust-toolchain@master
        with:""",
        "run: rustup toolchain install stable --profile minimal",
        "run: rustup install stable",
        """run: |
          rustup toolchain install \\
          stable""",
        """run: |
          rustup toolchain \\
          install stable""",
        "run: rustup default stable",
        "run: rustup run stable cargo build --release",
        "run: rustup override set stable",
        "run: rustup update stable",
        "run: rustup update --no-self-update stable",
        "run: rustup toolchain install 1.100.0 stable",
        "run: rustup toolchain install 1.100.0 stable-x86_64-unknown-linux-gnu",
        "run: rustup.exe toolchain install stable",
        "run: cargo +stable build --release",
        """run: |
          "$HOME/.cargo/bin/cargo" +stable build --release""",
        """run: |
          cargo \\
            +stable build --release""",
        """run: |
          bash <<'EOF'
          rustup toolchain install stable
          EOF""",
        """run: |
          bash <<'EOF'
          RUSTUP_TOOLCHAIN=stable cargo build --release
          EOF""",
        "run: rustup-init -y --default-toolchain stable",
        "run: RUSTUP_TOOLCHAIN=stable cargo build --release",
        "run: export RUSTUP_TOOLCHAIN=stable",
        "run: bash -c 'rustup toolchain install stable'",
        "run: bash -ec 'rustup toolchain install stable'",
        "run: sh -lc 'rustup toolchain install stable'",
        "run: zsh -c 'rustup toolchain install stable'",
        "run: dash -c 'rustup toolchain install stable'",
        "run: (rustup toolchain install stable)",
        "run: true;rustup toolchain install stable",
        """run: |
          # a trailing backslash in a comment \\
          rustup toolchain install stable""",
        """env:
          RUSTUP_TOOLCHAIN: stable
        run: cargo --version""",
    ],
)
def test_workflow_rust_toolchain_guard_rejects_drift(tmp_path: Path, step: str) -> None:
    """Known-bad controls cover action, environment, and direct compiler drift."""
    _write_toolchain_guard_fixture(tmp_path, step)

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_accepts_quoted_pin(tmp_path: Path) -> None:
    """Shell tokenization removes quotes instead of rejecting the correct pin."""
    _write_toolchain_guard_fixture(
        tmp_path, 'run: rustup toolchain install "1.100.0" --profile minimal'
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_accepts_continued_pin(tmp_path: Path) -> None:
    """Shell line continuations do not become part of the compiler version."""
    _write_toolchain_guard_fixture(
        tmp_path,
        """run: |
          rustup toolchain install \\
          1.100.0 --profile minimal""",
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize(
    "step",
    [
        "run: cargo +1.100.0 build --release",
        "run: rustup update 1.100.0",
        "run: rustup toolchain install 1.100.0 1.100.0",
        "run: rustup toolchain install -c clippy -t x86_64-unknown-linux-gnu 1.100.0",
        "run: rustup toolchain install 1.100.0; cargo build",
        "run: rustup.exe toolchain install 1.100.0",
        """run: |
          rustup-init -y --default-toolchain none
          rustup toolchain install 1.100.0""",
        """run: |
          rustup toolchain install 1.100.0
          cat <<'EOF'
          it's valid heredoc data
          EOF""",
        """run: |
          rustup toolchain install 1.100.0
          uv python install 3.13.0""",
        """run: |
          bash <<'EOF'
          rustup toolchain install 1.100.0
          EOF""",
        """run: |
          rustup toolchain install 1.100.0
          cat <<< done""",
        """run: |
          # usage: cat <<EOF
          rustup toolchain install 1.100.0
          echo done""",
        """run: |
          rustup toolchain install 1.100.0
          echo "<<'EOF'" """,
    ],
)
def test_workflow_rust_toolchain_guard_accepts_valid_setups(
    tmp_path: Path, step: str
) -> None:
    """Valid pinned commands pass shell parsing without false positives."""
    _write_toolchain_guard_fixture(tmp_path, step)

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_audits_nested_actions(tmp_path: Path) -> None:
    """Composite actions are discovered below arbitrary action directories."""
    _write_toolchain_guard_fixture(tmp_path, "run: rustup install 1.100.0")
    action = tmp_path / ".github/actions/platform/setup/action.yml"
    action.parent.mkdir(parents=True)
    action.write_text(
        """runs:
  using: composite
  steps:
    - uses: dtolnay/rust-toolchain@master
      with:
        toolchain: stable
"""
    )

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize(
    "contents",
    [
        "RUN rustup-init -y --default-toolchain stable\n",
        "FROM rust:stable-slim-bookworm AS builder\n",
        "FROM docker.io/library/rust:stable-slim-bookworm AS builder\n",
        "FROM rust:stable-slim-bookworm@sha256:abcd AS builder\n",
        "FROM rust@sha256:abcd AS builder\n",
        "ENV RUSTUP_TOOLCHAIN stable\n",
    ],
)
def test_workflow_rust_toolchain_guard_audits_dockerfiles(
    tmp_path: Path, contents: str
) -> None:
    """Docker RUN installs and Rust base images cannot drift from the pin."""
    _write_toolchain_guard_fixture(tmp_path, "run: rustup install 1.100.0")
    (tmp_path / "Dockerfile").write_text(contents)

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_accepts_qualified_docker_pin(
    tmp_path: Path,
) -> None:
    """Qualified digest images and space-form ENV can retain the exact pin."""
    _write_toolchain_guard_fixture(tmp_path, "run: rustup install 1.100.0")
    (tmp_path / "Dockerfile").write_text(
        "FROM docker.io/library/rust:1.100.0-slim-bookworm@sha256:abcd AS builder\n"
        "ENV RUSTUP_TOOLCHAIN 1.100.0\n"
        "RUN cat <<'EOF' >/tmp/example.txt\n"
        "rustup install stable\n"
        "it's data mentioning rustup\n"
        "EOF\n"
    )

    counts = _assert_workflow_rust_toolchains_match_pin(tmp_path)
    assert counts["docker"] == 1


@pytest.mark.parametrize(
    "step",
    [
        """run: |
          PLAT=${PLAT##*-py3-none-}
          rustup toolchain install stable""",
        """run: |
          n=${#a[@]}; bash <<'EOF'
          rustup toolchain install stable
          EOF""",
    ],
)
def test_workflow_rust_toolchain_guard_rejects_in_word_hash_drift(
    tmp_path: Path, step: str
) -> None:
    """Parameter-expansion hashes must not hide later compiler commands."""
    _write_toolchain_guard_fixture(tmp_path, step)

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_rejects_docker_in_word_hash_drift(
    tmp_path: Path,
) -> None:
    """A Docker parameter expansion must not hide the next instruction."""
    _write_toolchain_guard_fixture(tmp_path, "run: rustup install 1.100.0")
    (tmp_path / "Dockerfile").write_text(
        "RUN v=${TAG#v}\nRUN rustup toolchain install stable\n"
    )

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize(
    "step",
    [
        """run: |
          cat <<'EOF' | bash
          rustup toolchain install stable
          EOF""",
        """run: |
          cat <<'EOF' >> "$GITHUB_ENV"
          RUSTUP_TOOLCHAIN=stable
          EOF""",
        """run: |
          tee -a "$GITHUB_ENV" <<'EOF'
          RUSTUP_TOOLCHAIN=stable
          EOF""",
    ],
)
def test_workflow_rust_toolchain_guard_rejects_shell_and_env_heredoc_drift(
    tmp_path: Path, step: str
) -> None:
    """Heredoc consumers include pipelines and GitHub environment writes."""
    _write_toolchain_guard_fixture(tmp_path, step)

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize(
    "contents",
    [
        "RUN <<'EOF'\nrustup toolchain install stable\nEOF\n",
        (
            "RUN --mount=type=cache,target=/workspace/target <<'EOF'\n"
            "rustup toolchain install stable\nEOF\n"
        ),
        (
            "RUN --mount=type=cache,target=/root/.cargo/registry \\\n"
            "    --mount=type=cache,target=/workspace/target <<'EOF'\n"
            "rustup toolchain install stable\nEOF\n"
        ),
        "RUN \\\n    <<'EOF'\nrustup toolchain install stable\nEOF\n",
        "RUN cat <<'EOF' | bash\nrustup toolchain install stable\nEOF\n",
    ],
)
def test_workflow_rust_toolchain_guard_rejects_docker_heredoc_drift(
    tmp_path: Path, contents: str
) -> None:
    """Docker executes commandless and shell-consuming heredoc bodies."""
    _write_toolchain_guard_fixture(tmp_path, "run: rustup install 1.100.0")
    (tmp_path / "Dockerfile").write_text(contents)

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize(
    "step",
    [
        "run: rustup toolchain add stable",
        "run: rustup toolchain update stable",
        "run: rustup override add stable",
        "run: rustup -q default stable",
        "run: rustup --verbose toolchain install stable",
        "run: rustup +stable cargo build --release",
    ],
)
def test_workflow_rust_toolchain_guard_rejects_rustup_alias_drift(
    tmp_path: Path, step: str
) -> None:
    """Rustup aliases, global options, and selectors cannot bypass the pin."""
    _write_toolchain_guard_fixture(tmp_path, step)

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize(
    "step",
    [
        "run: rustup toolchain add 1.100.0",
        "run: rustup toolchain update 1.100.0",
        "run: rustup override add 1.100.0",
        "run: rustup -q default 1.100.0",
        "run: rustup --verbose toolchain install 1.100.0",
        "run: rustup +1.100.0 cargo build --release",
    ],
)
def test_workflow_rust_toolchain_guard_accepts_pinned_rustup_aliases(
    tmp_path: Path, step: str
) -> None:
    """Rustup aliases and global options retain valid pinned setups."""
    _write_toolchain_guard_fixture(tmp_path, step)

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize(
    "step",
    [
        """run: |
          bash \\
            <<'EOF'
          rustup toolchain install stable
          EOF""",
        """run: |
          cat <<'EOF' |
          set -e
          rustup toolchain install stable
          EOF
          bash""",
    ],
)
def test_workflow_rust_toolchain_guard_rejects_continued_shell_heredoc_drift(
    tmp_path: Path, step: str
) -> None:
    """Continued shell commands and pipelines cannot hide heredoc execution."""
    _write_toolchain_guard_fixture(tmp_path, step)

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize(
    "step",
    [
        """run: |
          bash \\
            <<'EOF'
          rustup toolchain install 1.100.0
          EOF""",
        """run: |
          cat <<'EOF' |
          set -e
          rustup toolchain install 1.100.0
          EOF
          bash""",
    ],
)
def test_workflow_rust_toolchain_guard_accepts_continued_shell_heredoc_pins(
    tmp_path: Path, step: str
) -> None:
    """Complete continued commands retain valid pinned heredoc scripts."""
    _write_toolchain_guard_fixture(tmp_path, step)

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize(
    "step",
    [
        'run: echo "$(rustup toolchain install stable)"',
        'run: OUT="$(cargo +stable build --release)"',
        "run: X=`rustup default stable`",
        'run: v="$(rustup default stable)"',
        r'run: OUT="`echo \`rustup default stable\``"',
        r'run: OUT="`echo \$(rustup default stable)`"',
    ],
)
def test_workflow_rust_toolchain_guard_rejects_ordinary_substitution_drift(
    tmp_path: Path, step: str
) -> None:
    """Quoted and backtick substitutions in plain shell steps are audited."""
    _write_toolchain_guard_fixture(tmp_path, step)

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize(
    "step",
    [
        'run: echo "$(rustup toolchain install 1.100.0)"',
        'run: OUT="$(cargo +1.100.0 build --release)"',
        "run: X=`rustup default 1.100.0`",
        'run: v="$(rustup default 1.100.0)"',
        r'run: OUT="`echo \`rustup default 1.100.0\``"',
        r'run: OUT="`echo \$(rustup default 1.100.0)`"',
        "run: echo '$(rustup toolchain install stable)'",
        'run: echo "\\$(rustup toolchain install stable)"',
        'run: echo "\\`rustup toolchain install stable\\`"',
    ],
)
def test_workflow_rust_toolchain_guard_accepts_ordinary_substitution_pins(
    tmp_path: Path, step: str
) -> None:
    """Pinned substitutions pass while quoted or escaped text stays inert."""
    _write_toolchain_guard_fixture(tmp_path, step)

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_rejects_docker_ordinary_substitution_drift(
    tmp_path: Path,
) -> None:
    """Docker RUN substitutions receive the same ordinary-text audit."""
    _write_toolchain_guard_fixture(tmp_path, "run: rustup install 1.100.0")
    (tmp_path / "Dockerfile").write_text('RUN v="$(rustup default stable)"\n')

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_accepts_docker_ordinary_substitution_pin(
    tmp_path: Path,
) -> None:
    """Docker RUN substitutions accept the exact pinned compiler."""
    _write_toolchain_guard_fixture(tmp_path, "run: rustup install 1.100.0")
    (tmp_path / "Dockerfile").write_text('RUN v="$(rustup default 1.100.0)"\n')

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize("operator", ["|", "|&"])
@pytest.mark.parametrize("consumer", ["bash", "env \\\n          bash"])
def test_workflow_rust_toolchain_guard_rejects_post_delimiter_pipeline_drift(
    tmp_path: Path, consumer: str, operator: str
) -> None:
    """A continued post-delimiter pipeline executes the heredoc body."""
    _write_toolchain_guard_fixture(
        tmp_path,
        f"""run: |
          cat <<'EOF' {operator}
          set -e
          rustup toolchain install stable
          EOF
          {consumer}""",
    )

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize("operator", ["|", "|&"])
@pytest.mark.parametrize("consumer", ["bash", "env \\\n          bash"])
def test_workflow_rust_toolchain_guard_accepts_post_delimiter_pipeline_pins(
    tmp_path: Path, consumer: str, operator: str
) -> None:
    """Continued post-delimiter pipelines retain valid pinned scripts."""
    _write_toolchain_guard_fixture(
        tmp_path,
        f"""run: |
          cat <<'EOF' {operator}
          set -e
          rustup toolchain install 1.100.0
          EOF
          {consumer}""",
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize("consumer", ["bash -c '", "env \\\n          bash -c '"])
def test_workflow_rust_toolchain_guard_rejects_multiline_pipeline_command_drift(
    tmp_path: Path, consumer: str
) -> None:
    """Multiline quoted pipeline commands receive a complete drift audit."""
    _write_toolchain_guard_fixture(
        tmp_path,
        f"""run: |
          cat <<'EOF' |
          rustup toolchain install 1.100.0
          EOF
          {consumer}
          rustup toolchain install stable
          '""",
    )

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize("consumer", ["bash -c '", "env \\\n          bash -c '"])
def test_workflow_rust_toolchain_guard_accepts_multiline_pipeline_command_pins(
    tmp_path: Path, consumer: str
) -> None:
    """Direct and env-wrapped multiline commands accept the exact pin."""
    _write_toolchain_guard_fixture(
        tmp_path,
        f"""run: |
          cat <<'EOF' |
          rustup toolchain install 1.100.0
          EOF
          {consumer}
          rustup toolchain install 1.100.0
          '""",
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_rejects_unterminated_pipeline_command(
    tmp_path: Path,
) -> None:
    """An actually unterminated quoted RHS still fails closed at EOF."""
    _write_toolchain_guard_fixture(
        tmp_path,
        """run: |
          cat <<'EOF' |
          rustup toolchain install 1.100.0
          EOF
          bash -c '""",
    )

    with pytest.raises(AssertionError, match="cannot be parsed"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize("separator", ["", "# end of env command"])
def test_workflow_rust_toolchain_guard_accepts_terminated_pipeline_rhs_data(
    tmp_path: Path, separator: str
) -> None:
    """Blank and comment lines end a continued RHS before independent bash."""
    _write_toolchain_guard_fixture(
        tmp_path,
        f"""run: |
          cat <<'EOF' |
          set -e
          rustup toolchain install stable
          EOF
          env \\
          {separator}
          bash -c 'rustup toolchain install 1.100.0'""",
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize("operator", ["||", "&&"])
def test_workflow_rust_toolchain_guard_accepts_post_delimiter_list_literal_data(
    tmp_path: Path, operator: str
) -> None:
    """Logical operators do not pipe heredoc data into a later shell."""
    _write_toolchain_guard_fixture(
        tmp_path,
        f"""run: |
          cat <<'EOF' {operator}
          set -e
          rustup toolchain install stable
          EOF
          bash -c 'rustup toolchain install 1.100.0'""",
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize("operator", ["||", "&&"])
def test_workflow_rust_toolchain_guard_rejects_post_delimiter_list_command_drift(
    tmp_path: Path, operator: str
) -> None:
    """Commands after logical operators retain their own toolchain audit."""
    _write_toolchain_guard_fixture(
        tmp_path,
        f"""run: |
          cat <<'EOF' {operator}
          set -e
          rustup toolchain install 1.100.0
          EOF
          bash -c 'rustup toolchain install stable'""",
    )

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_rejects_unquoted_heredoc_expansion_drift(
    tmp_path: Path,
) -> None:
    """Command substitution executes even when the heredoc consumer is cat."""
    _write_toolchain_guard_fixture(
        tmp_path,
        """run: |
          cat <<EOF
          $(rustup toolchain install stable)
          EOF""",
    )

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_accepts_unquoted_heredoc_expansion_pin(
    tmp_path: Path,
) -> None:
    """Only executable expansions, not literal data, need shell auditing."""
    _write_toolchain_guard_fixture(
        tmp_path,
        """run: |
          cat <<EOF
          $(rustup toolchain install 1.100.0)
          EOF""",
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_rejects_docker_unquoted_heredoc_expansion(
    tmp_path: Path,
) -> None:
    """Docker data heredocs also execute unquoted command substitution."""
    _write_toolchain_guard_fixture(tmp_path, "run: rustup install 1.100.0")
    (tmp_path / "Dockerfile").write_text(
        "RUN cat <<EOF\n$(rustup toolchain install stable)\nEOF\n"
    )

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize(
    "step",
    [
        """run: |
          cat <<'EOF'
          $(rustup toolchain install stable)
          EOF""",
        """run: |
          rustup toolchain install 1.100.0
          cat <<'EOF' # Documentation, not bash
          it's literal data
          EOF""",
        """run: |
          rustup toolchain install 1.100.0
          cat <<'EOF'
          rustup toolchain install stable
          EOF
          bash -c 'rustup toolchain install 1.100.0'""",
    ],
)
def test_workflow_rust_toolchain_guard_accepts_quoted_heredoc_literal_data(
    tmp_path: Path, step: str
) -> None:
    """Quoted bodies stay inert across comments and independent commands."""
    _write_toolchain_guard_fixture(tmp_path, step)

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_rejects_escaped_hash_drift(
    tmp_path: Path,
) -> None:
    """Escaped whitespace does not start a comment before an adjacent hash."""
    _write_toolchain_guard_fixture(
        tmp_path,
        """run: |
          label=wheel\\ #1; rustup toolchain install stable""",
    )

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_accepts_escaped_hash_pin(
    tmp_path: Path,
) -> None:
    """Escaped-space words and genuine comments preserve pinned commands."""
    _write_toolchain_guard_fixture(
        tmp_path,
        """run: |
          label=wheel\\ #1; rustup toolchain install 1.100.0
          label=wheel # a genuine comment
          rustup toolchain install 1.100.0""",
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize("literal", ["(", ")"])
def test_workflow_rust_toolchain_guard_accepts_quoted_command_substitution_parentheses(
    tmp_path: Path, literal: str
) -> None:
    """Quoted parentheses are data, not command-substitution delimiters."""
    _write_toolchain_guard_fixture(
        tmp_path,
        f"""run: |
          rustup toolchain install 1.100.0
          cat <<EOF
          $(printf '%s' '{literal}')
          EOF""",
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_rejects_command_after_quoted_parenthesis(
    tmp_path: Path,
) -> None:
    """A quoted closing parenthesis cannot truncate later compiler drift."""
    _write_toolchain_guard_fixture(
        tmp_path,
        """run: |
          cat <<EOF
          $(printf '%s' ')'; rustup toolchain install stable)
          EOF""",
    )

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_rejects_command_after_commented_parenthesis(
    tmp_path: Path,
) -> None:
    """A commented closing parenthesis cannot hide subsequent commands."""
    _write_toolchain_guard_fixture(
        tmp_path,
        """run: |
          cat <<EOF
          $(
            # )
            rustup toolchain install stable
          )
          EOF""",
    )

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_accepts_commented_heredoc_backslash(
    tmp_path: Path,
) -> None:
    """A backslash inside a trailing comment does not continue the command."""
    _write_toolchain_guard_fixture(
        tmp_path,
        """run: |
          rustup toolchain install 1.100.0
          cat <<'EOF' # example \\
          rustup toolchain install stable
          EOF""",
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_rejects_nested_command_substitution_drift(
    tmp_path: Path,
) -> None:
    """Double-quoted nested substitutions execute and require auditing."""
    _write_toolchain_guard_fixture(
        tmp_path,
        """run: |
          cat <<EOF
          $(echo "$(rustup toolchain install stable)")
          EOF""",
    )

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize(
    "command",
    [
        '$(echo "$(rustup toolchain install 1.100.0)")',
        "$(echo '$(rustup toolchain install stable)')",
    ],
)
def test_workflow_rust_toolchain_guard_accepts_nested_command_substitution_pins(
    tmp_path: Path, command: str
) -> None:
    """Nested pinned commands pass while single-quoted substitutions stay inert."""
    _write_toolchain_guard_fixture(
        tmp_path,
        f"""run: |
          cat <<EOF
          {command}
          EOF""",
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize(
    "command",
    [
        '$(echo "`rustup toolchain install stable`")',
        '`echo "$(rustup toolchain install stable)"`',
    ],
)
def test_workflow_rust_toolchain_guard_rejects_mixed_substitution_drift(
    tmp_path: Path, command: str
) -> None:
    """Backtick and parenthesized substitutions recurse in both directions."""
    _write_toolchain_guard_fixture(
        tmp_path,
        f"""run: |
          cat <<EOF
          {command}
          EOF""",
    )

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize(
    "command",
    [
        '$(echo "`rustup toolchain install 1.100.0`")',
        '`echo "$(rustup toolchain install 1.100.0)"`',
        "$(echo '`rustup toolchain install stable`')",
        "`echo '$(rustup toolchain install stable)'`",
    ],
)
def test_workflow_rust_toolchain_guard_accepts_mixed_substitution_pins(
    tmp_path: Path, command: str
) -> None:
    """Mixed pinned commands pass while single-quoted substitutions stay inert."""
    _write_toolchain_guard_fixture(
        tmp_path,
        f"""run: |
          cat <<EOF
          {command}
          EOF""",
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_rejects_case_substitution_drift(
    tmp_path: Path,
) -> None:
    """A case-arm parenthesis cannot hide later compiler drift."""
    _write_toolchain_guard_fixture(
        tmp_path,
        """run: |
          cat <<EOF
          $(case x in x) rustup toolchain install stable ;; esac)
          EOF""",
    )

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_accepts_case_substitution_pin(
    tmp_path: Path,
) -> None:
    """Case-arm parentheses preserve valid pinned command substitution."""
    _write_toolchain_guard_fixture(
        tmp_path,
        """run: |
          cat <<EOF
          $(case x in x) rustup toolchain install 1.100.0 ;; esac)
          EOF""",
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize(
    "command",
    [
        "$(if true; then case x in x) rustup toolchain install stable ;; esac; fi)",
        "$({ case x in x) rustup toolchain install stable ;; esac; })",
        "$(! case x in x) rustup toolchain install stable ;; esac)",
    ],
)
def test_workflow_rust_toolchain_guard_rejects_compound_case_substitution_drift(
    tmp_path: Path, command: str
) -> None:
    """Case arms in compound commands cannot truncate executable drift."""
    _write_toolchain_guard_fixture(
        tmp_path,
        f"""run: |
          cat <<EOF
          {command}
          EOF""",
    )

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize(
    "command",
    [
        "$(if true; then case x in x) rustup toolchain install 1.100.0 ;; esac; fi)",
        "$({ case x in x) rustup toolchain install 1.100.0 ;; esac; })",
        "$(! case x in x) rustup toolchain install 1.100.0 ;; esac)",
    ],
)
def test_workflow_rust_toolchain_guard_accepts_compound_case_substitution_pins(
    tmp_path: Path, command: str
) -> None:
    """Compound case statements preserve valid pinned commands."""
    _write_toolchain_guard_fixture(
        tmp_path,
        f"""run: |
          cat <<EOF
          {command}
          EOF""",
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_accepts_backtick_comment(
    tmp_path: Path,
) -> None:
    """A backtick inside a trailing comment still closes the substitution."""
    _write_toolchain_guard_fixture(
        tmp_path,
        """run: |
          rustup toolchain install 1.100.0
          cat <<EOF
          `printf done # rustup toolchain install stable`
          EOF""",
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_accepts_empty_case_stage(
    tmp_path: Path,
) -> None:
    """An empty case pattern list closes without an arm or parse error."""
    _write_toolchain_guard_fixture(
        tmp_path,
        """run: |
          rustup toolchain install 1.100.0
          cat <<EOF
          $(case x in esac)
          EOF""",
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_accepts_case_stage_pattern(
    tmp_path: Path,
) -> None:
    """A pattern named case is not a nested case statement."""
    _write_toolchain_guard_fixture(
        tmp_path,
        """run: |
          rustup toolchain install 1.100.0
          cat <<EOF
          $(case case in
          case ) rustup toolchain install 1.100.0 ;; esac)
          EOF""",
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize(
    "command",
    [
        "$(case x in x|esac) rustup toolchain install stable ;; esac)",
        "$(time case x in x) rustup toolchain install stable ;; esac)",
    ],
)
def test_workflow_rust_toolchain_guard_rejects_case_stage_drift(
    tmp_path: Path, command: str
) -> None:
    """Pattern keywords and time prefixes cannot hide case-arm drift."""
    _write_toolchain_guard_fixture(
        tmp_path,
        f"""run: |
          cat <<EOF
          {command}
          EOF""",
    )

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize(
    "command",
    [
        "$(case x in x|esac) rustup toolchain install 1.100.0 ;; esac)",
        "$(time case x in x) rustup toolchain install 1.100.0 ;; esac)",
    ],
)
def test_workflow_rust_toolchain_guard_accepts_case_stage_pins(
    tmp_path: Path, command: str
) -> None:
    """Pattern alternatives and time-prefixed case retain pinned commands."""
    _write_toolchain_guard_fixture(
        tmp_path,
        f"""run: |
          cat <<EOF
          {command}
          EOF""",
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_accepts_commented_case_stage(
    tmp_path: Path,
) -> None:
    """A comment after a final arm does not reopen case-pattern parsing."""
    _write_toolchain_guard_fixture(
        tmp_path,
        """run: |
          cat <<EOF
          $(case x in x) rustup toolchain install 1.100.0 ;; # pinned arm
          esac)
          EOF""",
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_rejects_time_option_case_drift(
    tmp_path: Path,
) -> None:
    """The time -p option cannot hide a following case command."""
    _write_toolchain_guard_fixture(
        tmp_path,
        """run: |
          cat <<EOF
          $(time -p case x in x) rustup toolchain install stable ;; esac)
          EOF""",
    )

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_accepts_time_option_case_pin(
    tmp_path: Path,
) -> None:
    """The time -p option retains valid pinned case commands."""
    _write_toolchain_guard_fixture(
        tmp_path,
        """run: |
          cat <<EOF
          $(time -p case x in x) rustup toolchain install 1.100.0 ;; esac)
          EOF""",
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_rejects_extglob_case_stage_drift(
    tmp_path: Path,
) -> None:
    """Extglob grouping cannot close the case arm before stable drift."""
    _write_toolchain_guard_fixture(
        tmp_path,
        """run: |
          cat <<EOF
          $(case x in @(x|y)) rustup toolchain install stable ;; esac)
          EOF""",
    )

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_accepts_extglob_case_stage_pin(
    tmp_path: Path,
) -> None:
    """Extglob grouping preserves the actual case-arm delimiter."""
    _write_toolchain_guard_fixture(
        tmp_path,
        """run: |
          cat <<EOF
          $(case x in @(x|y)) rustup toolchain install 1.100.0 ;; esac)
          EOF""",
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_accepts_commented_empty_case_stage(
    tmp_path: Path,
) -> None:
    """An empty-case comment does not become a pattern token."""
    _write_toolchain_guard_fixture(
        tmp_path,
        """run: |
          rustup toolchain install 1.100.0
          cat <<EOF
          $(case x in # empty
          esac)
          EOF""",
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize("pattern", ["x", "x|y"])
def test_workflow_rust_toolchain_guard_rejects_optional_arm_case_stage_drift(
    tmp_path: Path, pattern: str
) -> None:
    """An optional arm opener is not a nested pattern group."""
    _write_toolchain_guard_fixture(
        tmp_path,
        f"""run: |
          cat <<EOF
          $(case x in ({pattern}) rustup toolchain install stable ;; esac)
          EOF""",
    )

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize("pattern", ["x", "x|y"])
def test_workflow_rust_toolchain_guard_accepts_optional_arm_case_stage_pin(
    tmp_path: Path, pattern: str
) -> None:
    """An optional arm opener preserves the pinned arm body."""
    _write_toolchain_guard_fixture(
        tmp_path,
        f"""run: |
          cat <<EOF
          $(case x in ({pattern}) rustup toolchain install 1.100.0 ;; esac)
          EOF""",
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize("pattern", ["'x'esac", "\\xesac"])
def test_workflow_rust_toolchain_guard_rejects_prefixed_case_stage_drift(
    tmp_path: Path, pattern: str
) -> None:
    """Quoted and escaped pattern prefixes cannot trigger empty-case closure."""
    _write_toolchain_guard_fixture(
        tmp_path,
        f"""run: |
          cat <<EOF
          $(case xesac in {pattern}) rustup toolchain install stable ;; esac)
          EOF""",
    )

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


@pytest.mark.parametrize("pattern", ["'x'esac", "\\xesac"])
def test_workflow_rust_toolchain_guard_accepts_prefixed_case_stage_pins(
    tmp_path: Path, pattern: str
) -> None:
    """Quoted and escaped pattern prefixes preserve valid pinned arms."""
    _write_toolchain_guard_fixture(
        tmp_path,
        f"""run: |
          cat <<EOF
          $(case xesac in {pattern}) rustup toolchain install 1.100.0 ;; esac)
          EOF""",
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_rejects_escaped_command_drift(
    tmp_path: Path,
) -> None:
    """An escaped command at substitution start still receives a pin audit."""
    _write_toolchain_guard_fixture(
        tmp_path,
        """run: |
          cat <<EOF
          $(\\rustup toolchain install stable)
          EOF""",
    )

    with pytest.raises(AssertionError, match="expected workspace Rust toolchain"):
        _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_workflow_rust_toolchain_guard_accepts_escaped_command_pin(
    tmp_path: Path,
) -> None:
    """An escaped pinned command at substitution start does not crash parsing."""
    _write_toolchain_guard_fixture(
        tmp_path,
        """run: |
          cat <<EOF
          $(\\rustup toolchain install 1.100.0)
          EOF""",
    )

    _assert_workflow_rust_toolchains_match_pin(tmp_path)


def test_bootstrap_is_explicit_and_platform_scoped() -> None:
    """Preinstall declared Rust components and scope the required native linker."""
    document = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/actions/setup-aiperf-tools/action.yml").read_text()
    )
    steps = document["runs"]["steps"]
    assert any(step.get("uses") == "astral-sh/setup-uv@v7" for step in steps)
    # CI installs the toolchain with the generated rustup step, which
    # reads the channel from rust-toolchain.toml in rust/.
    rust_toolchain = next(step for step in steps if step.get("name") == RUSTUP_STEP)
    declared_toolchain = tomllib.loads((ROOT / "rust-toolchain.toml").read_text())[
        "toolchain"
    ]
    assert rust_toolchain["working-directory"] == "rust"
    assert "rust-toolchain.toml)" in rust_toolchain["run"]
    assert 'rustup toolchain install "${channel}"' in rust_toolchain["run"]
    installed_components = set(
        re.split(r"[\s,]+", rust_toolchain["env"]["RUST_COMPONENTS"].strip())
    )
    # Rustfmt hooks run concurrently: no process may discover a missing
    # manifest-requested component and try to install it lazily.
    assert set(declared_toolchain["components"]) <= installed_components
    linker = next(step for step in steps if "apt-get" in step.get("run", ""))
    assert "runner.os == 'Linux'" in linker["if"]
    assert "runner.arch == 'X64'" in linker["if"]
    assert "inputs.native-build == 'true'" in linker["if"]
    assert "clang mold" in linker["run"]
    assert not any("uv sync" in step.get("run", "") for step in steps)


def test_native_parent_cleanup_serial_owns_exact_leased_cli_suite(toolbox) -> None:
    """Use the native lease and exact serial CLI/fsio selectors."""
    result, commands = toolbox(
        "test-cli-native-parent-cleanup-serial",
        "NATIVE_PARENT_CLEANUP_OS=Linux",
        "TEST_THREADS=8",
        "CI=false",
    )
    assert result.returncode == 0, result.stderr
    command = commands[0]
    assert command[:5] == [
        "tools/cargo_test_suites.py",
        "--suite",
        "native_profile_graph_cleanup",
        "--test-threads",
        "1",
    ]
    owner = command.index("tools/native_executable_snapshot.py")
    assert command[owner : owner + 5] == [
        "tools/native_executable_snapshot.py",
        "--cargo-test",
        "--",
        "cargo",
        "test",
    ]
    assert command[command.index("-p") + 1] == "aiperf"
    assert command[command.index("--test") + 1] == "integration"
    assert command[command.index("--features") + 1] == "test-util"
    assert "--all-features" not in command
    assert "--no-default-features" not in command
    assert "CARGO_TARGET_DIR=" in result.stdout

    pid1 = next(
        (
            command
            for command in commands
            if any(
                "live_pid1_parent_does_not_trigger_parent_death_guard" in argument
                for argument in command
            )
        ),
        None,
    )
    if pid1 is None:
        assert len(commands) == 1
        assert (
            "SKIP live PID-1 parent-death control: user/PID namespace capability unavailable (not PASS)"
            in result.stdout
        )
    else:
        assert len(commands) == 2
        assert pid1[:5] == [
            "tools/cargo_test_suites.py",
            "--suite",
            "fsio::process::tests::live_pid1_parent_does_not_trigger_parent_death_guard",
            "--test-threads",
            "1",
        ]
        assert pid1[pid1.index("-p") + 1] == "aiperf-core"
        assert "--lib" in pid1
        assert pid1[pid1.index("--features") + 1] == "test-util"
        assert "--all-features" not in pid1
        assert "--no-default-features" not in pid1
    source = (ROOT / "crates/core/src/fsio/process/tests.rs").read_text()
    assert re.search(
        r'#\[ignore = "requires an isolated user/PID namespace through unshare"\]'
        r"\s+fn live_pid1_parent_does_not_trigger_parent_death_guard\(",
        source,
    )


@pytest.mark.parametrize(
    "ci,expected_status,expected_marker",
    [("false", 0, "SKIP"), ("true", None, "FAIL")],
)
def test_native_parent_cleanup_capability_unavailable_is_explicit(
    toolbox, ci: str, expected_status: int | None, expected_marker: str
) -> None:
    """Only non-CI hosts may skip; required CI fails closed when PID-1 cannot run."""
    result, commands = toolbox(
        "test-cli-native-parent-cleanup-serial",
        "NATIVE_PARENT_CLEANUP_OS=Linux",
        f"CI={ci}",
        "NATIVE_PARENT_CLEANUP_UNSHARE=false",
    )
    if expected_status is None:
        assert result.returncode != 0, result.stderr
    else:
        assert result.returncode == expected_status, result.stderr
    assert len(commands) == 1
    assert (
        f"{expected_marker} live PID-1 parent-death control: user/PID namespace capability unavailable"
        in result.stdout
    )


def test_native_parent_cleanup_nonlinux_is_visible_unavailable(toolbox) -> None:
    """A platform without the required process evidence is not a zero-test pass."""
    result, commands = toolbox(
        "test-cli-native-parent-cleanup-serial", "NATIVE_PARENT_CLEANUP_OS=Darwin"
    )
    assert result.returncode == 0, result.stderr
    assert commands == []
    assert "SKIP native profile-parent cleanup" in result.stdout
    assert "unavailable (not PASS)" in result.stdout


def test_runtime_serial_tier_includes_native_parent_cleanup(toolbox) -> None:
    """The umbrella retains the hard parent proof, not the advisory calibration."""
    result, commands = toolbox(
        "test-runtime-timing-serial", "NATIVE_PARENT_CLEANUP_OS=Linux", "CI=false"
    )
    assert result.returncode == 0, result.stderr
    assert any(
        "phase_integration::scheduled_real_mock" in command for command in commands
    )
    assert any("native_profile_graph_cleanup" in command for command in commands)

    advisory_result, combined_commands = toolbox(
        "test-runtime-calibration-serial", "NATIVE_PARENT_CLEANUP_OS=Linux"
    )
    advisory_commands = combined_commands[len(commands) :]
    assert advisory_result.returncode == 0, advisory_result.stderr
    assert any(
        "phase_integration::scheduled_real_mock" in command
        for command in advisory_commands
    )
    assert all(
        "native_profile_graph_cleanup" not in command for command in advisory_commands
    )


@pytest.mark.parametrize(
    "target",
    [
        "test-config-schema-codegen",
        "test-clap-surface-grammar",
        "test-runtime-timing-serial",
        "test-core-clock-serial",
        "test-cli-native-parent-cleanup-serial",
        "test-native-unit-timing-serial",
        "test-cli-native-unit-integration",
        "test-accuracy-parity",
        "test-e2e-rust-eval-fake",
        "test-e2e-rust-eval-observe-interference",
    ],
)
@pytest.mark.parametrize("override", ["FILTER=unrelated", "TEST_ARGS=--ignored"])
def test_named_suite_gates_reject_ad_hoc_filters(
    toolbox, target: str, override: str
) -> None:
    """Never weaken an exact named gate through an extra harness selector."""
    result, commands = toolbox(target, override)
    assert result.returncode != 0
    assert "Named suite gates own exact filters" in result.stderr
    assert commands == []


def test_integration_ci_collects_only_the_live_artifact_suites(
    toolbox,
) -> None:
    """Every suite the target hands to pytest exists and asserts live artifacts."""
    result, commands = toolbox("integration-tests-ci", "VENV_PYTHON=$(PYTHON)")
    assert result.returncode == 0, result.stderr
    # The live suites spawn the native mock, so it is built first.
    build, argv = commands
    assert build[:5] == [
        "build",
        "-p",
        "aiperf-mock-server",
        "--bin",
        "aiperf-mock-server",
    ]
    for path in (
        "tests/component_integration",
        "tests/integration/kubernetes",
        "tests/integration/accuracy",
        "tests/integration/plot",
        "tests/integration/test_search_recipes.py",
        "tests/integration/test_multi_run_confidence.py",
        "tests/integration/test_plot_integration.py",
    ):
        assert path in argv
        # Every path handed to pytest must exist. Pinning the argument alone
        # cannot catch a directory this repository deletes: pytest exits
        # non-zero on a missing path, so the gate fails before any retained
        # suite runs, and the pinned expectation happily agrees with the stale
        # Makefile line. `tests/integration/operator` was exactly that.
        assert (ROOT / path).exists(), f"{path} is passed to pytest but does not exist"
    assert "tests/integration" not in argv
    assert "--continue-on-collection-errors" not in argv
    assert not any(argument.startswith("--ignore") for argument in argv)


def _registered_cli_integration_modules() -> set[str]:
    """Every module the `aiperf` integration test root actually declares."""
    root = ROOT / crate_directory("aiperf") / "tests" / "integration.rs"
    source = root.read_text(encoding="utf-8")
    return set(re.findall(r"^mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", source, re.M))


def _suite_variables() -> dict[str, list[str]]:
    """The `*_suites` Makefile variables that are plain, unconditional lists.

    Values containing `$(...)` are conditionals such as
    ``$(if $(filter Linux,$(RUNTIME_TIMING_OS)),console_sinks::...)``. Expanding
    those as whitespace-separated tokens invents names that are not selectors, so
    they are skipped here; `test_migrated_cli_native_suites_keep_ordinary_hard_ci_ownership`
    pins their members against the sources instead.
    """
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    # A definition continues over a trailing backslash.
    makefile = re.sub(r"\\\n\s*", " ", makefile)
    variables: dict[str, list[str]] = {}
    for name, value in re.findall(
        r"^([A-Za-z_][A-Za-z0-9_]*_suites)\s*=\s*(.*)$", makefile, re.M
    ):
        if "$(" not in value:
            variables[name] = value.split()
    return variables


def _cli_suite_selectors() -> list[str]:
    """Suite names handed to `owned_suite_test`, which always targets aiperf.

    The macro hard-codes `cargo test -p aiperf --test integration`, so a
    selector from any other package compiles to nothing. The argument list is
    delimited by its own closing paren, not the end of the line: one call nests
    inside `$(if ...)` next to a fallback printf. Plain `*_suites` variables are
    expanded so their members are checked too; a variable whose value contains
    `$(...)` is a conditional and is skipped, so its members are not checked here
    even when Make would expand them on this platform. `_suite_variables` records
    that split, and the pinned test covers the conditional members.
    """
    call = "$(call owned_suite_test,"
    variables = _suite_variables()
    selectors = []
    for line in (ROOT / "Makefile").read_text(encoding="utf-8").splitlines():
        start = line.find(call)
        if start < 0:
            continue
        index = start + len(call)
        argument_list = []
        while index < len(line) and line[index] != ")":
            if line.startswith("$(", index):
                # Skip the whole nested reference, including its own parens.
                end = line.index(")", index)
                selectors.extend(variables.get(line[index + 2 : end], ()))
                index = end + 1
                continue
            argument_list.append(line[index])
            index += 1
        selectors.extend("".join(argument_list).split())
    return selectors


def test_cli_suite_selectors_name_a_registered_integration_module() -> None:
    """Every `owned_suite_test` selector resolves inside aiperf's test root.

    `tools/cargo_test_suites.py` fails the whole target with "no compiled tests
    in the test listing" when a selector matches nothing, so a module that moves
    to another crate takes the entire named gate red rather than dropping one
    suite. Registration is the right invariant: a moved suite still runs where
    it lives, so the correction for a stale selector is to drop it, never to
    re-add a foreign package.
    """
    selectors = _cli_suite_selectors()
    # Anti-vacuity: a broken parse must not make this check silently pass.
    assert selectors, "no owned_suite_test selectors were parsed from the Makefile"
    registered = _registered_cli_integration_modules()
    assert registered, "the aiperf integration test root declares no modules"
    unregistered = [
        selector for selector in selectors if selector.split("::")[0] not in registered
    ]
    assert unregistered == [], (
        "these owned_suite_test selectors name no module in aiperf's "
        f"tests/integration.rs: {unregistered}"
    )


def test_install_selects_only_the_public_binary(toolbox) -> None:
    """Do not install auxiliary generator executables as product commands."""
    result, commands = toolbox("install")
    assert result.returncode == 0, result.stderr
    assert commands[0][commands[0].index("--bin") + 1] == "aiperf"


def test_copyright_paths_keep_shell_word_boundaries(toolbox) -> None:
    """Preserve a quoted source path as one copyright-helper argument."""
    result, commands = toolbox("add-copyright", "ARGS='file with spaces.py'")
    assert result.returncode == 0, result.stderr
    assert commands[0] == ["tools/add_copyright.py", "file with spaces.py"]


def test_copyright_rejects_paths_as_make_goals(toolbox) -> None:
    """Reject the lossy filename-as-Make-goal convention."""
    result, commands = toolbox("add-copyright", "file with spaces.py")
    assert result.returncode != 0
    assert "using ARGS" in result.stderr
    assert not commands


def _native_license_hook() -> dict:
    """The pre-commit hook that licenses native files.

    A repository whose root also holds other products runs a dedicated
    ``add-license-rust`` hook; otherwise the native helper is ``add-license``.
    """
    document = yaml.safe_load((REPOSITORY_ROOT / ".pre-commit-config.yaml").read_text())
    hooks = {hook["id"]: hook for repo in document["repos"] for hook in repo["hooks"]}
    for hook_id in ("add-license-rust", "add-license"):
        if hook_id in hooks:
            return hooks[hook_id]
    raise AssertionError("no native add-license hook is configured")


def _license_hook_touches(hook: dict, path: str) -> bool:
    """Whether pre-commit would pass ``path`` to ``hook``."""
    files = hook.get("files")
    exclude = hook.get("exclude")
    return (files is None or re.search(files, path) is not None) and not (
        exclude and re.search(exclude, path)
    )


def test_license_hook_preserves_a_real_filename_with_spaces(tmp_path: Path) -> None:
    """Exercise the real license helper through its direct hook entrypoint."""
    hook = _native_license_hook()
    # The hook runs from the repository root.
    assert shlex.split(hook["entry"]) == ["python", "rust/tools/add_copyright.py"]
    path = tmp_path / "file with spaces.py"
    path.write_text('print("example")\n')
    result = subprocess.run(
        [sys.executable, "rust/tools/add_copyright.py", str(path)],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "SPDX-FileCopyrightText" in path.read_text()
    assert 'print("example")' in path.read_text()


def test_license_hook_leaves_native_generated_env_docs_to_the_generator() -> None:
    """Preserve byte-owned generated content, not normal neighbors."""
    hook = _native_license_hook()
    document = rust_env_docs.DOCUMENT.relative_to(REPOSITORY_ROOT).as_posix()
    assert not _license_hook_touches(hook, document), document
    assert _license_hook_touches(hook, "rust/tools/rust_env_docs.py")
    generated = (REPOSITORY_ROOT / document).read_bytes()
    _assert_native_env_doc_header(generated)


def _assert_native_env_doc_header(generated: bytes) -> bytes:
    # Windows Git checkouts may use CRLF; this test checks prefix ownership only.
    generated = generated.replace(b"\r\n", b"\n")
    assert generated.startswith(
        rust_env_docs.DOCUMENT_HEADER
        + b"<!-- markdownlint-disable -->\n<!-- vale off -->\n"
    )
    assert generated.count(rust_env_docs.DOCUMENT_HEADER) == 1
    return generated


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_native_env_doc_header_accepts_checkout_newlines(newline: bytes) -> None:
    """Accept LF and CRLF checkouts without changing the normalized bytes."""
    body = (
        b"<!-- markdownlint-disable -->\n<!-- vale off -->\n"
        b"# Native Rust Environment Variables\n\n"
        b"| old row | unchanged |\n| new main row | retained |\n"
    )
    generated = rust_env_docs.DOCUMENT_HEADER + body
    assert _assert_native_env_doc_header(generated.replace(b"\n", newline)) == generated


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
@pytest.mark.parametrize(
    "mutation", ["duplicate_header", "trailing_duplicate_header", "body_prefix_drift"]
)
def test_native_env_doc_header_rejects_content_drift(
    newline: bytes, mutation: str
) -> None:
    """Reject duplicated headers and prefix drift on either newline form."""
    generated = (
        rust_env_docs.DOCUMENT_HEADER
        + b"<!-- markdownlint-disable -->\n<!-- vale off -->\n"
    )
    if mutation == "duplicate_header":
        generated = rust_env_docs.DOCUMENT_HEADER + generated
    elif mutation == "trailing_duplicate_header":
        generated += rust_env_docs.DOCUMENT_HEADER
    else:
        generated = generated.replace(b"<!-- vale off -->", b"<!-- vale on -->")
    with pytest.raises(AssertionError):
        _assert_native_env_doc_header(generated.replace(b"\n", newline))


def test_setup_provisions_the_requested_virtualenv(toolbox) -> None:
    """Synchronize the locked environment consumed by subsequent test targets."""
    result, commands = toolbox("setup", "VENV_PATH=custom env")
    assert result.returncode == 0, result.stderr
    assert commands[0][0] == "sync"
    assert "--locked" in commands[0]
    assert commands[0][commands[0].index("--extra") + 1] == "dev"
    assert 'UV_PROJECT_ENVIRONMENT="custom env"' in result.stdout


def test_tool_execution_does_not_discover_project(toolbox) -> None:
    """Standalone tools and YAML helpers never implicitly sync the project."""
    for target in ("python-lint", "python-fmt-check", "precommit", "wheel"):
        result, commands = toolbox(target)
        assert result.returncode == 0, result.stderr
        assert commands[-1][:2] == ["tool", "run"]
    for target in ("check-ruff-baselined",):
        result, commands = toolbox(target)
        assert result.returncode == 0, result.stderr
        assert commands[-1][:2] == ["run", "--no-project"]
        assert "--with" in commands[-1]


def test_chart_check_runs_the_operator_config_defaults_test(toolbox) -> None:
    """The chart/code default-drift gate is a cargo test in the owning crate.

    The operator defaults live in ``crates/kube/src/operator/config.rs``, so
    the gate runs there and needs no Python dependency environment at all.
    """
    result, commands = toolbox("check-chart-consistency")
    assert result.returncode == 0, result.stderr
    argv = commands[-1]
    # Routed through the suite guard, which requires nonempty anchored
    # membership: a bare name filter would run zero tests and exit 0 if the
    # test name changed.
    assert argv[0].endswith("tools/cargo_test_suites.py")
    assert (
        "operator::config::tests::helm_chart_values_match_the_operator_defaults" in argv
    )
    assert "aiperf-kube" in argv
    assert "operator::config::" in argv
    assert "--lib" in argv
    # The neighbouring cargo gates pass `$(cargo_flags)`; this one must too.
    assert "--locked" in argv


@pytest.mark.parametrize(
    "target,stdlib_only",
    [
        ("check-config-schema", True),
        ("generate-config-schema", True),
        ("generate-benchmark-run-schema", True),
        ("check-ruff-baselined", False),
        ("check-crds", False),
    ],
)
@pytest.mark.skipif(
    sys.platform == "win32", reason="Windows CI does not provide Make/Bash"
)
def test_real_source_tool_help_works_without_a_project_environment(
    tmp_path: Path, target: str, stdlib_only: bool
) -> None:
    """Execute real helper import paths with no developer-site leakage or Rust builds."""
    env = os.environ.copy()
    for key in (
        "PYTHONPATH",
        "PYTHONHOME",
        "VIRTUAL_ENV",
        "UV_PROJECT_ENVIRONMENT",
        "MAKEFLAGS",
        "MFLAGS",
        "MAKELEVEL",
    ):
        env.pop(key, None)
    # The probe must not inherit an ambient read-only uv cache (CI images pin
    # XDG_CACHE_HOME/UV_CACHE_DIR outside the workspace); a writable probe-local
    # cache is part of "no project environment", not a project dependency.
    env["UV_CACHE_DIR"] = str(tmp_path / "uv-cache")
    interpreter = sys.executable
    if not stdlib_only:
        bare = tmp_path / "bare-python"
        subprocess.run(
            ["uv", "venv", "--python", sys.executable, str(bare)],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        interpreter = str(bare / "bin/python")
    marker = tmp_path / "unexpected-compiler"
    poison = tmp_path / "compiler-poison"
    poison.write_text(
        f"#!{sys.executable}\nfrom pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('unexpected Rust execution')\nraise SystemExit(97)\n"
    )
    poison.chmod(0o755)
    for compiler in ("cargo", "rustc"):
        (tmp_path / compiler).symlink_to(poison)
    env["PATH"] = f"{tmp_path}{os.pathsep}{env.get('PATH', '')}"
    env["CARGO"] = str(poison)
    plan = subprocess.run(
        ["make", "--no-print-directory", "--dry-run", target, f"PYTHON={interpreter}"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    command = shlex.split(plan.stdout.strip())
    if stdlib_only:
        assert command[0] == sys.executable
        command[1:1] = ["-I", "-S"]
    result = subprocess.run(
        [*command, "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not marker.exists(), "A help/import probe must never invoke Cargo or rustc"


def test_product_tests_keep_executable_snapshot_owner(toolbox) -> None:
    """Binary-driven tests retain lifetime pinning and build-input proof."""
    for target, family in (("test-e2e", "e2e"), ("test-dry-run", "dry_run")):
        result, commands = toolbox(target)
        assert result.returncode == 0, result.stderr
        argv = commands[-1]
        assert argv[0] == "tools/native_executable_snapshot.py"
        assert "--cargo-test" in argv
        # The helper requires a canonical command prefix, even with CARGO overridden.
        assert argv[argv.index("--cargo-test") + 2 :][:2] == ["cargo", "test"]
        assert argv[argv.index("--test") + 1] == family


@pytest.mark.parametrize("coverage", ["0", "1"])
def test_python_ci_keeps_worker_and_coverage_contracts(toolbox, coverage: str) -> None:
    """Preserve CI's capped xdist workers and optional Codecov XML artifact."""
    result, commands = toolbox("test-ci", "VENV_PYTHON=$(CARGO)", f"COV={coverage}")
    assert result.returncode == 0, result.stderr
    argv = commands[-1]
    assert argv[argv.index("-n") + 1] == "auto"
    assert "--dist=worksteal" in argv
    assert "tests/unit" in argv and "tests/ui" in argv
    assert "tests/zmq" not in argv
    assert ("--cov-report=xml:coverage.xml" in argv) is (coverage == "1")


def test_measure_requires_a_selected_libtest_bench(toolbox) -> None:
    """Do not send libtest-only flags to every custom benchmark harness."""
    result, commands = toolbox("measure")
    assert result.returncode != 0
    assert "Set BENCH to a libtest measurement target" in result.stderr
    assert not commands


@pytest.mark.parametrize("profile", [None, "release_fat_lto"])
def test_measure_executes_test_harness_measurements(
    toolbox, profile: str | None
) -> None:
    """The documented chat measurements are tests, not libtest benchmarks."""
    result, commands = toolbox(
        "measure",
        "PACKAGE=aiperf-engine",
        "BENCH=chat_dispatch_bench",
        *([f"PROFILE={profile}"] if profile else []),
    )
    assert result.returncode == 0, result.stderr
    argv = commands[0]
    assert argv[0] == "test" and "--bench" in argv
    assert argv[argv.index("--profile") + 1] == (profile or "release")
    assert "--nocapture" in argv and "--test-threads=1" in argv
    assert (
        "make bench PACKAGE=aiperf-engine BENCH=chat_dispatch_bench"
        not in (ROOT / "Makefile").read_text()
    )


@pytest.mark.parametrize("timing_os", ["Linux", "Darwin"])
def test_runtime_timing_builds_the_mock_binary_without_runtime_features(
    toolbox, timing_os: str
) -> None:
    """A dev-dependency library is not the executable launched by real-clock tests."""
    result, commands = toolbox(
        "test-runtime-timing-serial",
        "PROFILE=release",
        "FEATURES=streaming",
        "NO_DEFAULT_FEATURES=1",
        f"RUNTIME_TIMING_OS={timing_os}",
        f"NATIVE_PARENT_CLEANUP_OS={timing_os}",
        "CI=false",
    )
    assert result.returncode == 0, result.stderr
    pid1 = next(
        (
            command
            for command in commands
            if any(
                "live_pid1_parent_does_not_trigger_parent_death_guard" in argument
                for argument in command
            )
        ),
        None,
    )
    expected_count = 29 if timing_os == "Linux" else 26
    if timing_os == "Linux" and pid1 is None:
        expected_count -= 1
        assert (
            "SKIP live PID-1 parent-death control: user/PID namespace capability unavailable (not PASS)"
            in result.stdout
        )
    assert len(commands) == expected_count
    (
        build,
        timing,
        native_timeout,
        operator_native_role,
        native_phase,
        native_kernel,
        native_runtime,
        clock,
        docker,
        images,
        eval_execution,
        distributed,
        rendering,
        synthesis,
        dataset,
        *control,
    ) = commands
    cleanup = next(
        (command for command in commands if "native_profile_graph_cleanup" in command),
        None,
    )
    assert build[0] == "build"
    assert build[build.index("-p") + 1] == "aiperf-mock-server"
    assert build[build.index("--bin") + 1] == "aiperf-mock-server"
    assert "--features" not in build and "--no-default-features" not in build
    assert operator_native_role[operator_native_role.index("-p") + 1] == "aiperf-kube"
    assert timing[:5] == [
        "tools/cargo_test_suites.py",
        "--suite",
        "phase_integration::scheduled_real_mock",
        "--suite",
        "phase_integration::request_rate_real",
    ]
    assert native_phase[:3] == [
        "tools/cargo_test_suites.py",
        "--suite",
        "phase_integration::agent_plane_terminal_capture::raw_capture_wall_limit_keeps_the_in_flight_sent_request",
    ]
    suites = [
        command[index + 1]
        for command in (native_phase, native_kernel, native_runtime)
        for index, value in enumerate(command)
        if value == "--suite"
    ]
    expected_suites = [
        "phase_integration::agent_plane_terminal_capture::raw_capture_wall_limit_keeps_the_in_flight_sent_request",
    ]
    if timing_os == "Linux":
        expected_suites.extend(
            [
                "kernel_integration::event_writer_raw_pipe::writer_thread_hits_deadline_against_a_genuinely_stalled_raw_pipe",
                "kernel_integration::event_writer_raw_pipe::finish_returns_promptly_even_with_another_handle_clone_still_alive",
                "kernel_integration::event_writer_raw_pipe::a_stalled_reliable_frame_never_delivers_the_terminal_frame",
            ]
        )
    expected_suites.append(
        "kernel_integration::event_writer_stamp_order::a_coalesced_frame_waits_behind_a_reliable_stamp_in_progress"
    )
    expected_suites.extend(
        [
            "phase_integration::controller_credit_native::a_named_cancel_tears_down_the_in_flight_request_instead_of_waiting_it_out",
            "phase_integration::controller_credit_native::a_covering_cancel_under_credit_dispatch_abandons_every_in_flight_request",
            "phase_integration::controller_credit_native::a_long_running_request_keeps_proving_liveness_while_it_is_still_in_flight",
            "phase_integration::controller_credit_native::an_idle_driver_keeps_proving_liveness_despite_continuous_commands",
            "phase_integration::controller_credit_native::each_lost_local_worker_is_reported_to_the_controller_exactly_once",
            "runtime_integration::workers_native::independent_worker_group_flat_series_preserves_authored_aggregate_rate",
            "runtime_integration::workers_native::independent_paces_constant_arrivals_on_the_single_issuer_grid",
            "runtime_integration::workers_native::centralized_paces_true_aggregate_rate",
        ]
    )
    assert sorted(suites) == sorted(expected_suites)
    assert ("SKIP raw-pipe writer timing:" in result.stdout) is (timing_os != "Linux")
    for suite in expected_suites:
        _root, module, function = suite.split("::")
        source = (
            ROOT
            / crate_directory("aiperf-engine")
            / "tests"
            / (
                "kernel"
                if module.startswith("event_writer_")
                else "runtime"
                if module == "workers_native"
                else "phase"
            )
            / f"integration/{module}.rs"
        ).read_text()
        assert re.search(rf"\bfn {function}\(", source), suite
    assert timing[timing.index("-p") + 1] == "aiperf-engine"
    assert timing[-2:] == ["--features", "test-util"]
    assert timing[timing.index("--test") + 1] == "integration"
    assert timing[timing.index("--test-threads") + 1] == "1"
    for command in commands:
        assert command[command.index("--profile") + 1] == "release"
    assert timing[timing.index("--features") + 1] == "streaming"
    assert "--no-default-features" in timing
    # Real timers and their serial native proof belong to the runtime owner.
    assert clock[clock.index("-p") + 1] == "aiperf-core"
    assert clock[clock.index("--features") + 1] == "test-util"
    assert "--no-default-features" not in clock
    if timing_os == "Linux":
        assert cleanup is not None
        assert cleanup[cleanup.index("--suite") + 1] == "native_profile_graph_cleanup"
        assert cleanup[cleanup.index("-p") + 1] == "aiperf"
        if pid1 is not None:
            assert pid1[pid1.index("--suite") + 1] == (
                "fsio::process::tests::live_pid1_parent_does_not_trigger_parent_death_guard"
            )
            assert pid1[pid1.index("-p") + 1] == "aiperf-core"
    else:
        assert cleanup is None
        assert pid1 is None
    assert native_timeout[native_timeout.index("--suite") + 1] == (
        "runs_integration::native_composition::multi_step_actual_wall_timeout_grade_does_not_cancel_successful_successor"
    )
    assert native_timeout[native_timeout.index("-p") + 1] == "aiperf-eval"
    assert native_timeout[native_timeout.index("--features") + 1] == "test-util"
    assert native_timeout[native_timeout.index("--test") + 1] == "integration"
    assert "--no-default-features" not in native_timeout
    assert "--all-features" not in native_timeout
    native_source = (
        ROOT / "crates/eval/tests/runs/integration/run/native_composition.rs"
    ).read_text()
    assert re.search(
        r'#\[ignore = "real-clock proof: make test-eval-native-timeout-serial"\]'
        r"\s+fn multi_step_actual_wall_timeout_grade_does_not_cancel_successful_successor\(",
        native_source,
    )
    for command, package in zip(
        (
            native_phase,
            native_kernel,
            native_runtime,
            docker,
            images,
            eval_execution,
            distributed,
            rendering,
            synthesis,
            dataset,
            *control,
        ),
        (
            "aiperf-engine",
            "aiperf-engine",
            "aiperf-engine",
            "aiperf-eval",
            "aiperf-eval",
            "aiperf-eval",
            "aiperf-engine",
            "aiperf",
            "aiperf-workloads",
            "aiperf-workloads",
            "aiperf-workloads",
            *(["aiperf"] if timing_os == "Linux" else []),
            "aiperf-eval",
            "aiperf",
            "aiperf",
            "aiperf-results",
            "aiperf",
            "aiperf-core",
            "aiperf-workloads",
            "aiperf",
            "aiperf-core",
            # test-cli-supervision-timing-serial builds the aiperf package
            # unconditionally, so it holds this position in the sequence.
            "aiperf",
            *(
                (["aiperf"] if timing_os == "Linux" else [])
                + (["aiperf-core"] if pid1 is not None else [])
            ),
        ),
        strict=True,
    ):
        assert command[command.index("-p") + 1] == package
        first_suite = command[command.index("--suite") + 1]
        if first_suite.startswith("tokenizers_integration::"):
            assert command[command.index("--features") + 1] == "hub-download"
        elif first_suite.startswith("dataset_huggingface_integration::"):
            # The workloads integration target declares
            # `required-features = ["test-util"]`.
            assert command[command.index("--features") + 1] == "test-util"
        elif first_suite.startswith("transport_http_wire_integration::"):
            assert "--features" not in command
        elif "controller_credit_native" in command:
            # Only the credit-dispatch command exercises the distributed
            # transports, so only it carries the `distributed` feature.
            assert command[-2:] == ["--features", "test-util,distributed"]
        else:
            assert command[command.index("--features") + 1] == "test-util"
        assert "--no-default-features" not in command


@pytest.mark.parametrize("timing_os", ["Linux", "Darwin", "Windows_NT"])
def test_eval_process_timing_owns_exact_ignored_cases(toolbox, timing_os: str) -> None:
    """Keep native bounds reachable without forwarding unrelated runtime features."""
    result, commands = toolbox(
        "test-eval-process-timing-serial",
        "FEATURES=streaming",
        "ALL_FEATURES=1",
        "NO_DEFAULT_FEATURES=1",
        f"RUNTIME_TIMING_OS={timing_os}",
    )
    assert result.returncode == 0, result.stderr
    unix = timing_os in {"Linux", "Darwin"}
    # The remaining native process-timing commands, in order. The folded
    # crates keep their integration harness roots: graph tools live in
    # `aiperf-workloads` and the distributed transports in `aiperf-engine`.
    expected = [
        (
            "aiperf-eval",
            [
                *(
                    [
                        "docker_integration::bounded_provider_pipes::bounded_provider_output_rejects_exited_parent_with_held_pipes",
                        "docker_integration::bounded_provider_pipes::bounded_provider_output_observes_operator_cancellation",
                        "docker_integration::bounded_provider_pipes::bounded_archive_and_compose_lookup_stop_descendant_held_pipes",
                        "docker_integration::bounded_provider_pipes::docker_exec_settles_by_its_deadline_while_a_descendant_holds_stderr",
                        "docker_integration::bounded_provider_pipes::docker_exec_drains_sustained_stderr_without_poll_throttling",
                        "docker_integration::engine_bridge::descendant_retaining_stdout_cannot_block_bridge_shutdown",
                        "docker_integration::engine_bridge::rejects_fifo_and_symlink_config_without_waiting_for_a_writer",
                    ]
                    if unix
                    else []
                ),
                *(
                    [
                        "docker_integration::compose_identity::compose_lookup_without_deadline_terminates_descendant_holding_pipes",
                    ]
                    if timing_os == "Linux"
                    else []
                ),
                "docker_integration::image_build_singleflight::concurrent_same_tag_builds_collapse_onto_one_process",
                "docker_integration::image_build_singleflight::a_waiter_beyond_its_own_build_allowance_times_out_instead_of_parking",
                "docker_integration::image_build_singleflight::a_cancelled_waiter_leaves_the_flight_promptly",
                "docker_integration::lifecycle_threads::permanently_absent_incumbent_settles_without_removal",
            ],
        ),
        (
            "aiperf-eval",
            [
                "runs_integration::pool::shutdown_during_ledger_lock_wait_is_e_stop_not_e_docker",
            ],
        ),
        *(
            [
                (
                    "aiperf-eval",
                    [
                        "execution_integration::local_process_stdout::local_process_retains_a_partial_frame_across_a_deadline_error",
                    ],
                ),
            ]
            if unix
            else []
        ),
        (
            "aiperf-engine",
            [
                "distributed_integration::control_transport::authenticated_control_push_cancels_and_returns_strict_ack",
                "distributed_integration::artifact_transport::wait_for_worker_groups_returns_when_completed_before_waiter_registers",
                "distributed_integration::artifact_dns_retry::later_connections_do_not_reset_the_shipping_dns_recovery_budget",
            ],
        ),
    ]
    assert len(commands) == len(expected)
    for command, (package, expected_suites) in zip(commands, expected, strict=True):
        expected_feature = "test-util"
        # Each command must target the package the suite belongs to; a command
        # that names the wrong crate would otherwise pass on features alone.
        assert command[command.index("-p") + 1] == package
        assert command[command.index("--features") + 1] == expected_feature
        assert command[command.index("--test") + 1] == "integration"
        assert command[command.index("--test-threads") + 1] == "1"
        assert "--all-features" not in command
        assert "--no-default-features" not in command
        suites = [
            command[index + 1]
            for index, value in enumerate(command)
            if value == "--suite"
        ]
        assert suites == expected_suites
        root_harness = (
            ROOT / crate_directory(package) / "tests/integration.rs"
        ).read_text()
        for suite in suites:
            harness = root_harness
            parts = suite.split("::")
            if len(parts) == 3:
                root_module, module, function = parts
                root_declared = re.search(
                    rf'#\[path = "([^"]+)"\]\s*\n\s*mod {re.escape(root_module)};',
                    root_harness,
                )
                assert root_declared, (package, root_module)
                root_relative = root_declared.group(1)
                harness = (
                    ROOT / crate_directory(package) / "tests" / root_relative
                ).read_text()
                source_root = (
                    ROOT / crate_directory(package) / "tests" / root_relative
                ).parent
            else:
                module, function = parts
                source_root = ROOT / crate_directory(package) / "tests"
            # A suite's module is usually `integration/<module>.rs`, but the
            # harness may group it in a subdirectory and attach it by `#[path]`
            # (`integration/trial/pool.rs`). Resolve through the declaration so
            # a grouping change does not read the wrong file.
            declared = re.search(
                rf'#\[path = "([^"]+)"\]\s*\n\s*(?:pub\(crate\) )?mod '
                rf"{re.escape(module)};",
                harness,
            )
            relative = declared.group(1) if declared else f"integration/{module}.rs"
            source = (source_root / relative).read_text()
            assert re.search(
                rf'#\[ignore = "serial real-clock tier; use make test-runtime-timing-serial"\]'
                rf"\s+(?:async )?fn {function}\(",
                source,
            ), suite
    assert ("SKIP provider pipe timing:" in result.stdout) is not unix
    assert "SKIP executable retry timing:" not in result.stdout


@pytest.mark.parametrize("timing_os", ["Linux", "Darwin", "Windows_NT"])
def test_native_resource_timing_owns_exact_ignored_cases(
    toolbox, timing_os: str
) -> None:
    """Every native bound stays reachable through an exact platform-aware serial tier."""
    result, commands = toolbox(
        "test-native-resource-timing-serial",
        "FEATURES=streaming",
        "ALL_FEATURES=1",
        "NO_DEFAULT_FEATURES=1",
        f"RUNTIME_TIMING_OS={timing_os}",
    )
    assert result.returncode == 0, result.stderr
    unix = timing_os in {"Linux", "Darwin"}
    expected = [
        (
            "aiperf",
            [
                "config_template_timing::native_string_repetition_limit_rejects_gigabyte_amplifier",
                "config_template_timing::set_doubling_bomb_exhausts_fuel_after_bounded_growth",
                "config_template_timing::composition_statements_cannot_read_files_without_a_loader",
                "config_template_timing::materializing_filters_reject_lazily_repeated_sequences",
                "config_template_timing::size_predictable_string_filters_reject_amplification",
                "config_template_timing::deadline_bounds_native_containment",
                "config_template_timing::undefined_attribute_and_name_are_reported_like_python",
                "user_file_timing::deadline_bounds_native_containment",
            ],
        )
    ]
    if unix:
        expected.append(
            (
                "aiperf-workloads",
                [
                    "dataset_synthesis_integration::video_encoder::wedged_encoder_is_killed_and_reaped_at_the_timeout",
                    "dataset_synthesis_integration::video_encoder::wedged_non_exec_wrapper_is_group_killed_and_reaped",
                    "dataset_synthesis_integration::video_encoder::wrapper_that_backgrounds_its_encoder_fails_closed",
                ],
            )
        )
    expected.append(
        (
            "aiperf-workloads",
            [
                "dataset_integration::media_sockets::prefetch_fetch_times_out_on_hung_server",
                "dataset_integration::media_sockets::prefetch_pass_budget_does_not_restart_for_each_wave",
            ],
        )
    )
    expected.append(
        (
            "aiperf-workloads",
            [
                "planner_integration::helper_frame::oversized_helper_frame_terminates_before_its_tail_can_be_reused",
            ],
        )
    )
    assert len(commands) == len(expected)
    for command, (package, expected_suites) in zip(commands, expected, strict=True):
        assert command[command.index("-p") + 1] == package
        assert command[command.index("--features") + 1] == "test-util"
        assert command[command.index("--test") + 1] == "integration"
        assert command[command.index("--test-threads") + 1] == "1"
        assert "--all-features" not in command
        assert "--no-default-features" not in command
        suites = [
            command[index + 1]
            for index, value in enumerate(command)
            if value == "--suite"
        ]
        assert suites == expected_suites
        for suite in suites:
            *root, module, function = suite.split("::")
            # A merged package's suites sit under its `<module>_integration` root.
            tests = suite_tests_dir(package, root[0] if root else None)
            source = (
                ROOT / crate_directory(package) / tests / f"{module}.rs"
            ).read_text()
            assert re.search(
                rf'#\[ignore = "serial real-clock tier; use make test-runtime-timing-serial"\]'
                rf"\s+(?:async )?fn {function}\(",
                source,
            ), suite
    assert ("SKIP encoder timing:" in result.stdout) is not unix


@pytest.mark.parametrize("timing_os", ["Linux", "Darwin", "Windows_NT"])
def test_eval_control_timing_owns_exact_ignored_cases(toolbox, timing_os: str) -> None:
    """The moved bridge and Git retry bounds remain executable, not silent skips."""
    result, commands = toolbox(
        "test-eval-control-timing-serial",
        "FEATURES=streaming",
        "ALL_FEATURES=1",
        "NO_DEFAULT_FEATURES=1",
        f"RUNTIME_TIMING_OS={timing_os}",
    )
    assert result.returncode == 0, result.stderr
    unix = timing_os in {"Linux", "Darwin"}
    expected = {}
    if timing_os == "Linux":
        expected["aiperf"] = [
            "kube_deployment_integration::observation_bridge::the_close_flush_is_time_bounded_and_counts_the_drop",
            "kube_deployment_integration::observation_bridge::the_close_flush_deadline_cancels_a_hanging_delivery",
        ]
    if unix:
        expected["aiperf-eval"] = [
            "source_integration::cache_custody::transient_fetch_retries_are_bounded_and_backed_off",
        ]
    assert len(commands) == len(expected)
    for command, (package, expected_suites) in zip(
        commands, expected.items(), strict=True
    ):
        expected_feature = "test-util"
        # The command must run the crate this expectation names; without this a
        # wrong-crate command could satisfy the feature and suite assertions.
        assert command[command.index("-p") + 1] == package
        assert command[command.index("--features") + 1] == expected_feature
        assert command[command.index("--test") + 1] == "integration"
        assert command[command.index("--test-threads") + 1] == "1"
        assert "--all-features" not in command
        assert "--no-default-features" not in command
        suites = [
            command[index + 1]
            for index, value in enumerate(command)
            if value == "--suite"
        ]
        assert suites == expected_suites
        for suite in suites:
            parts = suite.split("::")
            if package == "aiperf-eval":
                _, module, function = parts
                source = (
                    ROOT / "crates/eval/tests/source/integration" / f"{module}.rs"
                ).read_text()
            else:
                _, module, function = parts
                source = (
                    ROOT
                    / "crates/aiperf/tests/kube_deployment/integration"
                    / f"{module}.rs"
                ).read_text()
            assert re.search(
                rf'#\[ignore = "serial real-clock tier; use make test-runtime-timing-serial"\]'
                rf"\s+fn {function}\(",
                source,
            ), suite
    assert ("SKIP source retry timing:" in result.stdout) is not unix
    assert ("SKIP observation flush timing:" in result.stdout) is (timing_os != "Linux")
    registration = (
        ROOT / "crates/aiperf/tests/kube_deployment/integration.rs"
    ).read_text()
    assert (
        '#[cfg(all(target_os = "linux", feature = "test-util"))]\n'
        '#[path = "integration/observation_bridge.rs"]\n'
        "mod observation_bridge;"
    ) in registration


@pytest.mark.parametrize("timing_os", ["Linux", "Darwin", "Windows_NT"])
def test_native_thread_timing_owns_exact_ignored_cases(toolbox, timing_os: str) -> None:
    """Native thread windows keep exact serial ownership and platform evidence."""
    result, commands = toolbox(
        "test-native-thread-timing-serial",
        "FEATURES=streaming",
        "ALL_FEATURES=1",
        "NO_DEFAULT_FEATURES=1",
        f"RUNTIME_TIMING_OS={timing_os}",
    )
    assert result.returncode == 0, result.stderr
    unix = timing_os in {"Linux", "Darwin"}
    expected: list[tuple[str, list[str]]] = []
    if unix:
        expected.append(
            (
                "aiperf",
                [
                    "signal_terminalization::profile_signal_action_cannot_interleave_with_slot_clear",
                    "signal_terminalization::direct_cancellation_waits_for_terminalization_boundary",
                ],
            )
        )
    # The terminal UI folded into `aiperf` as the `tui_integration` suite root.
    expected.append(
        (
            "aiperf",
            [
                "tui_integration::terminal_restore::restore_never_deadlocks_behind_a_held_frame"
            ],
        )
    )
    if unix:
        expected.append(
            (
                "aiperf-results",
                [
                    "accuracy_integration::grader_process::fault_path_teardown_closes_stdin_so_a_healthy_member_exits_promptly",
                ],
            )
        )
    # A merged crate registers each moved suite under `<module>_integration`;
    # its test-only surface is the crate's `test-util` feature.
    assert len(commands) == len(expected)
    for command, (package, expected_suites) in zip(commands, expected, strict=True):
        assert command[command.index("-p") + 1] == package
        expected_feature = "test-util"
        assert command[command.index("--features") + 1] == expected_feature
        assert command[command.index("--test") + 1] == "integration"
        assert command[command.index("--test-threads") + 1] == "1"
        assert "--all-features" not in command
        assert "--no-default-features" not in command
        suites = [
            command[index + 1]
            for index, value in enumerate(command)
            if value == "--suite"
        ]
        assert suites == expected_suites
        for suite in suites:
            *parents, module, function = suite.split("::")
            directory = suite_tests_dir(package, parents[0] if parents else None)
            source = (
                ROOT / crate_directory(package) / directory / f"{module}.rs"
            ).read_text()
            assert re.search(
                rf'#\[ignore = "serial real-clock tier; use make test-runtime-timing-serial"\]'
                rf"\s+(?:async )?fn {function}\(",
                source,
            ), suite
    assert ("SKIP signal timing:" in result.stdout) is not unix
    assert ("SKIP grader teardown timing:" in result.stdout) is not unix


@pytest.mark.parametrize("timing_os", ["Linux", "Darwin", "Windows_NT"])
def test_native_bounds_keep_a_hard_ci_executor(toolbox, timing_os: str) -> None:
    """Required unit coverage never runs only in an advisory timing job."""
    result, commands = toolbox(
        "test-native-unit-timing-serial",
        "FEATURES=streaming",
        "ALL_FEATURES=1",
        "NO_DEFAULT_FEATURES=1",
        f"RUNTIME_TIMING_OS={timing_os}",
        f"NATIVE_PARENT_CLEANUP_OS={timing_os}",
        "CI=false",
    )
    assert result.returncode == 0, result.stderr
    pid1 = [
        command
        for command in commands
        if any(
            "live_pid1_parent_does_not_trigger_parent_death_guard" in argument
            for argument in command
        )
    ]
    expected_count = {"Linux": 25, "Darwin": 22, "Windows_NT": 17}[timing_os]
    if timing_os == "Linux" and not pid1:
        expected_count -= 1
        assert (
            "SKIP live PID-1 parent-death control: user/PID namespace capability unavailable (not PASS)"
            in result.stdout
        )
    assert len(commands) == expected_count
    for command in commands:
        assert command[0] == "tools/cargo_test_suites.py"
        if command in pid1:
            assert command[command.index("-p") + 1] == "aiperf-core"
            assert "--lib" in command
        else:
            assert command[command.index("--test") + 1] == "integration"
        assert command[command.index("--test-threads") + 1] == "1"
        first_suite = command[command.index("--suite") + 1]
        if first_suite.startswith("tokenizers_integration::"):
            assert command[command.index("--features") + 1] == "hub-download"
        elif first_suite.startswith("dataset_huggingface_integration::"):
            # The workloads integration target declares
            # `required-features = ["test-util"]`.
            assert command[command.index("--features") + 1] == "test-util"
        elif first_suite.startswith("transport_http_wire_integration::"):
            assert "--features" not in command
        elif "controller_credit_native" in command:
            # Only the credit-dispatch command exercises the distributed
            # transports, so only it carries the `distributed` feature.
            assert command[-2:] == ["--features", "test-util,distributed"]
        else:
            assert command[command.index("--features") + 1] == "test-util"
        assert "--all-features" not in command
        assert "--no-default-features" not in command
        assert "scheduled_real_mock" not in command
        assert "request_rate_real" not in command
    cleanup = [
        command for command in commands if "native_profile_graph_cleanup" in command
    ]
    assert len(cleanup) == (1 if timing_os == "Linux" else 0)
    if timing_os == "Linux":
        assert len(pid1) <= 1
    else:
        assert not pid1
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    hard_job = workflow["jobs"]["test-cli-lib"]
    assert not hard_job.get("continue-on-error", False)
    enable = next(
        step
        for step in hard_job["steps"]
        if step.get("name") == "Enable user namespaces for the live PID-1 control"
    )
    assert "unshare --user --map-root-user --pid --fork true" in enable["run"]
    assert (
        "sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0" in enable["run"]
    )
    assert "sudo sysctl -w kernel.unprivileged_userns_clone=1" in enable["run"]
    step = next(
        step
        for step in hard_job["steps"]
        if step.get("name") == "Run native unit timing proofs serially"
    )
    assert step["run"] == "make test-native-unit-timing-serial"
    assert not step.get("continue-on-error", False)
    assert workflow["jobs"]["test-timing-serial"]["continue-on-error"] is True


def test_migrated_cli_native_suites_keep_ordinary_hard_ci_ownership(toolbox) -> None:
    """Feature-only CLI cases must execute rather than merely compile in CI."""
    result, commands = toolbox(
        "test-cli-native-unit-integration",
        "FEATURES=streaming",
        "ALL_FEATURES=1",
        "NO_DEFAULT_FEATURES=1",
        "RUNTIME_TIMING_OS=Linux",
    )
    assert result.returncode == 0, result.stderr
    assert len(commands) == 1
    command = commands[0]
    assert "tools/native_executable_snapshot.py" in command
    assert command[command.index("-p") + 1] == "aiperf"
    assert command[command.index("--test") + 1] == "integration"
    assert command[command.index("--features") + 1] == "test-util,bench-support"
    assert "--all-features" not in command
    assert "--no-default-features" not in command
    suites = [command[i + 1] for i, value in enumerate(command) if value == "--suite"]
    assert suites == [
        "mock_hub_shutdown",
        "user_file_timing::loop_bomb_exhausts_the_render_fuel",
        "user_file_timing::materializing_filters_reject_lazily_repeated_sequences",
        "kube_client_proxy",
        "kube_credential_process",
        "kube_role_endpoint::websocket_http_upgrade_routes_to_controller_and_forwards_frames",
        "live_web_sweep",
        "profile_fixed_schedule",
        "chat_native::chat_command_matches_pinned_oracle_golden",
        "chat_native::chat_command_production_turn_path_matches_oracle",
        "profile_native_supervision::detached_stderr_capture_keeps_late_output_in_its_own_trial_log",
        "profile_native_supervision::native_stderr_slow_consumer_drains_burst_before_summary_ack",
        "profile_native_supervision::native_terminal_failure_follows_late_child_stderr_on_console_and_file",
        "console_sinks::child_sink_redirected_file_shares_offset_and_preserves_append",
        "eval_cache_native",
        "sweep_publisher_native",
        "sweep_table_emitter",
    ]
    for suite in suites:
        module, _, function = suite.partition("::")
        source = (ROOT / f"crates/aiperf/tests/integration/{module}.rs").read_text()
        if function:
            match = re.search(
                rf"((?:#\[[^\n]*\]\n)*)(?:async )?fn {function}\(", source
            )
            assert match and "ignore" not in match[1], suite
        else:
            assert re.search(r"#\[(?:tokio::)?test(?:\([^\]]*\))?\]", source), suite
            assert "#[ignore" not in source, suite
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-e2e-tests.yml").read_text()
    )
    steps = [step for job in workflow["jobs"].values() for step in job.get("steps", [])]
    step = next(
        step
        for step in steps
        if step.get("name") == "Run native CLI unit integration suites"
    )
    # `exec` is load-bearing: it keeps the proof lease bound to this step.
    assert step["run"] == "exec make test-cli-native-unit-integration"
    assert not step.get("continue-on-error", False)


# The proof lease is an advisory `flock` held for a whole build+run, so a proof
# process that outlives its step keeps it and fails every later proof step in
# the same job with `BUILD_INPUT_REFUSED`. A step prevents
# that only by running its proof command with `exec`, which makes the step's own
# process the one the runner kills. These helpers ask `make` itself which
# targets spawn the lease holder, so the check follows the Makefile's
# `$(call ...)` fragments and its `$(proof_owner)` prefix instead of
# re-deriving the variable graph here.
_MAKE_INVOCATION = re.compile(r"^(?P<prefix>.*?)\bmake\s+(?P<target>[A-Za-z0-9_.-]+)")
PROOF_LEASE_TOOLS = (
    "tools/native_executable_snapshot.py",
    "tools/cargo_test_suites.py",
)


def _make_invocation(line: str) -> tuple[bool, str] | None:
    """``(exec_prefixed, target)`` for a ``make <target>`` line, else ``None``."""
    text = _strip_inline_comment(line).strip()
    match = _MAKE_INVOCATION.match(text)
    if match is None:
        return None
    return match["prefix"].strip() == "exec", match["target"]


def _proof_expansion(target: str) -> str:
    """``make -n <target>``: the recipe make would run, without running it."""
    env = dict(os.environ)
    for name in ("MAKEFLAGS", "MFLAGS", "MAKELEVEL"):
        env.pop(name, None)
    expanded = subprocess.run(
        ["make", "--no-print-directory", "-n", target],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert expanded.returncode == 0, f"make -n {target}: {expanded.stderr}"
    return expanded.stdout


def _target_spawns_proof_lease(target: str) -> bool:
    """True when ``make -n <target>`` expands onto the proof lease holder."""
    return any(tool in _proof_expansion(target) for tool in PROOF_LEASE_TOOLS)


def _step_takes_proof_lease(step: dict) -> bool:
    """True when a step's ``run:`` reaches the proof lease holder."""
    run = step.get("run")
    if not isinstance(run, str):
        return False
    if any(tool in run for tool in PROOF_LEASE_TOOLS):
        return True
    for line in run.splitlines():
        invocation = _make_invocation(line)
        if invocation is not None and _target_spawns_proof_lease(invocation[1]):
            return True
    return False


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Make/Bash dispatch uses POSIX executables; source CI guards still run",
)
def test_every_lease_taking_proof_step_in_the_e2e_job_is_exec_prefixed() -> None:
    """`exec` is the only thing that keeps a proof lease inside its step.

    The lease is released when the holding process exits, and a step timeout
    kills only the step's own process. Without `exec` the step's process is a
    shell above `make`, so `make` and the proof harness survive the kill, keep
    both leases, and every later proof step in the job fails instantly with
    `BUILD_INPUT_REFUSED`.
    Pinning one step is not enough: the same loss is one dropped `exec` away in
    any of the eight, so every lease-taking step in the job is checked, and the
    set is pinned so a new proof step cannot arrive unchecked.
    """
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-e2e-tests.yml").read_text()
    )
    job = workflow["jobs"]["rust-e2e"]
    found = [
        (step.get("name"), target, exec_prefixed)
        for step in job["steps"]
        for line in (step.get("run") or "").splitlines()
        if (invocation := _make_invocation(line)) is not None
        for exec_prefixed, target in [invocation]
        if _target_spawns_proof_lease(target)
    ]
    assert found, "no lease-taking proof step found; the make probe is broken"
    assert [target for _, target, _ in found] == [
        "test-config-schema-codegen",
        "test-clap-surface-grammar",
        "test-cli-eval-kube-integration",
        "test-cli-native-unit-integration",
        "test-accuracy-parity",
        "test-e2e-rust-eval-fake",
        "test-e2e-rust-eval-observe-interference",
        "test-dry-run-rust",
        "test-ignored-python-env-qmc",
        "test-ignored-python-env-accuracy",
        "test-e2e-rust-harbor-docker",
        "test-e2e-rust-eval-docker",
    ]
    unprefixed = [name for name, _, exec_prefixed in found if not exec_prefixed]
    assert not unprefixed, f"proof steps must run `exec make`; missing on {unprefixed}"
    # `exec` in the step is only half of it: the recipe must also replace its
    # own shell and name the owner, or the harness still infers one from
    # `getppid()` and can bind to a subreaper that replaced a dead owner.
    declaration = f"exec env {build_input_freshness.LEASE_OWNER_ENV}=$PPID"
    undeclared = [
        target for _, target, _ in found if declaration not in _proof_expansion(target)
    ]
    assert not undeclared, (
        f"proof targets must expand to `{declaration}` (`$(proof_owner)`); "
        f"missing on {undeclared}"
    )
    steps = {step.get("name"): step for step in job["steps"]}
    tolerated = [
        name for name, _, _ in found if steps[name].get("continue-on-error", False)
    ]
    assert not tolerated, f"proof steps must not be tolerated; set on {tolerated}"


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Make/Bash dispatch uses POSIX executables; source CI guards still run",
)
def test_shared_shard_jobs_take_their_lease_only_in_their_last_running_step() -> None:
    """No later command may inherit an orphaned proof/executable lease.

    Timing still uses the Cargo proof wrapper. Ordinary shards consume a
    verified compiled bundle without Cargo and replace their step shell with
    the snapshot-owning Python driver instead. Both keep the lease-owning
    invocation last, followed only by artifact-upload actions.
    """
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-e2e-tests.yml").read_text()
    )
    for job_name in ("e2e-shards", "e2e-timing-serial", "e2e-native-playback"):
        steps = workflow["jobs"][job_name]["steps"]
        if job_name == "e2e-shards":
            lease_indices = [
                index
                for index, step in enumerate(steps)
                if "tools/ci_e2e_artifact.py run" in step.get("run", "")
            ]
            assert len(lease_indices) == 1, "shards must consume one verified bundle"
            assert (
                "exec python3 -I tools/ci_e2e_artifact.py run"
                in steps[lease_indices[0]]["run"]
            )
        else:
            lease_indices = [
                index
                for index, step in enumerate(steps)
                if _step_takes_proof_lease(step)
            ]
        assert lease_indices, f"{job_name} has no lease-taking step"
        tail = steps[lease_indices[-1] + 1 :]
        assert all("run" not in step for step in tail), (
            f"{job_name}: a step that runs after the lease-taking proof step can "
            f"be poisoned by a lease that outlives it"
        )


_NATIVE_PLAYBACK_CASE = "suite_integration::native_records::native_attempt_bundles_round_trip_through_current_native_cli"


def test_native_playback_job_reuses_the_bundle_aiperf_in_one_exec_step() -> None:
    """The playback round trip runs in its own job against the e2e-build bundle.

    On rust-e2e's hosted runner a second `aiperf` build exhausts the disk and
    fails the Docker steps after it, so the proof step stays out of that job,
    and its job consumes the bundle's verified executable instead of compiling
    `aiperf` again.
    """
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-e2e-tests.yml").read_text()
    )
    for step in workflow["jobs"]["rust-e2e"]["steps"]:
        assert "test-ignored-native-playback" not in step.get("run", "")
    job = workflow["jobs"]["e2e-native-playback"]
    assert job["needs"] == "e2e-build"
    steps = job["steps"]
    names = [step.get("name") for step in steps]
    download = names.index("Download the source-verified e2e bundle")
    stage = names.index("Verify and stage the bundle's aiperf executable")
    run = names.index("Run ignored native playback CLI round trip")
    assert download < stage < run == len(steps) - 1
    assert steps[download]["with"]["name"] == "e2e-bundle-${{ github.run_id }}"
    staging = steps[stage]["run"]
    for check in ("load_bundle", "verify_context", "stage_file", "mode=0o555"):
        assert check in staging
    invocation = _make_invocation(steps[run]["run"])
    assert invocation == (True, "test-ignored-native-playback")
    assert (
        'NATIVE_PLAYBACK_CLI="${RUNNER_TEMP:?}/native-playback-cli/aiperf"'
        in steps[run]["run"]
    )
    producer_env = workflow["jobs"]["e2e-build"]["env"]
    assert job["env"] == producer_env


def test_native_playback_skips_the_build_for_an_explicit_executable(
    toolbox, tmp_path: Path
) -> None:
    executable = tmp_path / "aiperf"
    executable.write_text("#!/bin/sh\n")
    executable.chmod(0o755)
    result, commands = toolbox(
        "test-ignored-native-playback", f"NATIVE_PLAYBACK_CLI={executable}"
    )
    assert result.returncode == 0, result.stderr
    assert not any("build" in command for command in commands)
    driver = next(c for c in commands if "tools/cargo_test_suites.py" in c)
    assert driver[driver.index("--suite") + 1] == _NATIVE_PLAYBACK_CASE
    assert driver[driver.index("-p") + 1] == "aiperf-eval"

    recorded = len(commands)
    missing, commands = toolbox(
        "test-ignored-native-playback", f"NATIVE_PLAYBACK_CLI={tmp_path / 'absent'}"
    )
    assert missing.returncode != 0
    assert "NATIVE_PLAYBACK_CLI is not an executable file" in missing.stderr
    assert commands[recorded:] == [], "a refused executable must run nothing"


def test_native_playback_builds_aiperf_by_default(toolbox) -> None:
    result, commands = toolbox("test-ignored-native-playback")
    assert result.returncode == 0, result.stderr
    build = commands[0]
    assert build[:3] == ["build", "-p", "aiperf"]
    assert any("tools/cargo_test_suites.py" in c for c in commands[1:])
    expansion = _proof_expansion("test-ignored-native-playback")
    assert 'AIPERF_NATIVE_PLAYBACK_CLI="' in expansion
    assert '/debug/aiperf"' in expansion


@pytest.mark.parametrize("timing_os", ["Linux", "Darwin", "Windows_NT"])
def test_eval_cache_and_sweep_keep_platform_ordinary_execution(
    toolbox, timing_os: str
) -> None:
    """Keep platform selectors honest; owned executable execution remains Linux-only."""
    result, commands = toolbox(
        "test-cli-native-unit-integration", f"RUNTIME_TIMING_OS={timing_os}"
    )
    assert result.returncode == 0, result.stderr
    assert len(commands) == 1
    command = commands[0]
    suites = [command[i + 1] for i, value in enumerate(command) if value == "--suite"]
    unix = timing_os in {"Linux", "Darwin"}
    assert ("eval_cache_native" in suites) is unix
    assert "sweep_publisher_native" in suites
    assert not any(suite.startswith("delegate_preflight_native") for suite in suites)
    assert ("SKIP eval cache controls:" in result.stdout) is not unix


@pytest.mark.parametrize("timing_os", ["Linux", "Darwin", "Windows_NT"])
def test_native_endpoint_timing_keeps_exact_features_and_members(
    toolbox, timing_os: str
) -> None:
    """The default HTTP-wire package must not inherit CLI fixture features."""
    result, commands = toolbox(
        "test-cli-endpoint-timing-serial",
        "test-http-wire-timing-serial",
        "FEATURES=streaming",
        "ALL_FEATURES=1",
        "NO_DEFAULT_FEATURES=1",
        f"RUNTIME_TIMING_OS={timing_os}",
    )
    assert result.returncode == 0, result.stderr
    assert len(commands) == 2
    expected = {
        "aiperf": [
            "kube_role_endpoint::endpoint_probe_blocking_dns_child_exits_within_bound",
            "kube_role_endpoint::endpoint_probe_http_timeout_changes_real_probe_result",
        ],
        "aiperf-core": [
            "transport_http_wire_integration::native_polling::video_content_wire_policy_signed_unsigned_and_redirect_hops",
            "transport_http_wire_integration::native_polling::video_content_redirect_crosses_to_a_foreign_origin_without_credentials",
            "transport_http_wire_integration::native_polling::video_content_redirect_chain_stops_at_the_oracle_budget",
            "transport_http_wire_integration::native_polling::video_content_download_failure_keeps_the_observed_status_code",
        ],
    }
    for command, (package, expected_suites) in zip(
        commands, expected.items(), strict=True
    ):
        assert command[command.index("-p") + 1] == package
        assert command[command.index("--test") + 1] == "integration"
        assert command[command.index("--test-threads") + 1] == "1"
        if package == "aiperf":
            assert command[command.index("--features") + 1] == "test-util"
        else:
            assert "--features" not in command
        assert (
            "--all-features" not in command and "--no-default-features" not in command
        )
        suites = [
            command[i + 1] for i, value in enumerate(command) if value == "--suite"
        ]
        assert suites == expected_suites
        for suite in suites:
            *root, module, function = suite.split("::")
            # A merged package's suites sit under its `<module>_integration` root.
            tests = suite_tests_dir(package, root[0] if root else None)
            source = (
                ROOT / crate_directory(package) / tests / f"{module}.rs"
            ).read_text()
            assert re.search(
                rf'#\[ignore = "serial real-clock tier; use make test-runtime-timing-serial"\]'
                rf"\s+(?:async )?fn {function}\(",
                source,
            ), suite


_VIRTUAL_HTTP_CASES = (
    "transport_http_wire_integration::native_polling::video_content_chain_timeout_stamps_the_failure_instant",
    "transport_http_wire_integration::native_polling::cancelled_poll_attempt_redacts_a_server_selected_location",
)
_VIRTUAL_DOCKER_CASES = (
    "graph_tools_integration::docker_cli::docker_spawn_absorbs_a_transient_etxtbsy_window",
    "graph_tools_integration::docker_cli::docker_spawn_reports_etxtbsy_after_the_bounded_retries",
)


def _assert_virtual_ordinary_owner(serial, ordinary, cases, package, feature) -> None:
    """Virtual cases have one exact ordinary owner, never a serial selector."""
    for command in serial:
        selectors = [
            command[i + 1] for i, arg in enumerate(command) if arg == "--suite"
        ]
        assert selectors, "retained serial commands must remain nonempty"
        assert not set(cases) & set(selectors)
    selectors = [ordinary[i + 1] for i, arg in enumerate(ordinary) if arg == "--suite"]
    assert selectors == list(cases)
    assert ordinary[0] == "tools/cargo_test_suites.py"
    assert ordinary[ordinary.index("-p") + 1] == package
    assert ordinary[ordinary.index("--test") + 1] == "integration"
    assert "--test-threads" not in ordinary
    assert not {"--all-features", "--no-default-features"} & set(ordinary)
    if feature:
        assert ordinary[ordinary.index("--features") + 1] == feature
    else:
        assert "--features" not in ordinary


@pytest.mark.parametrize("timing_os", ["Linux", "Darwin", "Windows_NT"])
def test_virtual_polling_and_retry_have_ordinary_hard_owners(
    toolbox, timing_os: str
) -> None:
    """Keep feature gates and actual serial controls while moving virtual cases."""
    result, serial = toolbox(
        "test-http-wire-timing-serial",
        "test-eval-process-timing-serial",
        f"RUNTIME_TIMING_OS={timing_os}",
    )
    assert result.returncode == 0, result.stderr
    result, commands = toolbox(
        "test-http-wire-integration",
        "test-docker-retry-integration",
        "FEATURES=streaming",
        "ALL_FEATURES=1",
        "NO_DEFAULT_FEATURES=1",
        f"RUNTIME_TIMING_OS={timing_os}",
    )
    assert result.returncode == 0, result.stderr
    ordinary = commands[len(serial) :]
    _assert_virtual_ordinary_owner(
        serial, ordinary[0], _VIRTUAL_HTTP_CASES, "aiperf-core", None
    )
    unix = timing_os in {"Linux", "Darwin"}
    assert len(ordinary) == (2 if unix else 1)
    if unix:
        _assert_virtual_ordinary_owner(
            serial, ordinary[1], _VIRTUAL_DOCKER_CASES, "aiperf-workloads", "test-util"
        )
    assert ("SKIP executable retry controls:" in result.stdout) is not unix
    for cases, source_path in (
        (
            _VIRTUAL_HTTP_CASES,
            "crates/core/tests/transport_http_wire/integration/native_polling.rs",
        ),
        (
            _VIRTUAL_DOCKER_CASES,
            "crates/workloads/tests/graph_tools/integration/docker_cli.rs",
        ),
    ):
        source = (ROOT / source_path).read_text()
        for case in cases:
            name = case.rsplit("::", 1)[1]
            attributes = re.search(
                rf"((?:#\[[^\n]*\]\s*)*)(?:async )?fn {name}\(", source
            )
            assert (
                attributes and "test" in attributes[1] and "ignore" not in attributes[1]
            ), case
    manifest = tomllib.loads((ROOT / "crates/workloads/Cargo.toml").read_text())
    integration = next(
        target for target in manifest["test"] if target["name"] == "integration"
    )
    assert integration["required-features"] == ["test-util"]
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    job = workflow["jobs"]["test-workspace"]
    step = next(
        step
        for step in job["steps"]
        if step.get("name")
        == "Require virtual polling and executable retry integration"
    )
    assert (
        step["run"]
        == "exec make test-http-wire-integration test-docker-retry-integration"
    )
    assert not step.get("if") and not step.get("continue-on-error", False)
    assert not job.get("continue-on-error", False)


@pytest.mark.parametrize("kind", ["http", "docker"])
@pytest.mark.parametrize("mutation", ["serial-readdition", "missing-ordinary-selector"])
def test_virtual_ordinary_tier_rejects_selector_mutations(
    toolbox, kind: str, mutation: str
) -> None:
    """Serial reintroduction and ordinary selector loss both fail the contract."""
    cases, package, feature, serial_target, target = (
        (
            _VIRTUAL_HTTP_CASES,
            "aiperf-core",
            None,
            "test-http-wire-timing-serial",
            "test-http-wire-integration",
        )
        if kind == "http"
        else (
            _VIRTUAL_DOCKER_CASES,
            "aiperf-workloads",
            "test-util",
            "test-eval-process-timing-serial",
            "test-docker-retry-integration",
        )
    )
    result, commands = toolbox(serial_target, target, "RUNTIME_TIMING_OS=Linux")
    assert result.returncode == 0, result.stderr
    serial, ordinary = commands[:-1], commands[-1].copy()
    if mutation == "serial-readdition":
        at = serial[0].index("--")
        serial[0][at:at] = ["--suite", cases[0]]
    else:
        at = ordinary.index("--suite")
        del ordinary[at : at + 2]
    with pytest.raises(AssertionError):
        _assert_virtual_ordinary_owner(serial, ordinary, cases, package, feature)


@pytest.mark.parametrize("kind", ["http", "docker"])
@pytest.mark.parametrize(
    "mutation", [None, "empty-first", "empty-second", "suffix-only"]
)
def test_virtual_ordinary_selection_requires_each_compiled_member(
    toolbox, monkeypatch, kind: str, mutation: str | None
) -> None:
    """A partial or wrong-owner listing cannot masquerade as ordinary coverage."""
    cases, target = (
        (_VIRTUAL_HTTP_CASES, "test-http-wire-integration")
        if kind == "http"
        else (_VIRTUAL_DOCKER_CASES, "test-docker-retry-integration")
    )
    result, commands = toolbox(target, "RUNTIME_TIMING_OS=Linux")
    assert result.returncode == 0, result.stderr
    command = commands[0]
    selectors = [command[i + 1] for i, arg in enumerate(command) if arg == "--suite"]
    assert selectors == list(cases)
    available = list(cases)
    if mutation == "empty-first":
        available.pop(0)
    elif mutation == "empty-second":
        available.pop(1)
    elif mutation == "suffix-only":
        available = [f"another_owner::{case}" for case in cases]
    calls = []

    def fake_run(argv, **_kwargs):
        calls.append(argv)
        return SimpleNamespace(stdout="".join(f"{case}: test\n" for case in available))

    monkeypatch.setattr(cargo_test_suites.subprocess, "run", fake_run)
    cargo = command[command.index("--") + 1 :]
    if mutation:
        with pytest.raises(ValueError, match="no compiled tests"):
            cargo_test_suites.run_suites(cargo, selectors)
        assert len(calls) == 1
    else:
        cargo_test_suites.run_suites(cargo, selectors)
        assert calls[-1] == [*cargo, "--", "--exact", "--include-ignored", *cases]


@pytest.mark.parametrize("timing_os", ["Linux", "Darwin", "Windows_NT"])
def test_engine_virtual_deadlines_have_exact_ordinary_hard_ci_ownership(
    toolbox, timing_os: str
) -> None:
    """Promoted virtual proofs stay required, unignored and exactly selected."""
    result, commands = toolbox(
        "test-engine-virtual-deadlines",
        "FEATURES=websocket",
        "ALL_FEATURES=1",
        "NO_DEFAULT_FEATURES=1",
        f"RUNTIME_TIMING_OS={timing_os}",
    )
    assert result.returncode == 0, result.stderr
    assert len(commands) == 1
    command = commands[0]
    suites = [
        command[index + 1] for index, value in enumerate(command) if value == "--suite"
    ]
    assert suites == [
        "runtime_integration::streaming_issuer_deadline_native::build_issuer_honors_the_prepared_timeout_contract",
        "distributed_integration::control_transport::finalization_silence_exhausts_one_absolute_deadline",
    ]
    assert command[0] == "tools/cargo_test_suites.py"
    assert command[command.index("-p") + 1] == "aiperf-engine"
    assert command[command.index("--features") + 1] == "test-util,streaming,distributed"
    assert command[command.index("--test") + 1] == "integration"
    assert not {"--all-features", "--no-default-features", "--test-threads"} & set(
        command
    )
    for suite, marker in zip(
        suites, ["SimClock::new()", "tokio::time::pause()"], strict=True
    ):
        root, module, function = suite.split("::")
        owner = root.removesuffix("_integration")
        source = (
            ROOT / f"crates/engine/tests/{owner}/integration/{module}.rs"
        ).read_text()
        definition = re.search(
            rf"((?:#\[[^\n]+\]\s*)+)(?:async )?fn {function}\(", source
        )
        assert definition is not None, suite
        assert "#[ignore" not in definition.group(1), suite
        assert marker in source[definition.end() :].split("\n#[", 1)[0], suite
    registration = (ROOT / "crates/engine/tests/runtime/integration.rs").read_text()
    assert (
        '#[cfg(all(feature = "streaming", feature = "test-util"))]\n'
        '#[path = "integration/streaming_issuer_deadline_native.rs"]\n'
        "mod streaming_issuer_deadline_native;"
    ) in registration
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    job = workflow["jobs"]["test-cli-lib"]
    assert not job.get("continue-on-error", False)
    step = next(
        step
        for step in job["steps"]
        if step.get("name") == "Run native virtual deadline integration contracts"
    )
    assert step["run"] == "make test-engine-virtual-deadlines"
    assert (
        step["if"] == "${{ !cancelled() && steps.cli-lib-unit.outcome != 'skipped' }}"
    )
    assert not step.get("continue-on-error", False)
    # Neither converted case may remain assigned to an ignored-only serial tier.
    serial_result, serial_commands = toolbox(
        "test-native-unit-timing-serial",
        f"RUNTIME_TIMING_OS={timing_os}",
        f"NATIVE_PARENT_CLEANUP_OS={timing_os}",
        "CI=false",
    )
    assert serial_result.returncode == 0, serial_result.stderr
    # toolbox records append-only argv across invocations in the same fixture.
    assert serial_commands[: len(commands)] == commands
    serial_commands = serial_commands[len(commands) :]
    assert serial_commands
    assert not any(suite in command for suite in suites for command in serial_commands)


@pytest.mark.parametrize("timing_os", ["Linux", "Darwin", "Windows_NT"])
def test_hf_cache_timing_keeps_default_features_and_exact_member(
    toolbox, timing_os: str
) -> None:
    """The Hub timeout bound is hard-owned without unrelated fixture features."""
    result, commands = toolbox(
        "test-hf-cache-timing-serial",
        "FEATURES=streaming",
        "ALL_FEATURES=1",
        "NO_DEFAULT_FEATURES=1",
        f"RUNTIME_TIMING_OS={timing_os}",
    )
    assert result.returncode == 0, result.stderr
    assert len(commands) == 1
    command = commands[0]
    assert (
        command[command.index("--suite") + 1]
        == "dataset_huggingface_integration::hub_revalidation::a_stalled_hub_times_out_and_serves_the_cache"
    )
    assert command[command.index("-p") + 1] == "aiperf-workloads"
    assert command[command.index("--test") + 1] == "integration"
    assert command[command.index("--test-threads") + 1] == "1"
    # The integration target declares `required-features = ["test-util"]`, so the
    # harness feature is the only one selected; unrelated fixture features the
    # caller passed are overridden away.
    assert command[command.index("--features") + 1] == "test-util"
    assert not {"--all-features", "--no-default-features"} & set(command)
    source = (
        ROOT
        / "crates/workloads/tests/dataset_huggingface/integration/hub_revalidation.rs"
    ).read_text()
    assert re.search(
        r'#\[ignore = "serial real-clock tier; use make test-runtime-timing-serial"\]'
        r"\s+fn a_stalled_hub_times_out_and_serves_the_cache\(",
        source,
    )


def test_kube_release_image_proves_the_release_arm_with_default_features(
    toolbox,
) -> None:
    """The release-image gate stamps a release version and selects only the
    default-image previews, under the package's default features."""
    result, commands = toolbox(
        "test-kube-release-image",
        "FEATURES=streaming",
        "ALL_FEATURES=1",
        "NO_DEFAULT_FEATURES=1",
    )
    assert result.returncode == 0, result.stderr
    assert len(commands) == 1
    command = commands[0]
    suites = [command[i + 1] for i, value in enumerate(command) if value == "--suite"]
    assert suites == [
        "kube_profile_fallback::direct_preview_without_an_image_pins_the_default_image",
        "kube_native_surface::profile_direct_manifest_dry_run_pins_the_default_image_for_a_cr_without_one_without_python",
    ]
    assert command[command.index("-p") + 1] == "aiperf"
    assert command[command.index("--test") + 1] == "integration"
    assert not {"--features", "--all-features", "--no-default-features"} & set(command)
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    # A development version takes the refusal arm; the gate must build a
    # release version so the published-image arm is the one exercised.
    release = re.search(
        r"^test-kube-release-image: export AIPERF_BUILD_VERSION = (\S+)$",
        makefile,
        re.MULTILINE,
    )
    assert release is not None
    assert re.fullmatch(r"\d+\.\d+\.\d+", release.group(1))


@pytest.mark.parametrize("timing_os", ["Linux", "Darwin", "Windows_NT"])
def test_chat_deadlines_keep_exact_serial_members(toolbox, timing_os: str) -> None:
    """Real transport deadlines stay separate from ordinary golden replays."""
    result, commands = toolbox(
        "test-chat-deadline-timing-serial",
        "FEATURES=streaming",
        "ALL_FEATURES=1",
        "NO_DEFAULT_FEATURES=1",
        f"RUNTIME_TIMING_OS={timing_os}",
    )
    assert result.returncode == 0, result.stderr
    assert len(commands) == 1
    command = commands[0]
    suites = [command[i + 1] for i, value in enumerate(command) if value == "--suite"]
    assert suites == [
        "chat_native::chat_connect_deadline_fires_when_the_tls_handshake_stalls",
        "chat_native::chat_read_deadline_fires_when_the_stream_stalls",
        "chat_native::chat_read_deadline_fires_awaiting_the_response_head",
    ]
    assert command[command.index("-p") + 1] == "aiperf"
    assert command[command.index("--features") + 1] == "test-util"
    assert command[command.index("--test") + 1] == "integration"
    assert command[command.index("--test-threads") + 1] == "1"
    assert "--all-features" not in command and "--no-default-features" not in command
    source = (ROOT / "crates/aiperf/tests/integration/chat_native.rs").read_text()
    for suite in suites:
        function = suite.split("::")[1]
        assert re.search(
            r'#\[ignore = "serial real-clock tier; use make test-runtime-timing-serial"\]'
            rf"\s+async fn {function}\(",
            source,
        ), suite


@pytest.mark.parametrize("timing_os", ["Linux", "Darwin", "Windows_NT"])
def test_tokenizer_lock_windows_keep_default_features_and_exact_members(
    toolbox, timing_os: str
) -> None:
    """Only the physical timeout window belongs to the serial real-clock tier."""
    result, commands = toolbox(
        "test-hf-lock-timing-serial",
        "FEATURES=streaming",
        "ALL_FEATURES=1",
        "NO_DEFAULT_FEATURES=1",
        f"RUNTIME_TIMING_OS={timing_os}",
    )
    assert result.returncode == 0, result.stderr
    assert len(commands) == 1
    command = commands[0]
    suites = [command[i + 1] for i, value in enumerate(command) if value == "--suite"]
    assert suites == [
        "tokenizers_integration::hub_lock_waiters::waiter_times_out_when_done_marker_never_appears",
        "tokenizers_integration::hub_lock_waiters::active_download_heartbeat_prevents_stale_takeover",
    ]
    assert command[command.index("-p") + 1] == "aiperf-core"
    assert command[command.index("--test") + 1] == "integration"
    assert command[command.index("--test-threads") + 1] == "1"
    assert command[command.index("--features") + 1] == "hub-download"
    assert not {"--all-features", "--no-default-features"} & set(command)
    source = (
        ROOT / "crates/core/tests/tokenizers/integration/hub_lock_waiters.rs"
    ).read_text()
    for suite in suites:
        function = suite.split("::")[2]
        assert re.search(
            r'#\[ignore = "serial real-clock tier; use make test-runtime-timing-serial"\]'
            rf"\s+fn {function}\(",
            source,
        ), suite


_HF_HOLDER_PUBLICATION = "tokenizers_integration::hub_lock_waiters::waiter_adopts_result_from_production_holder"
_HF_LOCK_TIMEOUT = "tokenizers_integration::hub_lock_waiters::waiter_times_out_when_done_marker_never_appears"
_HF_LOCK_HEARTBEAT = "tokenizers_integration::hub_lock_waiters::active_download_heartbeat_prevents_stale_takeover"


def _assert_tokenizer_lock_tiers(serial: list[str], ordinary: list[str]) -> None:
    """Pin disjoint exact selectors and the feature that compiles both cases."""
    for command, expected in (
        (serial, [_HF_LOCK_TIMEOUT, _HF_LOCK_HEARTBEAT]),
        (ordinary, [_HF_HOLDER_PUBLICATION]),
    ):
        selectors = [
            command[i + 1] for i, arg in enumerate(command) if arg == "--suite"
        ]
        assert selectors == expected
        assert command[0] == "tools/cargo_test_suites.py"
        assert command[command.index("-p") + 1] == "aiperf-core"
        assert command[command.index("--test") + 1] == "integration"
        assert command[command.index("--features") + 1] == "hub-download"
        assert not {"--all-features", "--no-default-features"} & set(command)
    assert "--test-threads" not in ordinary


@pytest.mark.parametrize("timing_os", ["Linux", "Darwin", "Windows_NT"])
def test_tokenizer_holder_publication_has_required_ordinary_ownership(
    toolbox, timing_os: str
) -> None:
    """Event-driven publication runs unignored with an exact nonempty selector."""
    result, serial = toolbox("test-hf-lock-timing-serial")
    assert result.returncode == 0, result.stderr
    result, commands = toolbox(
        "test-hf-lock-integration",
        "FEATURES=streaming",
        "ALL_FEATURES=1",
        "NO_DEFAULT_FEATURES=1",
        f"RUNTIME_TIMING_OS={timing_os}",
    )
    assert result.returncode == 0, result.stderr
    _assert_tokenizer_lock_tiers(serial[0], commands[-1])
    source = (
        ROOT / "crates/core/tests/tokenizers/integration/hub_lock_waiters.rs"
    ).read_text()
    attributes = re.search(
        r"((?:#\[[^\n]*\]\s*)*)fn waiter_adopts_result_from_production_holder\(", source
    )
    assert attributes and "#[test]" in attributes[1] and "ignore" not in attributes[1]
    harness = (ROOT / "crates/core/tests/tokenizers/integration.rs").read_text()
    assert re.search(
        r'#\[cfg\(feature = "hub-download"\)\]\s*'
        r'#\[path = "integration/hub_lock_waiters.rs"\]\s*mod hub_lock_waiters;',
        harness,
    )
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    job = workflow["jobs"]["test-workspace"]
    step = next(
        step
        for step in job["steps"]
        if step.get("name") == "Require deterministic tokenizer holder publication"
    )
    assert step["run"] == "exec make test-hf-lock-integration"
    assert not step.get("if")
    assert not step.get("continue-on-error", False)
    assert not job.get("continue-on-error", False)


@pytest.mark.parametrize(
    "mutation", ["publication-in-serial", "missing-ordinary-selector"]
)
def test_tokenizer_lock_tier_contract_rejects_selector_mutations(
    toolbox, mutation: str
) -> None:
    """A deterministic case cannot drift back to serial or disappear from ordinary CI."""
    result, commands = toolbox("test-hf-lock-timing-serial", "test-hf-lock-integration")
    assert result.returncode == 0, result.stderr
    serial, ordinary = [command.copy() for command in commands]
    if mutation == "publication-in-serial":
        at = serial.index("--")
        serial[at:at] = ["--suite", _HF_HOLDER_PUBLICATION]
    else:
        at = ordinary.index("--suite")
        del ordinary[at : at + 2]
    with pytest.raises(AssertionError):
        _assert_tokenizer_lock_tiers(serial, ordinary)


@pytest.mark.parametrize("listing_mutation", [None, "empty", "suffix-only"])
def test_tokenizer_holder_ordinary_selection_requires_a_compiled_member(
    toolbox, monkeypatch, listing_mutation: str | None
) -> None:
    """Execute the real nonempty selector against missing and wrong-owner listings."""
    result, commands = toolbox("test-hf-lock-integration")
    assert result.returncode == 0, result.stderr
    command = commands[0]
    assert command[command.index("--suite") + 1] == _HF_HOLDER_PUBLICATION
    calls = []
    listing = f"{_HF_HOLDER_PUBLICATION}: test\n"
    if listing_mutation == "empty":
        listing = ""
    elif listing_mutation == "suffix-only":
        listing = f"another_owner::{_HF_HOLDER_PUBLICATION}: test\n"

    def fake_run(argv, **_kwargs):
        calls.append(argv)
        return SimpleNamespace(stdout=listing)

    monkeypatch.setattr(cargo_test_suites.subprocess, "run", fake_run)
    cargo = command[command.index("--") + 1 :]
    if listing_mutation:
        with pytest.raises(ValueError, match="no compiled tests"):
            cargo_test_suites.run_suites(cargo, [_HF_HOLDER_PUBLICATION])
        assert len(calls) == 1, (
            "an empty ordinary selector must not execute a test command"
        )
    else:
        cargo_test_suites.run_suites(cargo, [_HF_HOLDER_PUBLICATION])
        assert calls == [
            [*cargo, "--", "--list", "--include-ignored"],
            [*cargo, "--", "--exact", "--include-ignored", _HF_HOLDER_PUBLICATION],
        ]


@pytest.mark.parametrize("timing_os", ["Linux", "Darwin", "Windows_NT", "MINGW64_NT"])
def test_profile_supervision_keeps_exact_platform_bounds_and_fixture_children(
    toolbox, timing_os: str
) -> None:
    """Select actual parent controls, never the two guarded child fixtures alone."""
    result, commands = toolbox(
        "test-cli-supervision-timing-serial",
        "FEATURES=streaming",
        "ALL_FEATURES=1",
        "NO_DEFAULT_FEATURES=1",
        f"RUNTIME_TIMING_OS={timing_os}",
    )
    assert result.returncode == 0, result.stderr
    assert len(commands) == 1
    command = commands[0]
    expected = ["sent_typed_cancel_remains_healthy_until_a_later_terminal"]
    if timing_os in {"Linux", "Darwin"}:
        expected.extend(
            [
                "failed_typed_cancel_unblocks_the_terminal_wait_and_reaps_the_child",
                "signal_first_broken_cancel_pipe_preserves_confirmed_terminal",
                "parent_reaper_terminates_a_child_that_misses_its_terminal_wait",
                "escalated_post_terminal_reap_rejects_failed_and_cancelled_terminals",
                "terminal_exit_code_must_match_the_typed_outcome",
                "stderr_capture_does_not_wait_for_a_descendant_holding_the_pipe",
                "stderr_capture_timeout_reclaims_each_trial_reader",
                "the_event_reader_ends_when_stop_is_set_though_the_pipe_stays_open",
                "an_exited_child_with_a_silent_reader_sets_reader_stop_and_fails_bounded",
                "an_exited_child_with_a_progressing_reader_is_not_force_stopped",
                "stop_notice_wakes_the_cancel_writer_without_waiting_for_the_control_interval",
                "dropping_the_cancel_writer_joins_without_sending_a_cancel",
                "interrupt_queued_before_stop_is_still_forwarded",
                "control_interval_timeout_keeps_the_writer_healthy",
                "closed_control_pipe_fails_the_cancel_writer_join",
            ]
        )
    else:
        expected.append(
            "windows_stderr_capture_timeout_reclaims_reader_with_open_writer"
        )
    suites = [command[i + 1] for i, value in enumerate(command) if value == "--suite"]
    expected_suites = [f"profile_native_supervision::{name}" for name in expected]
    if timing_os == "Linux":
        expected_suites.append(
            "console_sinks::child_sink_stalled_pipe_is_bounded_and_does_not_change_inherited_flags"
        )
    expected_suites.append(
        "delegate_preflight_native::preflight_probe_times_out_kills_and_reaps"
    )
    if timing_os == "Linux":
        expected_suites.append(
            "delegate_preflight_native::preflight_probe_timeout_kills_the_whole_process_group"
        )
    assert suites == expected_suites
    assert ("SKIP interpreter process-group bound:" in result.stdout) is (
        timing_os != "Linux"
    )
    assert command[command.index("-p") + 1] == "aiperf"
    assert command[command.index("--features") + 1] == "test-util"
    assert command[command.index("--test") + 1] == "integration"
    assert command[command.index("--test-threads") + 1] == "1"
    assert "--all-features" not in command and "--no-default-features" not in command
    delegate_source = (
        ROOT / "crates/aiperf/tests/integration/delegate_preflight_native.rs"
    ).read_text()
    assert set(_serial_marked_functions(delegate_source)) == {
        "preflight_probe_times_out_kills_and_reaps",
        "preflight_probe_timeout_kills_the_whole_process_group",
    }
    source = (
        ROOT / "crates/aiperf/tests/integration/profile_native_supervision.rs"
    ).read_text()
    marked = _serial_marked_functions(source)
    assert set(expected) <= set(marked)
    assert "native_terminal_failure_late_stderr_fixture" not in marked
    assert "native_terminal_failure_late_stderr_source_fixture" not in marked


@pytest.mark.parametrize("timing_os", ["Linux", "Darwin", "Windows_NT"])
def test_console_sinks_keep_linux_only_ordinary_and_serial_ownership(
    toolbox, timing_os: str
) -> None:
    """A Linux pipe fixture must not create an empty selector on other hosts."""
    ordinary = (
        "console_sinks::child_sink_redirected_file_shares_offset_and_preserves_append"
    )
    serial = "console_sinks::child_sink_stalled_pipe_is_bounded_and_does_not_change_inherited_flags"
    for count, (target, selector) in enumerate(
        [
            ("test-cli-native-unit-integration", ordinary),
            ("test-cli-supervision-timing-serial", serial),
        ],
        start=1,
    ):
        result, commands = toolbox(target, f"RUNTIME_TIMING_OS={timing_os}")
        assert result.returncode == 0, result.stderr
        assert len(commands) == count
        command = commands[-1]
        suites = [
            command[i + 1] for i, value in enumerate(command) if value == "--suite"
        ]
        assert (selector in suites) is (timing_os == "Linux")
        assert "console_sinks" not in suites
    source = (ROOT / "crates/aiperf/tests/integration/console_sinks.rs").read_text()
    assert _serial_marked_functions(source) == [serial.split("::")[1]]


def _serial_marked_functions(source: str) -> list[str]:
    marker = '#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]'
    return re.findall(
        rf"{re.escape(marker)}(?:\s*#\[[^\]]*\])*\s+(?:async )?fn ([a-zA-Z0-9_]+)\(",
        source,
    )


@pytest.mark.parametrize(
    "attributes",
    [
        "",
        '#[cfg(target_os = "linux")]\n',
        "#[cfg(\n    unix\n)]\n",
        "#[cfg(unix)]\n#[allow(dead_code)]\n",
    ],
)
def test_serial_marker_guard_allows_intervening_attributes(attributes: str) -> None:
    marker = '#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]'
    assert _serial_marked_functions(
        f"{marker}\n{attributes}async fn probe() {{}}\nfn ordinary() {{}}"
    ) == ["probe"]


def test_serial_marker_guard_covers_existing_raw_pipe_functions() -> None:
    source = (
        ROOT / "crates/engine/tests/kernel/integration/event_writer_raw_pipe.rs"
    ).read_text()
    assert _serial_marked_functions(source) == [
        "writer_thread_hits_deadline_against_a_genuinely_stalled_raw_pipe",
        "a_stalled_reliable_frame_never_delivers_the_terminal_frame",
        "finish_returns_promptly_even_with_another_handle_clone_still_alive",
    ]


def test_every_marked_runtime_case_has_a_hard_serial_executor(toolbox) -> None:
    """Every marked physical runtime window is hard-executed."""
    selectors = set()
    for timing_os in ("Linux", "Darwin", "Windows_NT"):
        result, commands = toolbox(
            "test-native-unit-timing-serial",
            f"RUNTIME_TIMING_OS={timing_os}",
            "CI=false",
        )
        assert result.returncode == 0, result.stderr
        for command in commands:
            if command[command.index("-p") + 1] == "aiperf-engine":
                selectors.update(
                    command[i + 1]
                    for i, value in enumerate(command)
                    if value == "--suite"
                )
    marked = []
    engine_tests = ROOT / crate_directory("aiperf-engine") / "tests"
    for source in engine_tests.glob("*/integration/*.rs"):
        if source.parts[-3] not in {
            "runtime",
            "kernel",
            "input",
            "request",
            "capture",
            "phase",
            "graph",
        }:
            continue
        for function in _serial_marked_functions(source.read_text()):
            name = f"{source.parts[-3]}_integration::{source.stem}::{function}"
            marked.append(name)
            assert any(
                name == selector or name.startswith(f"{selector}::")
                for selector in selectors
            ), name
    assert marked


def test_every_marked_cli_case_has_a_hard_serial_executor(toolbox) -> None:
    """A serial marker must never turn a suite into ignored-everywhere coverage."""
    selectors = set()
    for timing_os in ("Linux", "Darwin", "Windows_NT"):
        result, commands = toolbox(
            "test-native-unit-timing-serial",
            f"RUNTIME_TIMING_OS={timing_os}",
            f"NATIVE_PARENT_CLEANUP_OS={timing_os}",
            "CI=false",
        )
        assert result.returncode == 0, result.stderr
        for command in commands:
            if command[command.index("-p") + 1] == "aiperf":
                selectors.update(
                    command[i + 1]
                    for i, value in enumerate(command)
                    if value == "--suite"
                )
    marked = []
    for source in (ROOT / "crates/aiperf/tests/integration").glob("*.rs"):
        for function in _serial_marked_functions(source.read_text()):
            name = f"{source.stem}::{function}"
            marked.append(name)
            assert any(
                name == selector or name.startswith(f"{selector}::")
                for selector in selectors
            ), name
    assert marked


def test_kube_inventory_suites_have_ordinary_hard_executor(toolbox) -> None:
    """Inventory pagination and UID witnesses must not depend on nightly runs."""
    result, commands = toolbox("test-cli-eval-kube-integration")
    assert result.returncode == 0, result.stderr
    selectors = {
        command[index + 1]
        for command in commands
        for index, value in enumerate(command)
        if value == "--suite"
    }
    assert {"kube_identity_mutations", "kube_inventory_pagination"} <= selectors

    registration = (ROOT / "crates/aiperf/tests/integration.rs").read_text()
    assert (
        '#[path = "integration/kube_identity_mutations.rs"]\n'
        '#[cfg(feature = "kube")]\n'
        "mod kube_identity_mutations;"
    ) in registration
    assert (
        '#[path = "integration/kube_inventory_pagination.rs"]\n'
        '#[cfg(feature = "kube")]\n'
        "mod kube_inventory_pagination;"
    ) in registration
    source = (
        ROOT / "crates/aiperf/tests/integration/kube_inventory_pagination.rs"
    ).read_text()
    tests = re.findall(r"(?m)^fn (native_[a-z0-9_]+)\(\)", source)
    assert tests == [
        "native_list_collects_all_pages_in_api_order_as_one_full_json_array",
        "native_list_collects_direct_jobset_and_owned_pod_pages",
        "native_list_direct_pod_page_failure_discards_partial_inventory",
        "native_cleanup_selects_a_later_page_direct_jobset_without_mutating",
        "native_cleanup_aborts_before_mutation_when_a_direct_page_fails",
        "native_list_later_page_api_failure_emits_no_successful_partial_json",
        "native_logs_pages_pod_selection_preserves_selector_and_raw_log_bytes",
    ]
    assert source.count("#[test]") == len(tests)
    assert "#[ignore" not in source

    identity_source = (
        ROOT / "crates/aiperf/tests/integration/kube_identity_mutations.rs"
    ).read_text()
    identity_tests = re.findall(
        r"(?m)^fn ((?:cluster|cancel|direct|cleanup)_[a-z0-9_]+)\(\)", identity_source
    )
    assert identity_tests == [
        "cluster_rejects_unfenced_and_stale_mutations_without_losing_state",
        "cluster_teardown_reports_worker_failure_without_double_panic",
        "cancel_child_selector_without_explicit_target_is_usage_error",
        "cancel_kind_discovery_carries_the_list_selected_uid",
        "cancel_variation_and_trial_carry_the_selected_child_uid",
        "direct_name_and_saved_name_resolve_the_current_identity",
        "cleanup_terminal_replacement_refuses_delete_and_reports_partial_progress",
        "cleanup_replacement_after_cancel_is_not_deleted",
        "cleanup_delete_rebases_version_after_its_own_cancel",
        "cleanup_confirmation_does_not_authorize_the_post_inventory_replacement",
    ]
    assert identity_source.count("#[test]") == len(identity_tests)
    assert "#[ignore" not in identity_source


def test_product_unit_serialization_is_step_local_after_cache() -> None:
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-e2e-tests.yml").read_text()
    )
    job = workflow["jobs"]["rust-e2e"]
    step = next(s for s in job["steps"] if s.get("id") == "in-crate-unit-suites")
    assert job["runs-on"] == "ubuntu-latest"
    assert job["timeout-minutes"] == 360
    assert job["env"] == {
        "CARGO_INCREMENTAL": "0",
        "CARGO_PROFILE_DEV_DEBUG": "0",
        "CARGO_PROFILE_DEV_STRIP": "symbols",
        "CARGO_PROFILE_TEST_DEBUG": "0",
        "CARGO_PROFILE_TEST_STRIP": "symbols",
        "RUST_BACKTRACE": "1",
        "E2E_TEST_THREADS": "2",
        "AIPERF_E2E_DEADLINE_SCALE": "4",
    }
    assert step == {
        "name": "Run Rust in-crate unit suites",
        "id": "in-crate-unit-suites",
        "timeout-minutes": 60,
        "env": {"CARGO_BUILD_JOBS": "1"},
        "run": "source tools/ci_workspace_resources.sh\nmake test-rust-lib\n",
    }
    cache_index = next(
        i for i, s in enumerate(job["steps"]) if "rust-cache@" in s.get("uses", "")
    )
    assert cache_index < job["steps"].index(step)
    assert job["steps"][cache_index]["with"] == {
        # The Cargo workspace is the native tree.
        "workspaces": "rust -> target",
        "shared-key": "e2e-linux-amd64",
        "save-if": "${{ github.ref == 'refs/heads/main' }}",
    }
    assert "CARGO_BUILD_JOBS" not in workflow.get("env", {})
    for other_job in workflow["jobs"].values():
        assert "CARGO_BUILD_JOBS" not in other_job.get("env", {})
        for other_step in other_job["steps"]:
            if other_step is not step:
                assert "CARGO_BUILD_JOBS" not in other_step.get("env", {})
            assert "CARGO_BUILD_JOBS" not in other_step.get("run", "")
    assert "CARGO_BUILD_JOBS" not in (ROOT / ".cargo/config.toml").read_text()


@pytest.mark.parametrize("exit_code", [0, 23])
def test_product_unit_make_preserves_serialization_and_status(
    tmp_path: Path, exit_code: int
) -> None:
    """Run the workflow shell and real Make alias with a Cargo recording probe."""
    if sys.platform != "linux":
        pytest.skip("the workflow shell and resource monitor require Linux")
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-e2e-tests.yml").read_text()
    )
    job = workflow["jobs"]["rust-e2e"]
    step = next(s for s in job["steps"] if s.get("id") == "in-crate-unit-suites")
    log = tmp_path / "cargo.json"
    cargo = tmp_path / "cargo"
    cargo.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "Path(os.environ['PROBE_LOG']).write_text(json.dumps([sys.argv[1:], "
        "os.environ['CARGO_BUILD_JOBS'], os.environ['RUSTFLAGS']]))\n"
        f"sys.exit({exit_code})\n"
    )
    cargo.chmod(0o755)
    environment = {
        **os.environ,
        "CARGO_BUILD_JOBS": "3",
        **workflow.get("env", {}),
        **job["env"],
        **step["env"],
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "PROBE_LOG": str(log),
        "RUSTFLAGS": "--cfg tokio_unstable -C link-arg=-fuse-ld=mold",
    }
    for key in ("MAKEFLAGS", "MFLAGS", "MAKEOVERRIDES", "CARGO"):
        environment.pop(key, None)
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == (2 if exit_code else 0), result.stderr
    assert orjson.loads(log.read_bytes()) == [
        ["test", "--workspace", "--lib", "--locked", "--"],
        "1",
        environment["RUSTFLAGS"],
    ]
    if exit_code:
        assert "Error 23" in result.stderr


def _monitor_probe_namespace(content: str) -> dict:
    monitor = (ROOT / "tools/ci_workspace_resources.sh").read_text()
    python = monitor.split("<<'PY' &\n", 1)[1].split("\nPY\n", 1)[0]
    module = ast.parse(python)
    namespace = {"math": math, "read": lambda _: content}
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and node.name in {
            "pressure",
            "kernel_vmstat",
            "cgroup_limit",
        }:
            exec(ast.unparse(node), namespace)
    return namespace


def test_workspace_monitor_probes_emit_only_allowlisted_numeric_data() -> None:
    secret = "must-not-appear-in-telemetry"
    namespace = _monitor_probe_namespace(
        f"some avg10=1.25 avg60=2.5 avg300=0.0 total=123 secret={secret}\n"
        "full avg10=0.0 avg60=0.0 avg300=0.0 total=0\n"
        f"private secret={secret}\n"
    )
    assert namespace["pressure"]("ignored") == {
        "some": {"avg10": 1.25, "avg60": 2.5, "avg300": 0.0, "total": 123},
        "full": {"avg10": 0.0, "avg60": 0.0, "avg300": 0.0, "total": 0},
    }
    namespace = _monitor_probe_namespace(
        f"oom_kill 2\npgmajfault 3\npswpin 4\npswpout 5\nsecret {secret}\n"
    )
    assert namespace["kernel_vmstat"]() == {
        "oom_kill": 2,
        "pgmajfault": 3,
        "pswpin": 4,
        "pswpout": 5,
    }
    assert _monitor_probe_namespace("max\n")["cgroup_limit"]("ignored") == "max"
    assert _monitor_probe_namespace("8192\n")["cgroup_limit"]("ignored") == 8192


@pytest.mark.parametrize("value", ["nan", "inf", "-1", "not-a-number"])
def test_workspace_monitor_rejects_invalid_pressure_values(value: str) -> None:
    with pytest.raises(ValueError):
        _monitor_probe_namespace(f"some avg10={value}\n")["pressure"]("ignored")


def _monitor_emitter_source() -> str:
    monitor = (ROOT / "tools/ci_workspace_resources.sh").read_text()
    python = monitor.split("<<'PY' &\n", 1)[1].split("\nPY\n", 1)[0]
    module = ast.parse(python)
    emitter = next(
        (
            node
            for node in module.body
            if isinstance(node, ast.FunctionDef) and node.name == "emit_record"
        ),
        None,
    )
    assert emitter is not None, "telemetry needs a single-write JSONL emitter"
    calls = [
        node
        for node in ast.walk(module)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "emit_record"
    ]
    assert len(calls) == 2, "both sample and stopped records must use the emitter"
    assert isinstance(calls[0].args[0], (ast.Name, ast.Dict))
    return ast.unparse(emitter)


def _race_monitor_emitter(
    source: str, records: list[dict]
) -> tuple[bytes, list[bytes]]:
    """Force a second writer between print's payload and newline, without sleeps.

    The real pipe has a concurrent reader as well. An atomic emitter requests its
    descriptor before writing; a split print reaches write() with a partial line.
    In either case the competing writer completes at that exact rendezvous.
    """
    read_fd, write_fd = os.pipe()
    trigger, done = Event(), Event()
    chunks: list[bytes] = []
    writes: list[bytes] = []

    def read() -> None:
        with os.fdopen(read_fd, "rb", buffering=0) as reader:
            while chunk := reader.read(65536):
                chunks.append(chunk)

    def compete() -> None:
        try:
            if trigger.wait(5):
                os.write(write_fd, b'{"event":"competing-writer"}\n')
        finally:
            done.set()

    class Stream:
        def rendezvous(self) -> None:
            trigger.set()
            assert done.wait(5), "competing writer did not complete"

        def fileno(self) -> int:
            self.rendezvous()
            return write_fd

        def write(self, value: str) -> int:
            os.write(write_fd, value.encode())
            self.rendezvous()
            return len(value)

        def flush(self) -> None:
            pass

    def write(fd: int, payload: bytes) -> int:
        writes.append(payload)
        return os.write(fd, payload)

    reader = Thread(target=read, daemon=True)
    competitor = Thread(target=compete, daemon=True)
    reader.start()
    competitor.start()
    namespace = {
        "json": json,
        "os": SimpleNamespace(write=write, fpathconf=lambda *_: 4096),
        "sys": SimpleNamespace(stdout=Stream()),
    }
    try:
        exec(source, namespace)
        for record in records:
            namespace["emit_record"](record)
    finally:
        trigger.set()
        competitor.join(timeout=5)
        os.close(write_fd)
        reader.join(timeout=5)
    assert not competitor.is_alive()
    assert not reader.is_alive()
    return b"".join(chunks), writes


@pytest.mark.parametrize("oversized", [False, True])
def test_workspace_monitor_keeps_concurrent_jsonl_records_atomic(
    oversized: bool,
) -> None:
    processes = [
        {"pid": index, "name": "rustc", "ppid": 1, "rss_kib": 1000}
        for index in range(200 if oversized else 2)
    ]
    record = {
        "event": "workspace-resources",
        "compiler_processes": processes,
        "compiler_process_count": len(processes),
        "compiler_rss_sum_kib": 1000 * len(processes),
    }
    output, writes = _race_monitor_emitter(
        _monitor_emitter_source(),
        [record, {"event": "workspace-resource-monitor-stopped", "monitor_pid": 1}],
    )
    decoded = [orjson.loads(line) for line in output.splitlines()]
    assert [entry["event"] for entry in decoded] == [
        "competing-writer",
        "workspace-resources",
        "workspace-resource-monitor-stopped",
    ]
    sample = decoded[1]
    assert sample["compiler_process_count"] == (200 if oversized else 2)
    assert sample["compiler_rss_sum_kib"] == 1000 * sample["compiler_process_count"]
    if oversized:
        assert sample["compiler_processes_omitted"] == (
            sample["compiler_process_count"] - len(sample["compiler_processes"])
        )
        assert sample["compiler_processes_omitted"] > 0
    else:
        assert sample["compiler_processes"] == processes
    assert len(writes) == 2
    assert all(payload.endswith(b"\n") and len(payload) <= 4096 for payload in writes)


@pytest.mark.parametrize("total", [21, 25])
def test_workspace_monitor_labels_pretruncated_process_detail(total: int) -> None:
    """The ordinary top-20 selection must disclose omissions below PIPE_BUF."""
    processes = [
        {"pid": index, "name": "rustc", "ppid": 1, "rss_kib": 1000}
        for index in range(20)
    ]
    output, writes = _race_monitor_emitter(
        _monitor_emitter_source(),
        [
            {
                "event": "workspace-resources",
                "compiler_processes": processes,
                "compiler_process_count": total,
                "compiler_rss_sum_kib": 1000 * total,
            }
        ],
    )
    competitor, sample = [orjson.loads(line) for line in output.splitlines()]
    assert competitor == {"event": "competing-writer"}
    assert sample == {
        "event": "workspace-resources",
        "compiler_processes": processes,
        "compiler_process_count": total,
        "compiler_rss_sum_kib": 1000 * total,
        "compiler_processes_omitted": total - 20,
    }
    assert len(writes) == 1
    assert writes[0].endswith(b"\n") and len(writes[0]) < 4096


def test_workspace_monitor_concurrency_control_detects_split_print() -> None:
    """The same rendezvous deterministically shows that a split print interleaves."""
    output, _ = _race_monitor_emitter(
        "def emit_record(record):\n"
        "    print(json.dumps(record), file=sys.stdout, flush=True)\n",
        [{"event": "workspace-resources"}],
    )
    with pytest.raises(orjson.JSONDecodeError):
        for line in output.splitlines():
            orjson.loads(line)
    assert b'"competing-writer"' in output


def _popen_with_default_sigint(argv: list[str], **kwargs: Any) -> subprocess.Popen:
    """Start ``argv`` with SIGINT at its default disposition, as CI does.

    A runner starts each step shell with SIGINT at SIG_DFL. A launcher that
    runs pytest as a non-interactive asynchronous list (``sh -c '... &'``)
    instead leaves SIGINT and SIGQUIT ignored (POSIX 2.11), and a
    non-interactive bash silently refuses to trap a signal ignored on entry, so
    the step's ``trap 'exit 130' INT`` would never run and the probe would
    measure the launcher rather than the step. Exec resets a caught signal to
    SIG_DFL but keeps an ignored one ignored, so a Python handler installed
    for the duration of the spawn gives the child the runner's disposition.
    """
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        return subprocess.Popen(argv, **kwargs)
    finally:
        # None means a non-Python handler that cannot be reinstalled from here.
        if previous is not None:
            signal.signal(signal.SIGINT, previous)


@pytest.mark.parametrize("lane", ["workspace", "build", "product"])
@pytest.mark.parametrize(
    "outcome", ["success", "failure", "term", "int", "monitor-failure"]
)
def test_workspace_shutdown_monitor_streams_and_reaps_without_masking_status(
    tmp_path: Path, outcome: str, lane: str
) -> None:
    """Execute the actual shell/monitor with a controlled make, never Cargo."""
    if sys.platform != "linux":
        pytest.skip("the resource monitor and signal probe require Linux /proc")
    workflow_name = "rust-e2e-tests" if lane == "product" else "rust-ci"
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / f".github/workflows/{workflow_name}.yml").read_text()
    )
    job_name, step_name, command = {
        "workspace": (
            "test-workspace",
            "Run workspace tests (excluding aiperf)",
            "test-rust-workspace-no-cli",
        ),
        "build": ("build", "Build workspace", "build"),
        "product": ("rust-e2e", "Run Rust in-crate unit suites", "test-rust-lib"),
    }[lane]
    job = workflow["jobs"][job_name]
    step = next(step for step in job["steps"] if step.get("name") == step_name)
    tool = tmp_path / ("cargo" if lane == "build" else "make")
    tool.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        f"if sys.argv[1] != {command!r}: sys.exit(0)\n"
        # Both controlled writers emit complete records in one pipe write.
        "os.write(1, ('MAKE_PROBE ' + json.dumps([sys.argv[1:], "
        "os.environ['CARGO_BUILD_JOBS'], os.environ['RUSTFLAGS'], "
        "os.environ.get('RUST_BACKTRACE')]) + '\\n').encode())\n"
        "sys.stdin.readline()\n"
        "sys.exit(int(os.environ['PROBE_EXIT']))\n"
    )
    tool.chmod(0o755)
    suite_driver = tmp_path / "python"
    suite_driver.write_text("#!/bin/sh\nexit 0\n")
    suite_driver.chmod(0o755)
    if outcome == "monitor-failure":
        monitor = tmp_path / "python3"
        monitor.write_text("#!/bin/sh\nexit 19\n")
        monitor.chmod(0o755)
    environment = {
        **os.environ,
        **workflow.get("env", {}),
        **job.get("env", {}),
        **step.get("env", {}),
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "RUSTFLAGS": "-D warnings --cfg tokio_unstable -C link-arg=-fuse-ld=mold",
        "PROBE_EXIT": "23" if outcome in {"failure", "monitor-failure"} else "0",
        "PROBE_SECRET": "must-not-appear-in-resource-telemetry",
    }
    if lane == "build":
        environment.pop("RUST_BACKTRACE", None)
    with _popen_with_default_sigint(
        [
            "bash",
            "--noprofile",
            "--norc",
            "-eo",
            "pipefail",
            "-c",
            step["run"].replace("${{ matrix.name }}", "linux-amd64"),
        ],
        cwd=ROOT,
        env=environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
        start_new_session=True,
    ) as process:
        assert process.stdout is not None
        assert process.stdin is not None
        streamed = []
        sample = None
        make_call = None
        try:
            while make_call is None or (
                sample is None and outcome != "monitor-failure"
            ):
                ready, _, _ = select.select([process.stdout], [], [], 15)
                assert ready, "make/telemetry did not stream before command completion"
                line = process.stdout.readline()
                assert line, "step exited before the resource sample and make probe"
                streamed.append(line)
                if line.startswith(b"MAKE_PROBE "):
                    make_call = orjson.loads(line.removeprefix(b"MAKE_PROBE "))
                elif line.startswith(b"{"):
                    sample = orjson.loads(line)
            if outcome in {"term", "int"}:
                process.send_signal(
                    signal.SIGTERM if outcome == "term" else signal.SIGINT
                )
            process.stdin.write(b"finish\n")
            process.stdin.flush()
            stdout, stderr = process.communicate(timeout=15)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.communicate(timeout=15)
        output = b"".join(streamed) + stdout
    assert process.returncode == (
        143
        if outcome == "term"
        else 130
        if outcome == "int"
        else 23
        if outcome in {"failure", "monitor-failure"}
        else 0
    ), stderr.decode()
    assert environment["PROBE_SECRET"].encode() not in output + stderr
    assert make_call == [
        [command]
        if lane != "build"
        else [
            "build",
            "--workspace",
            "--all-targets",
            "--all-features",
            "--locked",
            "--keep-going",
        ],
        "1",
        environment["RUSTFLAGS"],
        None if lane == "build" else "1",
    ]
    if outcome == "monitor-failure":
        assert b"::warning::Workspace resource telemetry may be incomplete." in output
    else:
        assert sample is not None
        assert sample["event"] == "workspace-resources"
        assert sample["cpus"] > 0
        assert sample["meminfo_kib"]["MemTotal"] > 0
        assert sample["cpu_ticks"]
        assert "compiler_processes" in sample
        assert {
            "cgroup_root_memory_current_bytes",
            "cgroup_root_memory_peak_bytes",
            "cgroup_root_memory_events",
            "cgroup_root_memory_max_bytes",
            "cgroup_root_swap_current_bytes",
            "cgroup_root_swap_max_bytes",
            "cpu_pressure",
            "memory_pressure",
            "kernel_vmstat",
        } <= sample.keys() | set(sample["unavailable"])
        assert {"MemAvailable", "SwapTotal", "SwapFree"} <= sample["meminfo_kib"].keys()
        assert all(
            set(p) == {"pid", "ppid", "name", "rss_kib"}
            for p in sample["compiler_processes"]
        )
        stopped = [
            orjson.loads(line)
            for line in output.splitlines()
            if line.startswith(b"{")
            and orjson.loads(line)["event"] == "workspace-resource-monitor-stopped"
        ]
        assert stopped == [
            {
                "event": "workspace-resource-monitor-stopped",
                "monitor_pid": sample["monitor_pid"],
            }
        ]
        with pytest.raises(ProcessLookupError):
            os.kill(sample["monitor_pid"], 0)


def test_full_build_enlarges_the_windows_pagefile_before_compiling() -> None:
    """The Windows build leg raises its commit limit before any compilation.

    The step is unconditional at the workflow level (the local action is a
    no-op off Windows), so it needs no matrix guard in a gate member.
    """
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    steps = workflow["jobs"]["build"]["steps"]
    pagefile = next(
        i
        for i, step in enumerate(steps)
        if step.get("uses") == "./.github/actions/windows-pagefile"
    )
    assert "if" not in steps[pagefile]
    build = next(
        i for i, step in enumerate(steps) if step.get("id") == "build-workspace"
    )
    assert pagefile < build
    action = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/actions/windows-pagefile/action.yml").read_text()
    )
    (only,) = action["runs"]["steps"]
    assert only["if"] == "runner.os == 'Windows'"
    assert "NtCreatePagingFile" in only["run"]
    # The request keeps a larger configured maximum instead of lowering it.
    assert "Win32_PageFileSetting" in only["run"]
    assert "[Math]::Max($size, $existingMaximum)" in only["run"]


@pytest.mark.parametrize(
    ("platform", "initial_jobs"),
    [("windows-amd64", None), ("linux-amd64", None), ("linux-arm64", "1")],
)
@pytest.mark.parametrize("failure", [None, "build", "test"])
def test_full_build_preserves_profiles_and_windows_stops_after_build(
    tmp_path: Path, platform: str, initial_jobs: str | None, failure: str | None
) -> None:
    """Execute the workflow shell with child-process probes, never native Cargo."""
    if sys.platform == "win32":
        pytest.skip("POSIX executable probes; this is not native Windows proof")
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    job = workflow["jobs"]["build"]
    windows = next(
        leg
        for leg in job["strategy"]["matrix"]["include"]
        if leg["name"] == "windows-amd64"
    )
    assert (windows["build_timeout"], windows["timeout"]) == (180, 210)
    assert job["timeout-minutes"] == "${{ matrix.timeout }}"
    step = next(step for step in job["steps"] if step.get("id") == "build-workspace")
    assert step["timeout-minutes"] == "${{ matrix.build_timeout }}"
    # These profiles and diagnostics are deliberate; the step must not change them.
    assert workflow["env"] == {
        "CARGO_INCREMENTAL": "0",
        "CARGO_PROFILE_DEV_DEBUG": "0",
        "CARGO_PROFILE_DEV_STRIP": "symbols",
        "CARGO_PROFILE_TEST_DEBUG": "0",
        "CARGO_PROFILE_TEST_STRIP": "symbols",
    }
    log = tmp_path / "commands.jsonl"
    for name in ("cargo", "python"):
        tool = tmp_path / name
        tool.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "args = sys.argv[1:]\n"
            "with open(os.environ['PROBE_LOG'], 'a') as f:\n"
            "    f.write(json.dumps([args, os.environ.get('CARGO_BUILD_JOBS'), "
            "os.environ['RUSTFLAGS']]) + '\\n')\n"
            "failure = os.environ.get('PROBE_FAILURE')\n"
            "if failure == args[0] or (failure == 'test' and "
            "args[0] == 'tools/cargo_test_suites.py'):\n"
            "    sys.exit(23)\n"
        )
        tool.chmod(0o755)
    environment = {
        **os.environ,
        **workflow["env"],
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "PROBE_LOG": str(log),
        "PROBE_FAILURE": failure or "",
        "RUSTFLAGS": "-D warnings --cfg tokio_unstable",
    }
    environment.pop("CARGO_BUILD_JOBS", None)
    if initial_jobs is not None:
        environment["CARGO_BUILD_JOBS"] = initial_jobs
    result = subprocess.run(
        [
            "bash",
            "--noprofile",
            "--norc",
            "-eo",
            "pipefail",
            "-c",
            step["run"].replace("${{ matrix.name }}", platform),
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    expected_returncode = (
        23
        if failure == "build" or (failure == "test" and platform != "windows-amd64")
        else 0
    )
    assert result.returncode == expected_returncode, result.stderr
    calls = [orjson.loads(line) for line in log.read_bytes().splitlines()]
    build_index = next(i for i, call in enumerate(calls) if call[0][0] == "build")
    build_args = [
        "build",
        "--workspace",
        "--all-targets",
        "--all-features",
        "--locked",
        "--keep-going",
    ]
    if platform == "windows-amd64":
        build_args += ["--profile", "test", "--timings"]
    assert calls[build_index][0] == build_args
    # linux-amd64 keeps its provisional shutdown143 cap; windows-amd64 caps at
    # three rustc processes for its commit limit; arm64 inherits its earlier
    # GITHUB_ENV setting.
    build_jobs = {"linux-amd64": "1", "windows-amd64": "3"}.get(platform, initial_jobs)
    assert all(call[1] == build_jobs for call in calls[: build_index + 1])
    followups = calls[build_index + 1 :]
    if failure == "build":
        assert not followups, "a failed full build must not continue or retry"
    elif platform == "windows-amd64":
        assert not followups, "Windows native selections belong to the proof job"
    else:
        assert followups
        assert all(call[1] == build_jobs for call in followups)
        assert len(followups) == (1 if failure == "test" else 2)
    assert all(call[2] == "-D warnings --cfg tokio_unstable" for call in calls)


@pytest.mark.parametrize("failure", [None, "test"])
def test_windows_native_proof_serializes_and_stops_on_test_failure(
    tmp_path: Path, failure: str | None
) -> None:
    """The relocated selections execute serially and propagate test failure."""
    if sys.platform == "win32":
        pytest.skip("POSIX executable probes; this is not native Windows proof")
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    job = workflow["jobs"]["windows-inputs-proof"]
    assert job["timeout-minutes"] == 180
    step = next(
        step
        for step in job["steps"]
        if step.get("name") == "Run full Windows native selections"
    )
    assert step["env"]["CARGO_BUILD_JOBS"] == "1"
    log = tmp_path / "commands.jsonl"
    for name in ("cargo", "python"):
        tool = tmp_path / name
        tool.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "args = sys.argv[1:]\n"
            "with open(os.environ['PROBE_LOG'], 'a') as f:\n"
            "    f.write(json.dumps([args, os.environ.get('CARGO_BUILD_JOBS'), "
            "os.environ['RUSTFLAGS']]) + '\\n')\n"
            "if os.environ.get('PROBE_FAILURE') == 'test' and "
            "args[0] == 'tools/cargo_test_suites.py':\n"
            "    sys.exit(23)\n"
        )
        tool.chmod(0o755)
    environment = {
        **os.environ,
        **step["env"],
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "PROBE_LOG": str(log),
        "PROBE_FAILURE": failure or "",
        "RUSTFLAGS": "-D warnings --cfg tokio_unstable",
    }
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == (23 if failure else 0), result.stderr
    calls = [orjson.loads(line) for line in log.read_bytes().splitlines()]
    assert len(calls) == (1 if failure else 5)
    assert all(call[1] == "1" for call in calls)
    assert all(call[2] == "-D warnings --cfg tokio_unstable" for call in calls)


def test_windows_native_lib_selectors_resolve_and_fsio_has_windows_clippy() -> None:
    """Every Windows lib selector resolves non-Unix; fsio also gets Windows Clippy."""
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    proof = next(
        step
        for step in workflow["jobs"]["windows-inputs-proof"]["steps"]
        if step.get("name") == "Run full Windows native selections"
    )
    commands = [
        line
        for line in proof["run"].replace("\\\n", " ").splitlines()
        if "tools/cargo_test_suites.py" in line
    ]
    lib_command = next(
        command
        for command in commands
        if "--lib" in command and "publish::tests" in command
    )
    argv = shlex.split(lib_command)
    assert argv[:2] == ["python", "tools/cargo_test_suites.py"]
    assert argv[argv.index("--") + 1 :] == [
        "cargo",
        "test",
        "--locked",
        "--workspace",
        "--all-features",
        "--lib",
    ]
    suites = [argv[index + 1] for index, value in enumerate(argv) if value == "--suite"]
    exact_windows = {
        "sweep::publish::tests::rotation_archives_the_prior_generation_and_leaves_a_first_run_untouched": (
            "crates/aiperf/src/sweep/publish.rs",
            "rotation_archives_the_prior_generation_and_leaves_a_first_run_untouched",
        ),
        "sweep::publish::tests::rotation_repeated_siblings_preserve_whole_subtrees_and_other_cells": (
            "crates/aiperf/src/sweep/publish.rs",
            "rotation_repeated_siblings_preserve_whole_subtrees_and_other_cells",
        ),
        "sweep::publish::tests::rotation_directory_probes_and_archive_collisions_fail_closed": (
            "crates/aiperf/src/sweep/publish.rs",
            "rotation_directory_probes_and_archive_collisions_fail_closed",
        ),
        "sweep::publish::tests::rotation_clears_the_prepublished_design_directory_for_a_rerun": (
            "crates/aiperf/src/sweep/publish.rs",
            "rotation_clears_the_prepublished_design_directory_for_a_rerun",
        ),
        "sweep::publish::tests::rotation_notice_announces_the_absolute_archive_destination": (
            "crates/aiperf/src/sweep/publish.rs",
            "rotation_notice_announces_the_absolute_archive_destination",
        ),
        "sweep::artifacts::tests::windows_planner_recovery_truncates_valid_unterminated_tail_and_appends": (
            "crates/aiperf/src/sweep/artifacts.rs",
            "windows_planner_recovery_truncates_valid_unterminated_tail_and_appends",
        ),
        "fsio::windows_nt::tests::component_validation_rejects_paths_and_preserves_direct_child_names": (
            "crates/core/src/fsio/windows_nt.rs",
            "component_validation_rejects_paths_and_preserves_direct_child_names",
        ),
        "fsio::windows_nt::tests::directory_names_stay_on_the_retained_directory_after_a_junction_swap": (
            "crates/core/src/fsio/windows_nt.rs",
            "directory_names_stay_on_the_retained_directory_after_a_junction_swap",
        ),
        "fsio::windows_nt::tests::directory_batch_accepts_a_final_one_character_record": (
            "crates/core/src/fsio/windows_nt.rs",
            "directory_batch_accepts_a_final_one_character_record",
        ),
        "fsio::windows_nt::tests::directory_batch_accepts_multiple_records_and_padding": (
            "crates/core/src/fsio/windows_nt.rs",
            "directory_batch_accepts_multiple_records_and_padding",
        ),
        "fsio::windows_nt::tests::directory_batch_rejects_a_name_overlapping_the_next_record": (
            "crates/core/src/fsio/windows_nt.rs",
            "directory_batch_rejects_a_name_overlapping_the_next_record",
        ),
        "fsio::windows_nt::tests::directory_batch_rejects_offset_underflow_and_truncation": (
            "crates/core/src/fsio/windows_nt.rs",
            "directory_batch_rejects_offset_underflow_and_truncation",
        ),
        "fsio::windows_nt::tests::directory_batch_rejects_unaligned_records_and_odd_name_lengths": (
            "crates/core/src/fsio/windows_nt.rs",
            "directory_batch_rejects_unaligned_records_and_odd_name_lengths",
        ),
        "fsio::staged_dir::windows_tests::a_name_that_is_not_one_plain_component_is_refused": (
            "crates/core/src/fsio/staged_dir.rs",
            "a_name_that_is_not_one_plain_component_is_refused",
        ),
        "runs::trial::images::ledger::tests::loading_refuses_a_replaced_path_without_repairing_the_locked_inode": (
            "crates/eval/src/runs/trial/images/ledger.rs",
            "loading_refuses_a_replaced_path_without_repairing_the_locked_inode",
        ),
        "runs::trial::images::ledger::tests::append_refuses_a_path_replaced_after_the_writer_opened": (
            "crates/eval/src/runs/trial/images/ledger.rs",
            "append_refuses_a_path_replaced_after_the_writer_opened",
        ),
        "runs::trial::images::ledger::tests::windows_writer_reopens_a_nonempty_ledger_for_append": (
            "crates/eval/src/runs/trial/images/ledger.rs",
            "windows_writer_reopens_a_nonempty_ledger_for_append",
        ),
        "runs::trial::images::ledger::tests::windows_symlinks_are_refused_without_touching_their_targets": (
            "crates/eval/src/runs/trial/images/ledger.rs",
            "windows_symlinks_are_refused_without_touching_their_targets",
        ),
    }
    assert suites == list(exact_windows)
    for selector, (path, function) in exact_windows.items():
        assert suites.count(selector) == 1
        module_path, leaf = selector.rsplit("::", 1)
        assert leaf == function
        owner = ROOT / path
        # Pin the whole module path, not only the leaf: the selector must name
        # the module this `src/` file declares, so a path such as
        # `publish::tests` cannot drift to another file's test module while the
        # leaf still matches.
        relative = owner.relative_to(ROOT)
        src_module = "::".join(
            relative.with_suffix("").parts[relative.parts.index("src") + 1 :]
        )
        inner = module_path.removeprefix(f"{src_module}::")
        assert inner != module_path, selector
        source = owner.read_text()
        assert re.search(rf"\bmod {re.escape(inner)} \{{", source), selector
        match = re.search(
            rf"(?P<attributes>(?:[ \t]*#\[[^\n]+\]\n)+)[ \t]*fn {function}\(",
            source,
        )
        assert match, selector
        assert "#[cfg(unix)]" not in match.group("attributes"), selector

    windows = workflow["jobs"]["windows-target-check"]
    toolchain = next(
        step for step in windows["steps"] if step.get("name") == RUSTUP_STEP
    )
    assert toolchain["env"]["RUST_COMPONENTS"] == "clippy"
    assert toolchain["env"]["RUST_TARGETS"] == "x86_64-pc-windows-gnu"
    workspace_lint = next(
        step
        for step in windows["steps"]
        if step.get("name") == "Lint every target for Windows"
    )
    assert set(workspace_lint) == {"name", "shell", "run"}
    assert workspace_lint["shell"] == "bash"
    body = [
        " ".join(line.split())
        for line in workspace_lint["run"].replace("\\\n", " ").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert body == [
        '[[ "$RUSTFLAGS" == *tokio_unstable* ]] || {',
        'echo "::error::RUSTFLAGS must keep --cfg tokio_unstable (see Compose RUSTFLAGS)"',
        "exit 1",
        "}",
        "cargo clippy --workspace --all-targets --all-features --locked "
        "--keep-going --target x86_64-pc-windows-gnu -- -D warnings",
    ]
    lint = next(
        step
        for step in windows["steps"]
        if step.get("name") == "Lint aiperf-core fsio for Windows"
    )
    command = " ".join(lint["run"].replace("\\\n", " ").split())
    assert (
        "cargo clippy --locked -p aiperf-core --all-targets --all-features "
        "--target x86_64-pc-windows-gnu -- -D warnings"
    ) in command


def test_hard_native_job_has_a_cold_feature_graph_budget() -> None:
    """The hard owner budgets CLI units and distinct native feature graphs together."""
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    job = workflow["jobs"]["test-cli-lib"]
    assert job["name"] == "cargo test (linux-amd64, CLI units and native serial proofs)"
    assert job["timeout-minutes"] == 120
    assert not job.get("continue-on-error", False)


# Single-output guards are derived from declared detector outputs below.
_GATE_GUARD = "needs.detect-changes.outputs.run_rust == 'true'"
# An unconditional member carries no `if:` and may depend on `detect-changes`
# alone, which runs on every reviewable event -- so it is selected whenever the
# gate is.
_UNCONDITIONAL_MEMBER_NEEDS = "detect-changes"

# The one narrowing permitted on either aggregate: a draft pull request reports
# `skipped` instead of a fabricated pass or a red aggregate for a fanout that
# was deliberately not started. Pinned as an exact string because widening it
# (an added conjunct, a flipped comparison) would let a reviewable change skip
# the gate.
_GATE_RUNS_UNLESS_DRAFT = (
    "always() && (github.event_name != 'pull_request' "
    "|| github.event.pull_request.draft == false)"
)
# The two aggregate handles. Both carry the draft exclusion on top of always().
_GATE_JOB_NAMES = ("rust-ci-gate", "rust-fast-gate")


def _gate_guards(jobs: dict) -> set[str]:
    """Every legitimate detect-changes guard, one per declared output.

    ``run_rust`` selects the fast merge lane's native jobs; a narrower declared
    output can select a source-only job that builds nothing, so a tools-only
    change does not pull the fast-lane platform checks in for a Python edit.
    Deriving the set from the declared outputs keeps the invariant
    honest: a guard naming an output that is not declared would be empty, so
    the job would be skipped forever while the gate accepts ``skipped``.
    """
    outputs = jobs["detect-changes"]["outputs"]
    guards = {f"needs.detect-changes.outputs.{name} == 'true'" for name in outputs}
    if {"run_rust", "run_paths"} <= outputs.keys():
        guards.add(_GATE_GUARD + " || needs.detect-changes.outputs.run_paths == 'true'")
    return guards


def _gate_member_violations(gate: dict, jobs: dict) -> dict[str, tuple[object, object]]:
    """Gate members that could be skipped for a reason other than detect-changes.

    A member is safe when it carries a detect-changes guard, or when it is
    unconditional and depends on ``detect-changes`` alone. "No `if`" alone is
    not enough: GitHub's implicit success condition applies to `needs` too, so
    an unconditional member that depends on a job which can skip -- a
    source-only job, say, which skips whenever the detector says the change is
    not relevant -- skips with it, and the gate accepts `skipped` as passed.
    Returns ``{name: (if, needs)}`` for every member that is neither.
    """
    guards = _gate_guards(jobs)
    violations: dict[str, tuple[object, object]] = {}
    for name in gate["needs"]:
        if name == "detect-changes":
            continue
        job = jobs[name]
        if job.get("if") in guards:
            continue
        # A macOS member also skips every `pull_request` run; the gates
        # classify that skip by event (see
        # `test_aggregates_accept_skipped_macos_members_only_on_pull_request`).
        if name in _MACOS_JOBS and job.get("if") == (
            _MACOS_JOBS[name] + _MACOS_EVENT_GUARD
        ):
            continue
        # The fast aggregate carries the same always()-plus-draft condition as
        # the complete one, so it runs whenever the complete gate does and can
        # never be skipped out from under it.
        if name in _GATE_JOB_NAMES and job.get("if") == _GATE_RUNS_UNLESS_DRAFT:
            continue
        if job.get("if") is None and job.get("needs") in (
            None,
            _UNCONDITIONAL_MEMBER_NEEDS,
        ):
            continue
        violations[name] = (job.get("if"), job.get("needs"))
    return violations


def test_cli_config_validate_has_a_required_pr_executor() -> None:
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    assert "test-cli-lib" in workflow["jobs"]["rust-ci-gate"]["needs"]
    job = workflow["jobs"]["test-cli-lib"]
    step = next(
        step
        for step in job["steps"]
        if step.get("name")
        == "Run CLI configuration, preflight, log-refusal and archive integration tests"
    )
    # Pin the four mandatory commands, not their comments or shell layout.
    # Removing `run`, dropping a suite, or changing a filter must still fail.
    executable = "\n".join(
        line
        for line in step["run"].splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )
    commands = [
        command.split()
        for command in executable.replace("\\\n", " ").splitlines()
        if command.strip()
    ]
    assert commands == [
        [
            "cargo",
            "test",
            "-p",
            "aiperf",
            "--test",
            "integration",
            "--all-features",
            "--locked",
            "config_validate::",
        ],
        [
            "cargo",
            "test",
            "-p",
            "aiperf",
            "--test",
            "integration",
            "--all-features",
            "--locked",
            "native_profile_search_options::config_sweepflags_document_sla_filters_reach_the_emitted_sweep_artifact",
        ],
        [
            "cargo",
            "test",
            "-p",
            "aiperf",
            "--test",
            "integration",
            "--all-features",
            "--locked",
            "slurm_generate_quoting::",
        ],
        [
            "python3",
            "tools/cargo_test_suites.py",
            "--suite",
            "profile_native_supervision::native_child_stderr_log_opens_and_appends_a_regular_file",
            "--suite",
            "profile_native_supervision::native_child_stderr_log_refuses_a_symlinked_log_directory",
            "--suite",
            "profile_native_supervision::native_child_stderr_log_refuses_a_symlinked_log_file",
            "--suite",
            "profile_native_supervision::native_profile_parent_and_child_logs_refuse_preplanted_symlinks_in_order",
            "--suite",
            "dataset_cache_archive_e2e::finite_baseten_archive_creation_with_large_deferred_payload_has_cursor_headroom",
            "--",
            "cargo",
            "test",
            "-p",
            "aiperf",
            "--test",
            "integration",
            "--all-features",
            "--locked",
        ],
    ]
    suites = [
        command[index + 1]
        for command in commands
        for index, value in enumerate(command)
        if value == "--suite"
    ]
    # Source-resolve every per-PR selector against its owning integration file,
    # as the Windows lib selector check does: exact command equality alone
    # cannot tell a renamed or moved case from one that still exists.
    exact_per_pr = {
        "profile_native_supervision::native_child_stderr_log_opens_and_appends_a_regular_file": (
            "crates/aiperf/tests/integration/profile_native_supervision.rs",
            "native_child_stderr_log_opens_and_appends_a_regular_file",
        ),
        "profile_native_supervision::native_child_stderr_log_refuses_a_symlinked_log_directory": (
            "crates/aiperf/tests/integration/profile_native_supervision.rs",
            "native_child_stderr_log_refuses_a_symlinked_log_directory",
        ),
        "profile_native_supervision::native_child_stderr_log_refuses_a_symlinked_log_file": (
            "crates/aiperf/tests/integration/profile_native_supervision.rs",
            "native_child_stderr_log_refuses_a_symlinked_log_file",
        ),
        "profile_native_supervision::native_profile_parent_and_child_logs_refuse_preplanted_symlinks_in_order": (
            "crates/aiperf/tests/integration/profile_native_supervision.rs",
            "native_profile_parent_and_child_logs_refuse_preplanted_symlinks_in_order",
        ),
        "dataset_cache_archive_e2e::finite_baseten_archive_creation_with_large_deferred_payload_has_cursor_headroom": (
            "crates/aiperf/tests/integration/dataset_cache_archive_e2e.rs",
            "finite_baseten_archive_creation_with_large_deferred_payload_has_cursor_headroom",
        ),
    }
    assert suites == list(exact_per_pr)
    unix_only = {
        "profile_native_supervision::native_child_stderr_log_refuses_a_symlinked_log_directory",
        "profile_native_supervision::native_child_stderr_log_refuses_a_symlinked_log_file",
        "profile_native_supervision::native_profile_parent_and_child_logs_refuse_preplanted_symlinks_in_order",
    }
    for selector, (path, function) in exact_per_pr.items():
        module_path, leaf = selector.rsplit("::", 1)
        assert leaf == function
        owner = ROOT / path
        # The integration harness registers each file under its stem, so the
        # whole module path is pinned here, not only the leaf.
        assert module_path == owner.stem, selector
        match = re.search(
            rf"(?P<attributes>(?:[ \t]*#\[[^\n]+\]\n)+)[ \t]*fn {function}\(",
            owner.read_text(),
        )
        assert match, selector
        attributes = match.group("attributes")
        assert "#[test]" in attributes, selector
        assert ("#[cfg(unix)]" in attributes) == (selector in unix_only), selector
    assert not step.get("continue-on-error", False)


# The merge-time fast aggregate. Membership is load-bearing in both
# directions: dropping a member silently stops it from gating a merge, and
# adding a multi-hour platform leg makes every merge wait for the full matrix.
_FAST_GATE_JOB = "rust-fast-gate"
# Real checks that must keep reporting through the advisory full aggregate, but
# whose measured wall time or grouping keeps them out of the fast gate.
_SLOW_OR_PLATFORM_JOBS = {
    # Grouped matrix job: contains the 3,038-3,992s windows-amd64 leg alongside
    # the Linux legs, so the whole job is over an hour.
    "build",
    # Full macOS build+link (~8 min). The fast set covers it with the native
    # quick platform check; it stays here so a link failure still reports.
    "build-macos",
    # Linux-hosted amd64-gnu cross check (~9-15 min). The fast set covers it
    # with the native windows-amd64 leg of quick-platform-check; it stays here
    # for its gnu/msvc cfg-equivalence guard.
    "windows-target-check",
    # Package-scoped native inputs controls can still require a substantial
    # Windows test-binary build, so they stay out of the fast aggregate.
    "windows-inputs-proof",
    "test-workspace",
    "test-cli-lib",
    # 761-1093s, over 15 minutes in some runs, and its real-clock rate
    # assertions are load-sensitive, so it stays advisory.
    "test-timing-serial",
}


def test_rust_fast_gate_excludes_the_multi_hour_platform_matrix() -> None:
    """The slow checks stay visible in the full aggregate, never in the fast one.

    Preserving them in ``Rust CI Gate`` is the second half of the contract:
    excluding a job from the fast gate must not delete or hide it, or a
    slow-platform failure would stop reporting at all. ``test-timing-serial``
    is intentionally advisory and belongs to neither aggregate.
    """
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    jobs = workflow["jobs"]
    fast_needs = set(jobs[_FAST_GATE_JOB]["needs"])
    assert not (_SLOW_OR_PLATFORM_JOBS & fast_needs), (
        f"rust-fast-gate must not contain {sorted(_SLOW_OR_PLATFORM_JOBS & fast_needs)}"
    )
    full_needs = set(jobs["rust-ci-gate"]["needs"])
    preserved = _SLOW_OR_PLATFORM_JOBS - {"test-timing-serial"}
    assert preserved <= full_needs, (
        f"the full advisory aggregate dropped {sorted(preserved - full_needs)}; "
        "excluded-from-fast must not mean deleted-or-hidden"
    )
    assert "test-timing-serial" in jobs, (
        "test-timing-serial must remain a visible advisory job"
    )


# macOS runners are a shared, limited pool: every macOS job adds this clause to
# its detector selector, so no `pull_request` run starts one. The mirror push
# and main carry the macOS coverage.
_MACOS_EVENT_GUARD = " && github.event_name != 'pull_request'"
_MACOS_JOBS = {
    "build-macos": "needs.detect-changes.outputs.run_full == 'true'",
    "macos-eval-host": "needs.detect-changes.outputs.run_rust == 'true'",
    "quick-platform-check-macos": "needs.detect-changes.outputs.run_rust == 'true'",
}


def test_quick_platform_check_executes_aggregate_publication_on_windows() -> None:
    """Windows runs all three writers, the late-collision successor-byte control,
    and the followed-directory identity tests behind result-download claims."""
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    job = workflow["jobs"]["quick-platform-check"]
    windows_legs = {
        leg["name"]
        for leg in job["strategy"]["matrix"]["include"]
        if leg["name"].startswith("windows-")
    }
    assert windows_legs == {"windows-amd64", "windows-arm64"}
    step = next(
        step
        for step in job["steps"]
        if step.get("name") == "Test aggregate directory publication on Windows"
    )
    assert "if" not in step, "the gate member step must not skip itself by matrix"
    assert "if [[ '${{ matrix.name }}' == windows-* ]]; then" in step["run"], (
        "only the Windows commands, not the required step, may be conditional"
    )
    collision_selector = (
        "fsio::staged_dir::windows_tests::"
        "a_destination_created_after_staging_is_refused_and_never_adopted"
    )
    assert re.findall(r"--suite ([^ \n]+)", step["run"]) == [
        "export_integration::aggregate_publication::confidence_pair_publication_publishes_bytes_and_cleans_staging",
        "export_integration::aggregate_publication::collated_publication_publishes_all_three_files",
        "export_integration::sweep_aggregate::writer_atomically_publishes_exact_directory_and_refuses_replacement",
        collision_selector,
        "fsio::windows_nt::tests::following_directory_identity_accepts_cloud_attributes_but_not_files",
        "fsio_integration::windows_directory_identity::attribute_only_directory_open_retains_identity_and_refuses_files",
    ]
    assert step["run"].count("python tools/cargo_test_suites.py") == 3, (
        "the export trio, the aiperf-core fsio unit controls and the native "
        "directory identity test need separate anchored selections"
    )
    assert "cargo test --locked -p aiperf-results --test integration" in step["run"]
    assert "cargo test --locked -p aiperf-core --lib" in step["run"]
    assert "cargo test --locked -p aiperf-core --test integration" in step["run"]
    assert "--workspace" not in step["run"], (
        "native publication proof must not restore the multi-hour ARM workspace build"
    )
    staged_source = (ROOT / "crates/core/src/fsio/staged_dir.rs").read_text()
    windows_tests = staged_source.split("mod windows_tests", 1)[1]
    collision = windows_tests.split(
        "fn a_destination_created_after_staging_is_refused_and_never_adopted()", 1
    )[1].split("\n    }", 1)[0]
    assert 'std::fs::write(target.join("evidence"), b"another root")' in collision
    successor_read = (
        'std::fs::read(target.join("evidence")).unwrap(),\n            b"another root"'
    )
    assert successor_read in collision, (
        "the selected collision test must prove the successor bytes are unchanged"
    )


def test_quick_smoke_tests_runs_cli_surface_goldens_on_every_rust_change() -> None:
    """Help and rejection goldens are a fast-gate member, not nightly-only.

    Help text is authored across declaration owners in several crates, so no
    narrow path list can tell when the rendered surface moved, and an option
    help change that skips re-blessing the goldens must fail before merge rather
    than in a nightly suite sweep. The step reuses the
    native-cli leg's ``aiperf --test integration`` build and must stay an
    anchored, nonempty selector of exactly that suite.
    """
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    job = workflow["jobs"]["quick-smoke-tests"]
    step = next(
        step
        for step in job["steps"]
        if step.get("name") == "Run the CLI surface goldens"
    )
    commands = [
        line.strip()
        for line in step["run"].splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert commands == [
        "python3 tools/cargo_test_suites.py --suite cli_surface_goldens -- "
        "cargo test --locked -p aiperf --test integration",
    ]
    assert step["if"] == "matrix.suite == 'native-cli'"
    assert "env" not in step, (
        "the goldens step must inherit RUSTFLAGS from Compose RUSTFLAGS"
    )
    assert not step.get("continue-on-error", False)
    assert "--workspace" not in step["run"]
    assert (ROOT / "crates/aiperf/tests/integration/cli_surface_goldens.rs").is_file()
    assert (
        "cli_surface_goldens"
        in (ROOT / "crates/aiperf/tests/integration.rs").read_text()
    )


def test_quick_smoke_tests_pins_concrete_offline_value_suites() -> None:
    """The five concrete offline regressions stay exact, nonempty, and narrow."""
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    steps = workflow["jobs"]["quick-smoke-tests"]["steps"]
    workload_step = next(
        step
        for step in steps
        if step.get("name") == "Test concrete offline-value seams"
    )
    native_step = next(
        step
        for step in steps
        if step.get("name") == "Test native execute-v2 offline values"
    )
    script = workload_step["run"] + "\n" + native_step["run"]
    selectors = [
        (
            "input::online_tokenizer::tests::"
            "hf_hub_main_no_directory_applies_controller_decision_after_download"
        ),
        "dataset::remote::tests::remote_offline_environment_uses_shared_value_semantics",
        (
            "dataset::dataset_timing::tests::"
            "cache_environment_reports_effective_remote_offline_values"
        ),
        (
            "dataset_huggingface_integration::hub_revalidation::"
            "false_offline_values_download_through_the_real_hub"
        ),
        (
            "dry_run::recorded_replay_controls::"
            "aiperf_public_typed_wire_false_offline_values_download_local_shards"
        ),
    ]
    assert re.findall(r"--suite ([^ \n]+)", workload_step["run"]) == selectors[:4]
    assert re.findall(r"--suite ([^ \n]+)", native_step["run"]) == selectors[4:]
    script = "\n".join(
        line
        for line in script.splitlines()
        if line.strip() and not line.strip().startswith("#")
    )
    commands = []
    command = ""
    for line in script.splitlines():
        continued = line.rstrip().endswith("\\")
        fragment = line.rstrip().removesuffix("\\").strip()
        command = f"{command} {fragment}".strip()
        if not continued:
            commands.append(command)
            command = ""
    assert not command
    tokenizer, remote, timing, dataset, execute_v2 = selectors
    assert commands == [
        (
            "python3 tools/cargo_test_suites.py "
            f"--suite {tokenizer} --suite {remote} --suite {timing} "
            "--test-threads 1 -- cargo test --locked -p aiperf-workloads "
            "--features hub-download,test-util --lib"
        ),
        (
            "python3 tools/cargo_test_suites.py "
            f"--suite {dataset} --test-threads 1 -- "
            "cargo test --locked -p aiperf-workloads "
            "--features hub-download,test-util --test integration"
        ),
        (
            "python3 tools/cargo_test_suites.py "
            f"--suite {execute_v2} --test-threads 1 -- "
            "cargo test --locked -p aiperf --test dry_run"
        ),
    ]


@pytest.mark.parametrize(
    "system,arch,expected",
    [
        ("Linux", "x86_64", ["clang", "mold"]),
        ("Linux", "aarch64", ["clang", "ld.lld"]),
        ("Darwin", "arm64", []),
    ],
)
@pytest.mark.parametrize("missing", [None, "clang", "mold", "ld.lld"])
def test_doctor_checks_each_linux_linker_dependency(
    system: str,
    arch: str,
    expected: list[str],
    missing: str | None,
) -> None:
    """Probe the real doctor recipe with fake discovery, never real toolchains."""
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("doctor uses Bash")
    recipe = next(
        line.strip().removeprefix("@").replace("$$", "$")
        for line in (ROOT / "Makefile").read_text().splitlines()
        if "uname -s" in line and "command -v clang" in line
    )
    prelude = (
        f'uname() {{ if [[ "$1" == -s ]]; then printf "%s\\n" {system}; '
        f'else printf "%s\\n" {arch}; fi; }}\n'
        'command() { printf "%s\\n" "$2"; [[ "$2" != "$MISSING_TOOL" ]]; }\n'
    )
    result = subprocess.run(
        [bash, "-c", prelude + recipe],
        env=dict(os.environ, MISSING_TOOL=missing or ""),
        text=True,
        capture_output=True,
        check=False,
    )
    reached = (
        expected[: expected.index(missing) + 1] if missing in expected else expected
    )
    assert result.stdout.splitlines() == reached
    assert (result.returncode != 0) == (missing in expected)


@pytest.mark.parametrize("job_name", ["build", "quick-platform-check"])
@pytest.mark.parametrize(
    "arch,triple",
    [
        ("x86_64", "x86_64-unknown-linux-gnu"),
        ("aarch64", "aarch64-unknown-linux-gnu"),
    ],
)
def test_linux_ci_linker_flags_match_cargo_config(
    job_name: str,
    arch: str,
    triple: str,
    tmp_path: Path,
) -> None:
    """Execute only the flag composer with fake uname; pin both CI copies."""
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("flag composition uses Bash")
    config = tomllib.loads((ROOT / ".cargo/config.toml").read_text())
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    compose = next(
        step
        for step in workflow["jobs"][job_name]["steps"]
        if step.get("name") == "Compose RUSTFLAGS"
    )
    environment = tmp_path / "github-env"
    result = subprocess.run(
        [
            bash,
            "-e",
            "-c",
            f'uname() {{ printf "%s\\n" {arch}; }}\n' + compose["run"],
        ],
        env=dict(os.environ, RUNNER_OS="Linux", GITHUB_ENV=str(environment)),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    flags = environment.read_text().strip().removeprefix("RUSTFLAGS=")
    assert shlex.split(flags) == [
        "-D",
        "warnings",
        *config["target"][triple]["rustflags"],
    ]


def test_quick_platform_check_command_and_flags_are_pinned() -> None:
    """Pin the check command and warning flags against silent weakening.

    The spot check is load-bearing, so a platform early-exit (a bare `exit`,
    not only `exit 0`), a package exclusion, a dropped `-D warnings`, or a
    later `RUSTFLAGS` override must fail here. The full matrix owns
    workspace-wide link/codegen coverage; this job must retain its whole-
    workspace type-check and only the explicitly selected targeted test.
    """
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    job = workflow["jobs"]["quick-platform-check"]
    type_step = next(
        step
        for step in job["steps"]
        if step.get("name") == "Type-check the workspace on this platform"
    )
    body = [
        line.strip()
        for line in type_step["run"].splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    # Pin the whole executable body, not just the command line: an added
    # early exit on Windows would otherwise report a green check without ever
    # reaching the cargo invocation.
    assert body == [
        '[[ "$RUSTFLAGS" == *tokio_unstable* ]] || {',
        'echo "::error::RUSTFLAGS must keep --cfg tokio_unstable (see Compose RUSTFLAGS)"',
        "exit 1",
        "}",
        "cargo check --workspace --all-targets --all-features --locked --keep-going",
    ]
    scripts = "\n".join(step.get("run") or "" for step in job["steps"])
    assert "--exclude" not in scripts, (
        "the check must not silently drop workspace packages"
    )
    for job_name in (
        "quick-platform-check",
        "quick-platform-check-macos",
        "quick-smoke-tests",
    ):
        steps = workflow["jobs"][job_name]["steps"]
        compose = next(
            step for step in steps if step.get("name") == "Compose RUSTFLAGS"
        )
        assert "-D warnings" in compose["run"], f"{job_name} must keep warnings denied"
        assert "--cfg tokio_unstable" in compose["run"], (
            f"{job_name} must keep the config's tokio_unstable cfg"
        )
        # Only the compose step may write RUSTFLAGS, and no step may shadow it
        # with an `env:` entry; either would silently replace the composed
        # flags (including `-D warnings`) for that step.
        writers = [
            step.get("name")
            for step in steps
            if "RUSTFLAGS=" in (step.get("run") or "")
        ]
        assert writers == ["Compose RUSTFLAGS"], (
            f"{job_name} has extra RUSTFLAGS writers: {writers}"
        )
        overrides = [
            step.get("name") for step in steps if "RUSTFLAGS" in (step.get("env") or {})
        ]
        assert not overrides, (
            f"{job_name} steps override RUSTFLAGS via env: {overrides}"
        )
    assert "env" not in type_step, (
        "the type-check step must inherit RUSTFLAGS from Compose RUSTFLAGS"
    )
    smoke_step = next(
        step
        for step in workflow["jobs"]["quick-smoke-tests"]["steps"]
        if step.get("name") == "Run the protocol smoke suite"
    )
    assert "env" not in smoke_step, (
        "the smoke step must inherit RUSTFLAGS from Compose RUSTFLAGS"
    )


def _duplicate_yaml_keys(node: object, path: str = "") -> list[str]:
    """Return duplicate mapping keys in a composed YAML node tree.

    ``yaml.safe_load`` keeps the last duplicate silently, so a duplicated job
    key or ``needs`` entry would parse clean and then behave unexpectedly. This
    walks the composed nodes instead of the constructed values.
    """
    duplicates: list[str] = []
    if isinstance(node, yaml.MappingNode):
        seen: set[str] = set()
        for key_node, value_node in node.value:
            key = key_node.value
            if key in seen:
                duplicates.append(f"{path or '<root>'}: {key!r}")
            seen.add(key)
            duplicates.extend(_duplicate_yaml_keys(value_node, f"{path}.{key}"))
    elif isinstance(node, yaml.SequenceNode):
        for index, item in enumerate(node.value):
            duplicates.extend(_duplicate_yaml_keys(item, f"{path}[{index}]"))
    return duplicates


def test_rust_ci_yaml_has_no_duplicate_keys() -> None:
    """A duplicate key must fail the check rather than silently overwrite."""
    composed = yaml.compose(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    assert composed is not None
    duplicates = _duplicate_yaml_keys(composed)
    assert not duplicates, f"duplicate YAML keys: {duplicates}"


@pytest.mark.parametrize(
    ("member", "expected"),
    [
        pytest.param({"if": _GATE_GUARD, "needs": "detect-changes"}, {}, id="guarded"),
        pytest.param(
            {"if": "needs.detect-changes.outputs.run_source == 'true'"},
            {},
            id="narrower-declared-guard",
        ),
        pytest.param(
            {"if": "needs.detect-changes.outputs.undeclared == 'true'"},
            {
                "licenses": (
                    "needs.detect-changes.outputs.undeclared == 'true'",
                    None,
                )
            },
            id="guard-on-an-undeclared-output",
        ),
        pytest.param({}, {}, id="unconditional-dependency-free"),
        pytest.param(
            {"needs": "detect-changes"},
            {},
            id="unconditional-on-the-detector",
        ),
        pytest.param(
            {"needs": "source-check"},
            {"licenses": (None, "source-check")},
            id="unconditional-but-a-dependency-can-skip",
        ),
        pytest.param(
            {"if": "always()"},
            {"licenses": ("always()", None)},
            id="other-condition",
        ),
    ],
)
def test_gate_member_invariant_rejects_a_skippable_member(
    member: dict, expected: dict
) -> None:
    """The invariant is red on the shapes it exists to reject.

    The first two cases pin the guards that are legitimate: `run_rust` for the
    native fanout, `run_source` for a source-only job. The `detect-changes`
    case pins the unconditional members: they carry no `if:` and depend on the
    detector alone, which runs on every event. The `source-check` case pins the
    boundary of that rule -- a member with no `if` but a `needs` on a job that
    skips (a source-only job skips whenever the detector says the change is not
    relevant) skips too, and the gate accepts `skipped`. The
    undeclared-output case pins the other boundary: a guard naming an output
    `detect-changes` does not declare evaluates to empty, so the member is
    skipped forever while the gate accepts `skipped`.
    """
    gate = {"needs": ["detect-changes", "licenses"]}
    jobs = {
        "detect-changes": {"outputs": {"run_rust": "x", "run_source": "y"}},
        "licenses": member,
    }

    assert _gate_member_violations(gate, jobs) == expected


def _bash_executable(platform: str = sys.platform) -> str:
    """Use Git's native Bash on Windows, never the System32 WSL launcher."""
    if platform == "win32":
        git = shutil.which("git")
        if git is not None:
            # Git for Windows exposes git.exe from cmd/, bin/ or mingw64/bin/.
            # Resolve its own Bash first even when System32 precedes Git on PATH.
            for root in (Path(git).parent.parent, Path(git).parent.parent.parent):
                bash = root / "bin" / "bash.exe"
                if bash.is_file():
                    return str(bash)
        raise RuntimeError("Git for Windows Bash is required for workflow probes")
    bash = shutil.which("bash")
    if bash is None:
        raise RuntimeError("Bash is required for workflow probes")
    return bash


@pytest.mark.parametrize("git_directory", ["cmd", "bin", "mingw64/bin"])
def test_workflow_bash_prefers_git_over_the_wsl_launcher(
    tmp_path: Path, monkeypatch, git_directory: str
) -> None:
    git_root = tmp_path / "Git with spaces"
    git = git_root / git_directory / "git.exe"
    bash = git_root / "bin" / "bash.exe"
    git.parent.mkdir(parents=True)
    bash.parent.mkdir(parents=True, exist_ok=True)
    git.touch()
    bash.touch()
    monkeypatch.setattr(
        shutil, "which", lambda name: str(git) if name == "git" else "WSL-bash.exe"
    )
    assert _bash_executable("win32") == str(bash)


def test_workflow_bash_does_not_fall_back_to_wsl(monkeypatch) -> None:
    monkeypatch.setattr(
        shutil, "which", lambda name: None if name == "git" else "WSL-bash.exe"
    )
    with pytest.raises(RuntimeError, match="Git for Windows Bash is required"):
        _bash_executable("win32")


# A step's `run:` decides the step's exit status through its last executed
# command. These forms make that command unable to fail, so the gate's
# `success|skipped` loop accepts the member without the check having done its
# work. The check is deliberately textual and catches the enumerated forms:
# a `|| true` / `|| :` / `|| exit 0` / `; true` / `; exit 0` tail (with or
# without a trailing `;`, trailing redirects, or a trailing pipe / `&&` chain),
# a bare `exit 0`, `true` or `:` last line, `set +e` / `set +o errexit`, and any
# of those with a trailing inline or line-only comment.
#
# It does NOT attempt shell-semantics analysis. Out of its reach, and needing a
# real parse rather than a wider regex: a swallow inside a nested shell string
# (`bash -c 'cmd || true'`), inside a conditional (`if ! cmd; then exit 0; fi`,
# `cmd || { echo skipped; exit 0; }`), or behind a mid-tail redirect
# (`cmd || true 2>/dev/null | tee log`). A trailing pipe or `&&` chain IS
# flagged, which over-approximates: `cmd || true && <gating command>` still
# gates on the trailing command, but the check's own failure is discarded and
# the tail is not a shape this check can resolve.
_SWALLOWED_TAIL = re.compile(
    r"(\|\|\s*(true|:|exit\s+0)|;\s*(true|exit\s+0))"
    r"(\s*(?:\|\s*[^|].*|&&\s*.*))?$"
)
# A trailing redirect does not change which command decides the step's status.
# The target may abut the operator (`2>/dev/null`) or be space-separated
# (`2> /dev/null`); both spellings occur in this repo, and requiring adjacency
# let the spaced form escape the swallow check while this file's comment claimed
# trailing redirects were covered.
_TRAILING_REDIRECT = re.compile(r"(\s+(?:[0-9]*>>?|&>)\s*\S*)+$")
_BARE_EXIT_ZERO = re.compile(r"exit\s+0")
_BARE_TRUE = re.compile(r"(true|:)")
_ERREXIT_OFF = re.compile(r"set\s+(\+e|\+o\s+errexit)")

# A step-level `if:` is accepted only when it FULL-MATCHES one of these
# enumerated safe forms, after normalization. This is an allowlist on the whole
# predicate, not a token list: an unrecognized guard is rejected, so no unnamed
# conjunct can ride in (`success() && env.SKIP_CI == 'true'`) and no negation can
# slip past (`!(success())`). Enumerating what is permitted is complete by
# construction -- gated members carry four step-level `if:`s today, all of them
# the same dependency form, and the workflow has twelve overall -- whereas
# enumerating what is forbidden is a list that is never complete. A new
# legitimate form therefore fails loud, which is the same trade the job-level
# pinning makes. The counts are a snapshot: they move when a step gains a guard,
# and the assertion below is what actually constrains the forms.
_ALLOWED_STEP_GUARDS = (
    re.compile(r"always\(\)"),
    re.compile(r"success\(\)"),
    re.compile(r"cancelled\(\)"),
    re.compile(r"!cancelled\(\)"),
    # The one real dependency form: run unless the step it depends on was
    # skipped. `== 'failure'` / `!= 'success'` are NOT permitted -- they skip on
    # the normal path.
    re.compile(r"!cancelled\(\) && steps\.[A-Za-z0-9_.-]+\.outcome != 'skipped'"),
)

# The same list in readable form, so a maintainer who trips the guard can fix it
# without reading the regexes above.
_ALLOWED_STEP_GUARD_FORMS = (
    "always()",
    "success()",
    "cancelled()",
    "!cancelled()",
    "!cancelled() && steps.<id>.outcome != 'skipped'",
)


def _normalize_guard(guard: str) -> str:
    """Collapse whitespace and unwrap an optional ``${{ ... }}``.

    ``if: always()`` and ``if: ${{ always() }}`` are the same predicate to
    GitHub, so both spellings must reach the allowlist identically.
    """
    normalized = " ".join(guard.split())
    if normalized.startswith("${{") and normalized.endswith("}}"):
        normalized = normalized[3:-2]
    return " ".join(normalized.split())


def _strip_inline_comment(line: str) -> str:
    """Drop a trailing ``# ...`` comment, ignoring ``#`` inside quotes."""
    quote: str | None = None
    for index, char in enumerate(line):
        if quote is not None:
            if char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char == "#" and (index == 0 or line[index - 1].isspace()):
            return line[:index]
    return line


def _swallowed_exit(run: str) -> bool:
    """True when a step's ``run:`` cannot fail at its end."""
    lines = [_strip_inline_comment(line).rstrip() for line in run.splitlines()]
    # A trailing blank line does not decide the step's status, so the real tail
    # is the last line that is code.
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return False
    tail = _TRAILING_REDIRECT.sub("", lines[-1].rstrip().rstrip(";").rstrip()).rstrip()
    if (
        _SWALLOWED_TAIL.search(tail)
        or _BARE_EXIT_ZERO.fullmatch(tail)
        or _BARE_TRUE.fullmatch(tail)
    ):
        return True
    return any(
        _ERREXIT_OFF.fullmatch(line.strip().rstrip(";").rstrip()) for line in lines
    )


def _guard_is_allowed(guard: object) -> bool:
    """True when a step-level ``if:`` full-matches an enumerated safe form.

    A non-string guard (a bare ``false``, ``0``, an empty or missing value) is
    never one of the enumerated forms, so it is rejected rather than described
    as "a constant".
    """
    if not isinstance(guard, str):
        return False
    return any(
        pattern.fullmatch(_normalize_guard(guard)) for pattern in _ALLOWED_STEP_GUARDS
    )


# Disk reclamation is hosted-image setup, not required build/test work. Keep
# its exception narrower than a step name: both the predicate and complete
# cleanup recipe must match, so a renamed Cargo step cannot borrow this guard.
_HOSTED_DISK_RECLAIM_RUNS = {
    "image": r"""df -h /
sudo rm -rf /usr/local/lib/android /usr/share/dotnet /opt/ghc \
  /usr/local/.ghcup /usr/share/swift /usr/local/share/powershell \
  /opt/microsoft /opt/az /usr/lib/jvm
sudo docker image prune --all --force || true
df -h /""",
    "system": r"""df -h /
sudo rm -rf /usr/local/lib/android /usr/share/dotnet /opt/ghc \
  /usr/local/.ghcup /opt/hostedtoolcache/CodeQL /usr/share/swift \
  /usr/local/share/powershell /opt/microsoft /opt/az /usr/lib/jvm
sudo apt-get -y clean
sudo docker system prune -af || true
df -h /""",
}


def _hosted_disk_reclaim_is_allowed(job: str, step: dict) -> bool:
    matrix_jobs = {"build", "quick-platform-check"}
    image_jobs = matrix_jobs | {"generated-docs", "quick-smoke-tests"}
    system_jobs = {
        "test-workspace",
        "test-cli-lib",
        "test-timing-serial",
        "windows-target-check",
    }
    if job not in image_jobs | system_jobs:
        return False
    expected_guard = "runner.environment == 'github-hosted'"
    if job in matrix_jobs | {"generated-docs"}:
        expected_guard = "runner.os == 'Linux' && " + expected_guard
    return (
        step.get("name") == "Reclaim Linux runner disk space"
        and isinstance(step.get("if"), str)
        and _normalize_guard(step["if"]) == expected_guard
        and step.get("run", "").strip()
        == _HOSTED_DISK_RECLAIM_RUNS["image" if job in image_jobs else "system"]
    )


def _neuter_offenders(workflow: dict, gate_name: str) -> list[str]:
    """Steps of a gate's members that can be skipped, tolerated, or never fail.

    Shared by the full and fast aggregates: both classify a member's job-level
    result, so both are defeated by the same step-level escapes.
    """
    gate = workflow["jobs"][gate_name]
    members = [name for name in gate["needs"] if name != "detect-changes"]
    assert members, f"{gate_name} has no gated members besides detect-changes"
    offenders: list[str] = []
    for name in members:
        for index, step in enumerate(workflow["jobs"][name]["steps"]):
            label = f"{name}: {step.get('name', f'step {index}')!r}"
            if step.get("continue-on-error"):
                offenders.append(f"{label} sets continue-on-error")
            # Matrix/platform-specific setup is intentionally conditional. Pin
            # each whole predicate by step name; never generally permit
            # matrix/env conditions, which could silently skip a required
            # build or check.
            matrix_guards = {
                "Install Linux linker toolchain": "runner.os == 'Linux'",
                "Limit parallel rustc jobs on memory-constrained arm64": "matrix.name == 'linux-arm64'",
                "Install the macOS command-authority target": "runner.os == 'macOS'",
                "Set up Python for Windows exact-test selection": "startsWith(matrix.name, 'windows-')",
            }
            matrix_setup = isinstance(step.get("if"), str) and _normalize_guard(
                step["if"]
            ) == matrix_guards.get(step.get("name"))
            # A smoke suite guard is safe only on its named hard matrix job,
            # with both exact legs present and no include/exclude overrides.
            # Never extend the general guard allowlist to arbitrary matrix work.
            smoke_guards = {
                "Run the protocol smoke suite": "matrix.suite == 'native-cli'",
                "Run the metric catalog fingerprint guard": "matrix.suite == 'native-cli'",
                "Run the CLI surface goldens": "matrix.suite == 'native-cli'",
                "Test concrete offline-value seams": "matrix.suite == 'workloads'",
                "Test native execute-v2 offline values": "matrix.suite == 'native-cli'",
                "Check the generated Config v2 schema": "matrix.suite == 'native-cli'",
            }
            smoke_suite = (
                name == "quick-smoke-tests"
                and workflow["jobs"][name].get("strategy")
                == {
                    "fail-fast": False,
                    "matrix": {"suite": ["native-cli", "workloads"]},
                }
                and isinstance(step.get("if"), str)
                and _normalize_guard(step["if"]) == smoke_guards.get(step.get("name"))
            )
            # Telemetry is Windows-only, but this exception must never apply to
            # executable build/check work or a different action.
            timing_upload = (
                name == "build"
                and step.get("name") == "Upload cargo build timings (Windows)"
                and step.get("uses") == "actions/upload-artifact@v4"
                and "run" not in step
                and isinstance(step.get("if"), str)
                and _normalize_guard(step["if"])
                == "!cancelled() && runner.os == 'Windows'"
            )
            if "if" in step and not (
                _guard_is_allowed(step["if"])
                or matrix_setup
                or _hosted_disk_reclaim_is_allowed(name, step)
                or smoke_suite
                or timing_upload
            ):
                offenders.append(
                    f"{label} has an unrecognized if: {step['if']!r} "
                    f"(accepted forms: {_ALLOWED_STEP_GUARD_FORMS})"
                )
            if _swallowed_exit(step.get("run") or ""):
                offenders.append(f"{label} cannot fail at the end of its run")
    return offenders


def test_rust_ci_gate_member_steps_cannot_neuter_themselves() -> None:
    """A gated member's work lives in its steps; a step must not be skipped or tolerated.

    The sibling test pins the job-level `if:` and `needs`, but the enforcement
    is a step. A step that is skipped (`if: false`), tolerated
    (`continue-on-error: true`) or whose `run:` cannot fail at its end
    (`... || true`, a bare `exit 0`, `set +e`) leaves the job reporting
    `success` while the check never did its work -- the same consequence as a
    neutered job-level `if:`, via a different entry point, and the gate's
    `success|skipped` classification accepts it.

    A step-level `if` is rejected unless it FULL-MATCHES an enumerated safe form
    (see `_ALLOWED_STEP_GUARD_FORMS`). Enumerating what is permitted is complete by
    construction, so an unnamed conjunct cannot ride in on an allowed token
    (`success() && env.SKIP_CI == 'true'`) and a negation cannot slip past
    (`!(success())`). A new legitimate form fails loud.

    A `run:` whose final executed command cannot fail is rejected for the same
    reason. A mid-script `|| true` on a best-effort command (the disk reclaim in
    `windows-target-check`) is fine and stays green; what is not fine is the
    step's exit status being decided by a command that cannot fail. The check is
    textual and its reach is bounded by `_SWALLOWED_TAIL`'s comment.
    """
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    offenders = _neuter_offenders(workflow, "rust-ci-gate")
    assert not offenders, (
        "a gated member's step can be skipped or tolerated while the job still "
        f"reports success: {offenders}"
    )


def test_rust_fast_gate_member_steps_cannot_neuter_themselves() -> None:
    """The enforced fast gate's members carry the same step-level invariant.

    The fast aggregate selects members by measured wall time, but a member that
    can be skipped or tolerated still reports `success` and the fast gate
    accepts it. This applies the full gate's step-level escape detector to every
    fast member, including the macOS and five-platform quick-check legs added
    to the fast set.
    """
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    offenders = _neuter_offenders(workflow, _FAST_GATE_JOB)
    assert not offenders, (
        "a fast gate member's step can be skipped or tolerated while the job "
        f"still reports success: {offenders}"
    )


@pytest.mark.parametrize(
    "job",
    [
        "build",
        "quick-platform-check",
        "generated-docs",
        "quick-smoke-tests",
        "test-workspace",
        "test-cli-lib",
        "test-timing-serial",
        "windows-target-check",
    ],
)
def test_hosted_disk_reclaim_exception_accepts_only_the_cleanup_recipe(
    job: str,
) -> None:
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    step = next(
        step
        for step in workflow["jobs"][job]["steps"]
        if step.get("name") == "Reclaim Linux runner disk space"
    )
    assert _hosted_disk_reclaim_is_allowed(job, step)


@pytest.mark.parametrize(
    "change", ["guard", "name", "cargo-run", "append-run", "other-job", "tolerated"]
)
def test_hosted_disk_reclaim_exception_cannot_hide_required_work(change: str) -> None:
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    step = next(
        step
        for step in workflow["jobs"]["quick-smoke-tests"]["steps"]
        if step.get("name") == "Reclaim Linux runner disk space"
    )
    if change == "guard":
        step["if"] += " && env.SKIP_CI != 'true'"
    elif change == "name":
        step["name"] = "Required build work"
    elif change == "cargo-run":
        step["run"] = "cargo build --workspace"
    elif change == "append-run":
        step["run"] += "cargo test --workspace\n"
    elif change == "other-job":
        workflow["jobs"]["fmt"]["steps"].append(step)
    else:
        step["continue-on-error"] = True
    offenders = _neuter_offenders(workflow, _FAST_GATE_JOB)
    assert any(repr(step["name"]) in offender for offender in offenders)


@pytest.mark.parametrize(
    "change",
    ["guard", "step", "missing-leg", "exclude-leg", "tolerated", "other-job"],
)
def test_quick_smoke_matrix_guard_cannot_hide_required_work(change: str) -> None:
    """Only the pinned smoke assignment may bypass the general guard allowlist."""
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    job = workflow["jobs"]["quick-smoke-tests"]
    step = next(
        step
        for step in job["steps"]
        if step.get("name") == "Test concrete offline-value seams"
    )
    if change == "guard":
        step["if"] += " && env.SKIP_CI != 'true'"
    elif change == "step":
        step["name"] = "Other required work"
    elif change == "missing-leg":
        job["strategy"]["matrix"]["suite"].remove("workloads")
    elif change == "exclude-leg":
        job["strategy"]["matrix"]["exclude"] = [{"suite": "workloads"}]
    elif change == "tolerated":
        step["continue-on-error"] = True
    else:
        workflow["jobs"]["fmt"]["steps"].append(step)
    offenders = _neuter_offenders(workflow, _FAST_GATE_JOB)
    assert any(repr(step["name"]) in offender for offender in offenders)


@pytest.mark.parametrize(
    "change",
    [
        {
            "if": "${{ !cancelled() && runner.os == 'Windows' && env.SKIP_CI != 'true' }}"
        },
        {"name": "Build workspace"},
        {"uses": "some/other-action@v4"},
        {"run": "cargo build --workspace"},
    ],
)
def test_windows_timing_upload_guard_cannot_hide_required_work(
    monkeypatch, change
) -> None:
    """The Windows telemetry exception must not admit skipped build/check work."""
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    upload = next(
        step
        for step in workflow["jobs"]["build"]["steps"]
        if step.get("name") == "Upload cargo build timings (Windows)"
    )
    upload.update(change)
    monkeypatch.setattr(yaml, "safe_load", lambda _: workflow)
    with pytest.raises(AssertionError, match="unrecognized if"):
        test_rust_ci_gate_member_steps_cannot_neuter_themselves()


@pytest.mark.parametrize(
    "guard",
    [
        "${{ always() }}",
        "${{ success() }}",
        "${{ cancelled() }}",
        "${{ !cancelled() }}",
        "${{ !cancelled() && steps.crate-layout.outcome != 'skipped' }}",
        # Whitespace is normalized before the match.
        "${{   !cancelled()   &&   steps.x.outcome != 'skipped'   }}",
        # `if: always()` and `if: ${{ always() }}` are the same predicate.
        "always()",
        "success()",
        "!cancelled()",
        "!cancelled() && steps.x.outcome != 'skipped'",
    ],
)
def test_guard_allowlist_accepts_the_enumerated_safe_forms(guard: str) -> None:
    """Every accepted step-level `if:` is one of the enumerated forms."""
    assert _guard_is_allowed(guard)


@pytest.mark.parametrize(
    "guard",
    [
        # An unnamed conjunct rides in on an allowed token.
        "${{ success() && runner.os == 'Linux' }}",
        "${{ always() && runner.os == 'Linux' }}",
        "${{ success() && github.event_name == 'push' }}",
        "${{ success() && env.SKIP_CI == 'true' }}",
        "${{ success() && vars.SKIP_LINT == 'yes' }}",
        # Negation, including the parenthesized spelling.
        "${{ !success() }}",
        "${{ !always() }}",
        "${{ !(success()) }}",
        # Dependency guards that skip on the normal path.
        "${{ steps.x.outcome == 'failure' }}",
        "${{ steps.x.outcome != 'success' }}",
        # Constants, empty values and non-strings.
        "false",
        "",
        None,
        False,
    ],
)
def test_guard_allowlist_rejects_everything_else(guard: object) -> None:
    """An unrecognized step-level `if:` fails loud rather than being waved through."""
    assert not _guard_is_allowed(guard)


@pytest.mark.parametrize(
    "run",
    [
        "cargo fmt --all -- --check || true",
        "cargo fmt --all -- --check || :",
        "cargo fmt --all -- --check || exit 0",
        "cargo fmt --all -- --check; true",
        "cargo fmt --all -- --check; exit 0",
        "cargo fmt --all -- --check || true;",
        "cargo fmt --all -- --check || true  # known flaky",
        "cargo fmt --all -- --check || true\n# done",
        "cargo fmt --all -- --check || true 2>/dev/null",
        # A redirect target may be space-separated. Both spellings occur in this
        # repo, and pinning only the abutting form let a future editor "simplify"
        # the regex back to `\S*` and silently reopen the escape -- which is
        # exactly what a mutation of this regex showed.
        "cargo fmt --all -- --check || true 2> /dev/null",
        "cargo fmt --all -- --check || true > /dev/null",
        "cargo fmt --all -- --check || true >> /tmp/x",
        "cargo fmt --all -- --check || true &> /dev/null",
        "cargo fmt --all -- --check || true | tee /tmp/log",
        "cargo fmt --all -- --check || true && echo done",
        "cargo fmt --all -- --check\nexit 0",
        "cargo fmt --all -- --check\ntrue",
        "cargo fmt --all -- --check\n:",
        "set +e\ncargo fmt --all -- --check",
        "set +o errexit\ncargo fmt --all -- --check",
        "set +e;\ncargo fmt --all -- --check",
        "set +e  # don't fail\ncargo fmt --all -- --check",
    ],
)
def test_swallow_detector_flags_every_enumerated_form(run: str) -> None:
    """Every enumerated shape that makes a step unable to fail is flagged."""
    assert _swallowed_exit(run)


def test_allowed_guard_forms_matches_the_enforced_allowlist() -> None:
    """The readable list and the enforced list must not drift apart.

    `_ALLOWED_STEP_GUARD_FORMS` exists only to make the failure message
    self-service, so nothing else exercises it -- a drift between the two would
    ship silently and mislead whoever trips the guard. Pin both directions:
    same length, and every readable form is accepted by the enforced allowlist.
    """
    assert len(_ALLOWED_STEP_GUARD_FORMS) == len(_ALLOWED_STEP_GUARDS)
    for form in _ALLOWED_STEP_GUARD_FORMS:
        # The one dependency form is written with a placeholder for readability.
        concrete = form.replace("<id>", "crate-layout")
        assert _guard_is_allowed(concrete), f"{form!r} is documented but rejected"


@pytest.mark.parametrize(
    "run",
    [
        "cargo fmt --all -- --check",
        "set -euo pipefail\ncargo fmt --all -- --check",
        "set -eo pipefail\ncargo fmt --all -- --check",
        "sudo docker system prune -af || true\ndf -h /",
        "cargo fmt --all -- --check || false",
        "cargo fmt --all -- --check || true || false",
        "cargo fmt --all -- --check && true",
        "exit 1",
        "exit $?",
        'echo "# not a comment"',
        "echo done # trailing\ncargo fmt --all -- --check",
        # Disclosed gap: needs a shell parse, not a wider regex.
        "bash -c 'cargo fmt --all -- --check || true'",
    ],
)
def test_swallow_detector_leaves_non_swallows_alone(run: str) -> None:
    """A shape that can still fail is not flagged."""
    assert not _swallowed_exit(run)


def test_quick_platform_check_macos_is_the_fifth_leg() -> None:
    """The macOS spot check runs the same type-check as the matrix legs."""
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    jobs = workflow["jobs"]
    job = jobs["quick-platform-check-macos"]
    assert job["name"] == "cargo check + targeted tests (macos-arm64, quick)"
    assert job["timeout-minutes"] == 60
    assert not job.get("continue-on-error", False)
    assert "quick-platform-check-macos" in jobs[_FAST_GATE_JOB]["needs"]

    def type_check(name: str) -> str:
        return next(
            step["run"]
            for step in jobs[name]["steps"]
            if step.get("name") == "Type-check the workspace on this platform"
        )

    assert type_check("quick-platform-check-macos") == type_check(
        "quick-platform-check"
    )
    target = next(
        step
        for step in job["steps"]
        if step.get("name") == "Install the macOS command-authority target"
    )
    assert target["run"] == "rustup target add aarch64-unknown-linux-musl"
    assert "if" not in target
    for step in job["steps"]:
        assert "if" not in step, f"{step.get('name')} must not skip itself"
        assert not step.get("continue-on-error", False), step.get("name")


def test_macos_image_host_checks_select_existing_integration_cases() -> None:
    """Keep the moved pool admission cases non-vacuous on the macOS runner."""
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    step = next(
        step
        for step in workflow["jobs"]["macos-eval-host"]["steps"]
        if step.get("name") == "Run the eval host-primitive tests"
    )
    # Other steps in this block also name the runs package now, so select the
    # two commands this test inspects by what they run rather than by how many
    # lines happen to mention the package.
    commands = [
        shlex.split(line)
        for line in step["run"].replace("\\\n", " ").splitlines()
        if ("emulation" in line or "runs_integration::pool" in line)
        and ("cargo_test_suites.py" in line or line.rstrip().endswith("emulation"))
    ]
    assert len(commands) == 2
    units, argv = commands
    assert units == [
        "cargo",
        "test",
        "--locked",
        "-p",
        "aiperf-eval",
        "--lib",
        "--",
        "emulation",
    ]
    for path, function in [
        (
            "images/ledger.rs",
            "emulation_is_recorded_only_when_the_daemon_emulates_the_image",
        ),
        ("images.rs", "exec_format_errors_under_emulation_name_the_missing_emulation"),
    ]:
        source = (ROOT / "crates/eval/src/runs/trial" / path).read_text()
        assert re.search(rf"\bfn {function}\(", source), function
    assert argv[:2] == ["python3", "tools/cargo_test_suites.py"]
    assert argv[argv.index("--features") + 1] == "test-util"
    assert argv[argv.index("--test") + 1] == "integration"
    assert "--lib" not in argv
    suites = [argv[index + 1] for index, value in enumerate(argv) if value == "--suite"]
    assert suites == [
        "runs_integration::pool::a_migrated_image_store_refuses_unrecorded_emulation_and_reprepares",
        "runs_integration::pool::arm64_daemon_builds_amd64_pinned_images_under_recorded_emulation",
        "runs_integration::pool::image_emulation_labels_every_platform_the_daemon_does_not_share",
        "runs_integration::pool::disk_and_arch_refuse_before_first_task_build",
    ]
    source = (ROOT / "crates/eval/tests/runs/integration/trial/pool.rs").read_text()
    for suite in suites:
        *_, function = suite.split("::")
        assert re.search(rf"\bfn {function}\(", source), suite


def test_macos_results_checks_compile_benches_without_executing_them() -> None:
    """Custom calibration mains must not run in the host correctness tier."""
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    step = next(
        step
        for step in workflow["jobs"]["macos-eval-host"]["steps"]
        if step.get("name") == "Run the eval host-primitive tests"
    )
    commands = [
        shlex.split(line)
        for line in step["run"].splitlines()
        if line.strip().startswith("cargo ") and "-p aiperf-results" in line
    ]
    assert commands == [
        [
            "cargo",
            "check",
            "--locked",
            "-p",
            "aiperf-results",
            "--all-targets",
            "--all-features",
        ],
        [
            "cargo",
            "test",
            "--locked",
            "-p",
            "aiperf-results",
            "--lib",
            "--tests",
            "--all-features",
            "--no-fail-fast",
        ],
    ]


def test_macos_source_host_check_keeps_units_and_moved_root_walk() -> None:
    """The root custody check needs its owning feature integration harness."""
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    step = next(
        step
        for step in workflow["jobs"]["macos-eval-host"]["steps"]
        if step.get("name") == "Run the eval host-primitive tests"
    )
    commands = [
        shlex.split(line)
        for line in step["run"].replace("\\\n", " ").splitlines()
        if ("source_tree" in line or "source_integration::cache_custody" in line)
        and ("cargo_test_suites.py" in line or line.rstrip().endswith("source_tree"))
    ]
    assert len(commands) == 2
    units, root_walk = commands
    assert units[units.index("--") + 1 :] == ["pinned_dir", "source_tree"]
    assert "--lib" in units
    assert root_walk[:2] == ["python3", "tools/cargo_test_suites.py"]
    assert root_walk[root_walk.index("--features") + 1] == "test-util"
    assert root_walk[root_walk.index("--test") + 1] == "integration"
    assert "--lib" not in root_walk
    suite = root_walk[root_walk.index("--suite") + 1]
    assert suite == (
        "source_integration::cache_custody::root_walk_refuses_symlinked_ancestors_and_keeps_the_leaf_owner_private"
    )
    source = (
        ROOT / "crates/eval/tests/source/integration/cache_custody.rs"
    ).read_text()
    assert re.search(rf"\bfn {suite.split('::')[-1]}\(", source)


@pytest.mark.parametrize("timing_os", ["Linux", "Darwin", "Windows_NT"])
def test_core_clock_serial_tier_selects_exact_host_boundary_cases(
    toolbox, timing_os: str
) -> None:
    """Keep real-clock bounds executed serially with their feature-owned probes."""
    result, commands = toolbox(
        "test-core-clock-serial",
        "FEATURES=streaming",
        "ALL_FEATURES=1",
        f"RUNTIME_TIMING_OS={timing_os}",
    )
    assert result.returncode == 0, result.stderr
    assert len(commands) == 1
    command = commands[0]
    suites = [
        command[index + 1] for index, value in enumerate(command) if value == "--suite"
    ]
    expected = [
        "clock_integration::real_clock::sleep_ns_waits_at_least_requested",
        "clock_integration::real_clock::sleep_ns_zero_returns_fast",
        "clock_integration::real_clock::clocks_from_one_anchor_share_a_timeline",
    ]
    if timing_os == "Linux":
        expected.extend(
            [
                "clock_integration::real_clock::real_clock_reused_positive_waits_preserve_monotonic_lower_bound",
                "clock_integration::real_clock::sleep_until_wakes_at_or_after_its_absolute_deadline",
                "clock_integration::real_clock::absolute_timerfd_arm_pins_the_deadline_across_arm_latency",
            ]
        )
    assert suites == expected
    assert ("SKIP pooled timerfd lower bound:" in result.stdout) is (
        timing_os != "Linux"
    )
    source = (ROOT / "crates/core/tests/clock/integration/real_clock.rs").read_text()
    assert re.search(
        r"\basync fn real_clock_reused_positive_waits_preserve_monotonic_lower_bound\(",
        source,
    )
    assert re.search(
        r"\basync fn sleep_until_wakes_at_or_after_its_absolute_deadline\(", source
    )
    assert re.search(
        r"\basync fn absolute_timerfd_arm_pins_the_deadline_across_arm_latency\(",
        source,
    )
    assert command[command.index("--test-threads") + 1] == "1"
    assert command[command.index("--features") + 1] == "test-util"
    assert "--all-features" not in command


def test_workspace_ci_covers_all_features_without_skips(toolbox) -> None:
    """The no-CLI workspace lane runs every test under all features, skipping none."""
    result, commands = toolbox("test-rust-workspace-no-cli")
    assert result.returncode == 0, result.stderr
    assert commands == [
        [
            "test",
            "--workspace",
            "--exclude",
            "aiperf",
            "--no-fail-fast",
            "--locked",
            "--all-features",
            "--",
        ]
    ]


@pytest.mark.parametrize("skip_quiet,expected_count", [("0", 14), ("1", 13)])
def test_serial_timing_runs_real_exact_cases_in_isolated_invocations(
    toolbox, skip_quiet: str, expected_count: int
) -> None:
    """Select existing timing cases individually and disclose explicit skips."""
    result, commands = toolbox(
        "test-e2e-rust-timing-serial", f"TIMING_SERIAL_SKIP_QUIET_HOST={skip_quiet}"
    )
    assert result.returncode == 0, result.stderr
    assert len(commands) == expected_count * 3
    normal_probes = commands[0::3]
    ignored_probes = commands[1::3]
    executions = commands[2::3]
    for normal, ignored, execution in zip(
        normal_probes, ignored_probes, executions, strict=True
    ):
        assert "--list" in normal and "--ignored" not in normal
        assert "--list" in ignored and "--ignored" in ignored
        assert "--list" not in execution and "--ignored" not in execution
        case = execution[execution.index("--exact") + 1]
        assert normal[normal.index("--exact") + 1] == case
        assert ignored[ignored.index("--exact") + 1] == case
    assert result.stdout.count("SKIP quiet-host-only") == 14 - expected_count
    quiet_cases = {
        "e2e::test_tuned_raw_timing::tuned_distributed_multi_turn_raw_timing",
    }
    selected = {argv[argv.index("--exact") + 1] for argv in executions}
    assert len(selected) == expected_count
    assert (
        "e2e::test_tuned_raw_timing::tuned_distributed_raw_timing_survives_merge"
        in selected
    )
    skipped = {
        line.removeprefix("SKIP quiet-host-only ")
        for line in result.stdout.splitlines()
        if line.startswith("SKIP quiet-host-only ")
    }
    if skip_quiet == "1":
        assert selected.isdisjoint(quiet_cases)
        assert skipped == quiet_cases
    else:
        assert quiet_cases <= selected
        assert not skipped
    for argv in executions:
        assert "--test-threads=1" in argv
        case = argv[argv.index("--exact") + 1]
        prefix, module, function = case.split("::")
        assert prefix == "e2e"
        source = (ROOT / f"crates/aiperf/tests/e2e/{module}.rs").read_text()
        assert re.search(rf"\bfn {function}\(", source), case


def test_nightly_build_legs_receive_the_owned_proof_namespace(toolbox) -> None:
    """Override the target for both producers while leaving the gates build-free."""
    result, commands = toolbox(
        "test-cli-suites-nightly",
        "RUST_PROOF_TARGET=custom proof",
        "CARGO_TARGET_DIR=ordinary target",
        record_env=True,
    )
    assert result.returncode == 0, result.stderr
    environments = [
        orjson.loads(line.removeprefix("ENV_RECORD "))
        for line in result.stdout.splitlines()
        if line.startswith("ENV_RECORD ")
    ]
    assert len(commands) == 4
    assert environments == [
        "custom proof",
        "ordinary target",
        "custom proof",
        "ordinary target",
    ]


@pytest.mark.parametrize("fail_gate", [False, True])
def test_nightly_runs_both_passes_at_ci_artifact_paths(
    toolbox, fail_gate: bool
) -> None:
    """Keep both reports and failure status even when the first gate fails."""
    result, commands = toolbox(
        "test-cli-suites-nightly",
        "CLI_SUITES_RESULTS=custom/nightly",
        fail_token="gate" if fail_gate else None,
    )
    assert (result.returncode != 0) is fail_gate
    assert len(commands) == 4
    assert [command[1] for command in commands] == ["run", "gate", "run", "gate"]
    for command, expected in zip(
        commands,
        [
            "custom/nightly",
            "custom/nightly",
            "custom/nightly-fixture",
            "custom/nightly-fixture",
        ],
        strict=True,
    ):
        assert command[command.index("--results-dir") + 1] == expected
    assert commands[0][commands[0].index("--profile") + 1] == "debug"
    assert commands[2][commands[2].index("--profile") + 1] == "release"
    assert "full,declaration-retention-fixture" in commands[2]
    assert commands[2][commands[2].index("--only") + 1] == "declaration_retention"
    assert "--allow-incomplete" in commands[3]
    assert "--manifest" not in commands[3]


def test_major_release_gate_reruns_the_fixture_under_fat_lto(toolbox) -> None:
    """Only the major-release gate builds the declaration fixture with fat LTO."""
    result, commands = toolbox(
        "test-cli-suites-major-release", "CLI_SUITES_RESULTS=custom/nightly"
    )
    assert result.returncode == 0, result.stderr
    assert [command[1] for command in commands] == ["run", "gate"]
    run, gate = commands
    assert run[run.index("--profile") + 1] == "release_fat_lto"
    assert "full,declaration-retention-fixture" in run
    assert run[run.index("--only") + 1] == "declaration_retention"
    assert run[run.index("--results-dir") + 1] == "custom/nightly-major-release"
    assert "--allow-incomplete" in gate
    assert "--manifest" not in gate


@pytest.mark.parametrize(
    "target,expected_count",
    [
        ("test-e2e-rust-eval-docker", 10),
        ("test-e2e-rust-eval-replay-docker", 11),
        ("test-e2e-rust-harbor-docker", 32),
    ],
)
def test_docker_ci_selects_only_existing_exact_acceptance_cases(
    toolbox, target: str, expected_count: int
) -> None:
    """Do not select fixture regeneration or private/manual tests by module substring."""
    result, commands = toolbox(target, list_docker_cases=True)
    assert result.returncode == 0, result.stderr
    assert len(commands) == 2
    listed, argv = commands
    assert "--list" in listed and "--ignored" in listed
    assert "--exact" not in listed
    assert "--ignored" in argv and "--exact" in argv
    cases = [argument for argument in argv if argument.startswith("e2e::")]
    assert len(cases) == len(set(cases)) == expected_count
    for case in cases:
        _, module, function = case.split("::")
        assert "regenerate" not in function and "pinned_fifty" not in function
        source = (ROOT / f"crates/aiperf/tests/e2e/{module}.rs").read_text()
        match = re.search(rf"\b(?:async\s+)?fn {function}\(", source)
        assert match, case
        attributes = source[: match.start()].rsplit("\n\n", 1)[-1]
        assert "#[ignore" in attributes, case


@pytest.mark.parametrize(
    "target",
    [
        "test-e2e-rust-eval-docker",
        "test-e2e-rust-eval-replay-docker",
        "test-e2e-rust-harbor-docker",
    ],
)
def test_docker_ci_refuses_cases_missing_from_the_ignored_listing(
    toolbox, target: str
) -> None:
    result, commands = toolbox(target)
    assert result.returncode != 0
    assert "Expected exactly one ignored Docker case" in result.stderr
    assert len(commands) == 1
    assert "--list" in commands[0]


@pytest.mark.parametrize(
    "target,variable",
    [
        ("test-e2e-rust-eval-docker", "eval_docker_cases"),
        ("test-e2e-rust-eval-replay-docker", "replay_docker_cases"),
        ("test-e2e-rust-harbor-docker", "harbor_docker_cases"),
    ],
)
def test_docker_ci_rejects_an_empty_allowlist(
    toolbox, target: str, variable: str
) -> None:
    """An empty --exact list must not expand back into all ignored tests."""
    result, commands = toolbox(target, f"{variable}=")
    assert result.returncode != 0
    assert "nonempty exact-case allowlist" in result.stderr
    assert not commands


def _workflow_mappings(value: object) -> Iterator[dict]:
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _workflow_mappings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _workflow_mappings(child)


def _assert_ci_script_paths(script: str, workflow: Path) -> None:
    for line in script.splitlines():
        if line.lstrip().startswith("#"):
            continue
        assert not re.search(r"\buv\s+run\s+--no-sync\S", line), (workflow.name, line)
        for command in re.finditer(
            r"\b(?:python(?:\d+(?:\.\d+)*)?|bash|sh)\s+(?:-[a-zA-Z]+\s+)*[\"']?((?:rust/)?tools/[a-zA-Z0-9_./-]+\.(?:py|sh))",
            line,
        ):
            # A `rust/`-prefixed script runs from the repository root; a bare
            # one from a job whose working directory is the native tree.
            base = REPOSITORY_ROOT if command[1].startswith("rust/") else ROOT
            assert (base / command[1]).is_file(), (workflow.name, command[1])
        if re.search(r"\bpytest\b", line):
            for suite in re.findall(
                r"(?<![a-zA-Z0-9_./-])(?:\./)?(tests/[a-zA-Z0-9_./-]+)", line
            ):
                assert (ROOT / suite).exists(), (workflow.name, suite)


def _assert_workflow_entrypoints(value: dict, targets: set[str], path: Path) -> None:
    if "make_target" in value:
        # Matrix-driven commands use make "${MAKE_TARGET}".
        assert value["make_target"] in targets, path.name
    if "uses" in value and value["uses"].startswith("./"):
        # Local actions resolve from the repository root, not the job's cwd.
        action = REPOSITORY_ROOT / value["uses"]
        assert action.is_file() or any(
            (action / name).is_file() for name in ("action.yml", "action.yaml")
        ), (path.name, action)
    script = value.get("run", "")
    if not isinstance(script, str):
        return
    _assert_ci_script_paths(script, path)
    for line in script.splitlines():
        if line.lstrip().startswith("#"):
            continue
        for command in re.finditer(
            r"(?:^|[;&|\s])make\s+(?:-C\s+rust\s+)?([a-zA-Z][a-zA-Z0-9_-]*)", line
        ):
            assert command[1] in targets, (path.name, command[1])


def test_workflow_guard_accepts_generated_pytest_executable_path() -> None:
    """A virtualenv name ending in tests is not a repository test-suite path."""
    _assert_workflow_entrypoints(
        {"run": ".venv-wheel-tests/bin/pytest tests/unit"}, set(), Path("workflow.yml")
    )


def test_workflow_guard_accepts_defaults_run_mapping() -> None:
    """Workflow defaults.run is configuration, not an executable shell step."""
    _assert_workflow_entrypoints(
        {"run": {"working-directory": "apps/architecture-atlas"}},
        set(),
        Path("workflow.yml"),
    )


@pytest.mark.parametrize(
    "mapping",
    [
        {"make_target": "missing-target"},
        {"run": "echo ready; make missing-target"},
        {"uses": "./.github/actions/missing-action"},
        {"run": "python3 tools/missing_ci_script.py"},
        {"run": "uv run --no-sync pytest tests/missing_ci_suite"},
        {"run": "uv run --no-syncpytest tests/unit"},
    ],
)
def test_workflow_guard_rejects_missing_dependencies(mapping: dict) -> None:
    """Reject missing matrix goals, chained commands, actions and direct scripts."""
    with pytest.raises(AssertionError):
        _assert_workflow_entrypoints(mapping, set(), Path("workflow.yml"))


def test_ci_workflow_entrypoints_exist() -> None:
    """Validate literal and matrix make goals plus local action paths.

    Only the native workflows (``rust-*``) drive this Makefile; other workflows
    in the repository belong to other products.
    """
    makefile = (ROOT / "Makefile").read_text()
    targets = set(re.findall(r"^([a-zA-Z0-9_-]+):", makefile, re.MULTILINE))
    for path in (REPOSITORY_ROOT / ".github/workflows").iterdir():
        if path.suffix in {".yaml", ".yml"} and path.name.startswith("rust-"):
            for value in _workflow_mappings(yaml.safe_load(path.read_text())):
                _assert_workflow_entrypoints(value, targets, path)


def _assert_step_shape(step: object, workflow: Path, job: str, index: int) -> None:
    """A step must be a mapping with exactly one of `uses` or `run`.

    GitHub Actions rejects a step that declares both, and the YAML stays
    syntactically valid either way, so nothing else in this suite can see it.
    """
    where = (workflow.name, job, index)
    assert isinstance(step, dict), where
    assert not ("uses" in step and "run" in step), where
    assert "uses" in step or "run" in step, where


@pytest.mark.parametrize(
    "step",
    [
        # A swallowed newline can turn the next step's `- name:` into comment
        # text and attach its `run:` to the cache step, leaving one step with
        # BOTH `uses` and `run`.
        {"uses": "swatinem/rust-cache@abc", "run": "cargo install cargo-machete"},
        # A step must declare one or the other.
        {},
        # A step must be a mapping at all. `None` (not a string) is the case
        # that pins this: `"uses" in "text"` returns False rather than raising,
        # so a string would be rejected by the next assertion instead and the
        # isinstance guard could be deleted without any test failing.
        None,
    ],
)
def test_workflow_guard_rejects_a_malformed_step(step: object) -> None:
    """Reject a step missing `uses`/`run`, or carrying both."""
    with pytest.raises(AssertionError):
        _assert_step_shape(step, Path("workflow.yml"), "job", 0)


def test_every_workflow_step_is_well_formed() -> None:
    """No workflow or composite-action step may declare both `uses` and `run`.

    `yaml.safe_load` succeeds on such a file -- a `#` comments out the rest of
    the line -- so a fused step is invisible to parsing and to every other
    check here. Only GitHub's own validator rejects it, and by then the whole
    workflow fails to start with "workflow file issue".

    Composite actions (`runs.steps`) carry the identical constraint and the
    identical failure mode, so they are covered too.
    """
    checked = 0
    for path in sorted((REPOSITORY_ROOT / ".github/workflows").glob("*.y*ml")):
        workflow = yaml.safe_load(path.read_text())
        for job, spec in (workflow.get("jobs") or {}).items():
            for index, step in enumerate(spec.get("steps") or []):
                _assert_step_shape(step, path, job, index)
                checked += 1
    composites = 0
    for path in sorted((REPOSITORY_ROOT / ".github/actions").glob("*/action.y*ml")):
        action = yaml.safe_load(path.read_text())
        for index, step in enumerate((action.get("runs") or {}).get("steps") or []):
            _assert_step_shape(step, path, "runs", index)
            composites += 1
    assert checked > 0, "no workflow steps were inspected"
    # Counted separately: `checked > 0` alone is satisfied by the workflow half,
    # so a regression that silently dropped composite coverage would stay green.
    assert composites > 0, "no composite-action steps were inspected"


@pytest.mark.skipif(
    sys.platform == "win32", reason="Windows CI does not provide Make/Bash"
)
def test_default_only_prints_help() -> None:
    """A bare make must be useful and have no build/setup side effects."""
    result = subprocess.run(
        ["make", "--no-print-directory"], cwd=ROOT, text=True, capture_output=True
    )
    assert result.returncode == 0, result.stderr
    assert "AIPerf Rust developer toolbox" in result.stdout
    assert "help-config" in result.stdout


@pytest.mark.parametrize(
    ("target", "test_target"),
    [
        pytest.param("test-e2e-rust", "e2e", id="e2e"),
        pytest.param("test-dry-run-rust", "dry_run", id="dry-run"),
    ],
)
@pytest.mark.skipif(
    sys.platform == "win32", reason="Windows CI does not provide Make/Bash"
)
def test_native_product_targets_use_the_owning_cargo_integration_target(
    target: str,
    test_target: str,
) -> None:
    """Cargo builds and injects the exact native binary for product tests."""
    result = subprocess.run(
        ["make", "--no-print-directory", "--dry-run", target],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert f"-p aiperf --test {test_target}" in result.stdout
    assert "python -m aiperf" not in result.stdout
