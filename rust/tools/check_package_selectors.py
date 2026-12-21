#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fail when a Cargo selector in repository automation names something that is gone.

Source-only: reads the workspace manifests, Cargo.lock and Rust sources with
``tomllib`` and regular expressions. It never invokes Cargo.

Scanned surfaces: ``Makefile`` and the makefiles it ``include``s,
``.github/workflows/*.y*ml``, the root ``Dockerfile*``, ``tools/*.py``,
``dev/**`` and ``scripts/**`` (Python through its AST, makefiles through a small
Make expander that follows ``$(VAR)``, ``$(call)``, ``$(foreach)`` and both
``$(if)`` branches, everything else as shell text), plus
``[profile.*.package.*]`` tables in ``.cargo/config.toml`` and the root
``Cargo.toml``, and ``[tool.maturin] manifest-path`` in ``pyproject.toml``.

Finding kinds (``file:line: <kind>: <text> -> <reason>``):

* ``package``         ``-p``/``--package`` names no workspace member (loud: Cargo errors).
* ``exclude``         ``--exclude`` names no workspace member (silent: Cargo warns, runs the rest).
* ``test-target``     ``--test`` names no test target of the selected package(s) (loud).
* ``test-ambiguous``  ``--test`` without ``-p`` matches targets in several packages
  (silent over-selection).
* ``target``          ``--bin``/``--example``/``--bench`` names no such target (loud).
* ``suite``           a ``tools/cargo_test_suites.py --suite`` path whose module chain does not
  resolve in the selected targets (HEURISTIC; loud at run time: the driver refuses).
* ``feature``         a ``--features`` entry the selected package(s) do not define (loud).
* ``manifest``        a ``[tool.maturin] manifest-path`` naming no workspace member
  manifest (loud: the wheel build constructs nothing or the wrong crate).
* ``profile-package`` a ``[profile.*.package.<pkg>]`` table naming no workspace member or
  locked dependency (silent: Cargo warns and the override does nothing).
* ``filter``          a bare libtest filter containing ``::`` whose module chain does not
  resolve (HEURISTIC; silent: libtest exits 0 having run zero tests).
* ``doc-target``      a ``--bench``/``--example`` name documented in a ``//`` comment of a
  ``crates/**/*.rs`` file that no workspace member declares (loud: the documented
  invocation fails when run). Only the target name is checked, against every member,
  because a usage comment often wraps its ``-p`` onto another line.

The module resolution behind ``suite`` and ``filter`` is a heuristic: it reads
``mod``/``fn`` declarations (honouring ``#[path]``) from each selected target's
root file and follows file modules. It requires the first segment to be a
declared module (or a test function, for one-segment names) and accepts any
deeper segment whose identifier appears in the resolved module file, so a macro
that generates a whole module at a target root can be reported falsely, and a
stale deeper segment shadowed by an unrelated identifier is missed.

Values that are not literal (shell/Make/Actions variables, Python expressions,
f-string fields) are skipped, never guessed, and a command whose package
selection is not literal skips its target, feature, suite and filter checks.
Comment lines are not scanned, except Rust ``//`` comments for ``doc-target``.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import json
import os
import re
import sys
import tomllib
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

if __package__:
    from . import parallel_scan
    from .repo_layout import NATIVE_ROOT, repo_root_for
else:
    # Isolated mode (``python -I``) drops the script's own directory from
    # sys.path, so the sibling module needs it back explicitly.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import parallel_scan
    from repo_layout import NATIVE_ROOT, repo_root_for

ROOT = NATIVE_ROOT
SELF = Path(__file__).resolve()

KINDS = (
    "package",
    "exclude",
    "test-target",
    "test-ambiguous",
    "target",
    "suite",
    "feature",
    "manifest",
    "profile-package",
    "filter",
    "doc-target",
)
HEURISTIC_KINDS = frozenset({"suite", "filter"})
# What happens today when the selector is stale: "silent" means the command
# still exits 0 (or runs something else), "loud" means it fails.
CONSEQUENCE = {
    "package": "loud",
    "exclude": "silent",
    "test-target": "loud",
    "test-ambiguous": "silent",
    "target": "loud",
    "suite": "loud",
    "feature": "loud",
    "manifest": "loud",
    "profile-package": "silent",
    "filter": "silent",
    "doc-target": "loud",
}
# Danger ordering inside a consequence class (lower is more dangerous).
KIND_DANGER = {
    "filter": 0,
    "exclude": 1,
    "test-ambiguous": 2,
    "profile-package": 3,
    "manifest": 4,
    "package": 5,
    "feature": 6,
    "test-target": 7,
    "suite": 8,
    "target": 9,
    "doc-target": 10,
}

UNRESOLVED = "\x01"
SEPARATOR = "\x00"
IDENT = r"(?:r#)?[A-Za-z_][A-Za-z0-9_]*"
FILTER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z0-9_]*)+$")
SUITE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z0-9_]+)*$")
SKIP_DEV_SUFFIXES = frozenset(
    {".json", ".jsonl", ".mjs", ".js", ".png", ".gif", ".svg", ".lock", ".gz"}
)
MAX_SOURCE_BYTES = 8 * 1024 * 1024
# A whole-line Rust `//`, `///` or `//!` comment; trailing code comments are
# skipped so a `//` inside a string literal is never read as one.
RUST_COMMENT_RE = re.compile(r"^\s*//.*$")
DOC_TARGET_RE = re.compile(r"--(bench|example)[ =]([A-Za-z_][A-Za-z0-9_-]*)")


# --------------------------------------------------------------------------
# Workspace model
# --------------------------------------------------------------------------


@dataclass
class Package:
    name: str
    directory: Path
    features: frozenset[str]
    dependencies: frozenset[str]
    # kind ("lib", "bin", "test", "example", "bench") -> target name -> root file
    targets: dict[str, dict[str, Path]]


@dataclass
class Workspace:
    root: Path
    packages: dict[str, Package]
    locked: frozenset[str]

    def by_manifest(self, manifest: str) -> Package | None:
        path = (self.root / manifest).resolve()
        directory = path.parent if path.name == "Cargo.toml" else path
        for package in self.packages.values():
            if package.directory.resolve() == directory:
                return package
        return None


class WorkspaceError(Exception):
    pass


def _read_toml(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as error:
        raise WorkspaceError(f"{path}: {error}") from error


def _dependency_tables(manifest: dict) -> Iterator[dict]:
    for key in ("dependencies", "dev-dependencies", "build-dependencies"):
        table = manifest.get(key)
        if isinstance(table, dict):
            yield table
    for target in (manifest.get("target") or {}).values():
        if isinstance(target, dict):
            for key in ("dependencies", "dev-dependencies", "build-dependencies"):
                table = target.get(key)
                if isinstance(table, dict):
                    yield table


def _package_features(manifest: dict) -> tuple[frozenset[str], frozenset[str]]:
    declared = manifest.get("features") or {}
    features = set(declared)
    explicit_dep = {
        value[4:].split("?")[0]
        for values in declared.values()
        if isinstance(values, list)
        for value in values
        if isinstance(value, str) and value.startswith("dep:")
    }
    dependencies = set()
    for table in _dependency_tables(manifest):
        for name, spec in table.items():
            dependencies.add(name)
            optional = isinstance(spec, dict) and spec.get("optional") is True
            if optional and name not in explicit_dep:
                features.add(name)
    return frozenset(features), frozenset(dependencies)


def _discover_targets(directory: Path, manifest: dict) -> dict[str, dict[str, Path]]:
    package = manifest["package"]
    name = package["name"]
    targets: dict[str, dict[str, Path]] = {
        kind: {} for kind in ("lib", "bin", "test", "example", "bench")
    }
    lib = manifest.get("lib")
    lib_path = directory / ((lib or {}).get("path") or "src/lib.rs")
    if lib is not None or lib_path.is_file():
        lib_name = (lib or {}).get("name") or name.replace("-", "_")
        targets["lib"][lib_name] = lib_path
    layout = (
        ("bin", "bin", "src/bin", "autobins"),
        ("test", "test", "tests", "autotests"),
        ("example", "example", "examples", "autoexamples"),
        ("bench", "bench", "benches", "autobenches"),
    )
    for kind, table, auto_dir, auto_key in layout:
        declared_paths = set()
        for entry in manifest.get(table) or []:
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                continue
            target_name = entry["name"]
            default = (
                f"{auto_dir}/{target_name}.rs"
                if (directory / auto_dir / f"{target_name}.rs").is_file()
                or not (directory / auto_dir / target_name / "main.rs").is_file()
                else f"{auto_dir}/{target_name}/main.rs"
            )
            path = directory / (entry.get("path") or default)
            targets[kind][target_name] = path
            declared_paths.add(path.resolve())
        if package.get(auto_key, True) is False:
            continue
        base = directory / auto_dir
        if base.is_dir():
            for candidate in sorted(base.iterdir()):
                if candidate.suffix == ".rs" and candidate.is_file():
                    found, path = candidate.stem, candidate
                elif candidate.is_dir() and (candidate / "main.rs").is_file():
                    found, path = candidate.name, candidate / "main.rs"
                else:
                    continue
                if path.resolve() not in declared_paths:
                    targets[kind].setdefault(found, path)
        if kind == "bin" and (directory / "src/main.rs").is_file():
            main = (directory / "src/main.rs").resolve()
            if main not in declared_paths:
                targets["bin"].setdefault(name, directory / "src/main.rs")
    return targets


def _expand_members(root: Path, patterns: Iterable[str]) -> list[Path]:
    directories = []
    for pattern in patterns:
        if any(character in pattern for character in "*?["):
            directories.extend(
                sorted(path for path in root.glob(pattern) if path.is_dir())
            )
        else:
            directories.append(root / pattern)
    return directories


def load_workspace(root: Path) -> Workspace:
    manifest = _read_toml(root / "Cargo.toml")
    workspace = manifest.get("workspace")
    if not isinstance(workspace, dict):
        raise WorkspaceError(f"{root / 'Cargo.toml'}: no [workspace] table")
    excluded = {(root / path).resolve() for path in workspace.get("exclude") or []}
    directories = _expand_members(root, workspace.get("members") or [])
    if "package" in manifest:
        directories.insert(0, root)
    packages: dict[str, Package] = {}
    for directory in directories:
        if directory.resolve() in excluded:
            continue
        member = manifest if directory == root else _read_toml(directory / "Cargo.toml")
        package = member.get("package")
        if not isinstance(package, dict) or not isinstance(package.get("name"), str):
            continue
        features, dependencies = _package_features(member)
        packages[package["name"]] = Package(
            name=package["name"],
            directory=directory,
            features=features,
            dependencies=dependencies,
            targets=_discover_targets(directory, member),
        )
    if not packages:
        raise WorkspaceError(
            f"{root / 'Cargo.toml'}: no workspace packages; refusing vacuous selector proof"
        )
    locked: set[str] = set()
    lock = root / "Cargo.lock"
    if lock.is_file():
        for entry in _read_toml(lock).get("package") or []:
            if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                locked.add(entry["name"])
    return Workspace(root=root, packages=packages, locked=frozenset(locked))


# --------------------------------------------------------------------------
# Heuristic module resolution
# --------------------------------------------------------------------------

MOD_RE = re.compile(
    rf"^\s*(?:#\[[^\]]*\]\s*)*(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+({IDENT})\s*([;{{])"
)
PATH_ATTR_RE = re.compile(r'#\[\s*path\s*=\s*"([^"]+)"\s*\]')
FN_RE = re.compile(rf"\bfn\s+({IDENT})")
WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass
class ModuleFile:
    """One module scope: a file, or an inline `mod x { .. }` block inside one.

    `fns` and `words` cover the whole containing file, so an inline block is
    judged as generously as its file.
    """

    mods: dict[str, Path | ModuleFile | None]
    fns: frozenset[str]
    text: str

    @property
    def words(self) -> frozenset[str]:
        """Identifiers in the declaring source, computed on first use.

        Only a deeper ``::`` segment consults this, which most resolutions never
        do; scanning every parsed module for it dominated the Rust scan.
        """
        cached = self.__dict__.get("_words")
        if cached is None:
            cached = frozenset(WORD_RE.findall(self.text))
            self.__dict__["_words"] = cached
        return cached


LITERAL_RE = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])\'|//.*$')


def _parsed_module(item: tuple[str, bool]) -> tuple[str, bool, ModuleFile | None]:
    """Worker: parse one Rust file's module structure."""
    path_str, owns_directory = item
    return path_str, owns_directory, ModuleIndex._parse(Path(path_str), owns_directory)


class ModuleIndex:
    def __init__(self) -> None:
        self._cache: dict[tuple[Path, bool], ModuleFile | None] = {}

    def warm(self, root: Path) -> None:
        """Parse every crate source in workers before the lazy lookups start.

        Resolution discovers modules one edge at a time, so the parses are only
        independent once the whole tree is known; warming the cache keeps the
        scan itself single-threaded and its results unchanged.
        """
        crates = root / "crates"
        if not crates.is_dir():
            return
        pairs = [
            (str(path), path.name in {"lib.rs", "main.rs", "mod.rs"})
            for path in sorted(crates.rglob("*.rs"))
            if "target" not in path.relative_to(crates).parts
        ]
        for path_str, owns_directory, parsed in parallel_scan.ordered_map(
            _parsed_module, pairs, minimum=64
        ):
            self._cache[(Path(path_str), owns_directory)] = parsed

    def parse(self, path: Path, owns_directory: bool) -> ModuleFile | None:
        key = (path, owns_directory)
        if key not in self._cache:
            self._cache[key] = self._parse(path, owns_directory)
        return self._cache[key]

    @staticmethod
    def _parse(path: Path, owns_directory: bool) -> ModuleFile | None:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        fns = frozenset(match.removeprefix("r#") for match in FN_RE.findall(text))
        child_dir = path.parent if owns_directory else path.parent / path.stem
        top = ModuleFile(mods={}, fns=fns, text=text)
        # (scope, its directory for child files, brace depth outside the block)
        stack: list[tuple[ModuleFile, Path, int]] = [(top, child_dir, -1)]
        depth = 0
        pending_path: str | None = None
        for line in text.splitlines():
            # Almost every line is ordinary code: it can carry neither a #[path]
            # attribute nor a mod declaration, and its only effect is to clear a
            # pending attribute. Testing the substrings first keeps the two
            # regular expressions off the whole source.
            if (
                "{" not in line
                and "}" not in line
                and "mod " not in line
                and "mod\t" not in line
                and "path" not in line
            ):
                stripped = line.strip()
                if stripped and not stripped.startswith(("#[", "//")):
                    pending_path = None
                continue
            attribute = PATH_ATTR_RE.search(line)
            if attribute:
                pending_path = attribute.group(1)
            scope, directory, _ = stack[-1]
            inline = len(stack) > 1
            match = MOD_RE.match(line)
            if match:
                name = match.group(1).removeprefix("r#")
                if match.group(2) == "{":
                    block = ModuleFile(mods={}, fns=fns, text=text)
                    scope.mods.setdefault(name, block)
                    stack.append((block, directory / name, depth))
                elif pending_path is not None:
                    base = directory if inline else path.parent
                    scope.mods.setdefault(name, base / pending_path)
                else:
                    candidates = (directory / f"{name}.rs", directory / name / "mod.rs")
                    scope.mods.setdefault(
                        name, next((c for c in candidates if c.is_file()), None)
                    )
                pending_path = None
            elif line.strip() and not line.strip().startswith(("#[", "//")):
                pending_path = None
            code = LITERAL_RE.sub("", line)
            depth += code.count("{") - code.count("}")
            while len(stack) > 1 and depth <= stack[-1][2]:
                stack.pop()
        return top

    def resolves(self, root_file: Path, segments: list[str]) -> tuple[bool, str]:
        """Whether a `::` path can name a test under root_file; reason when not."""
        current = self.parse(root_file, True)
        depth_path: list[str] = []
        for index, segment in enumerate(segments):
            if not segment:
                return True, ""
            if current is None:
                return True, ""
            if segment in current.mods:
                target = current.mods[segment]
                if isinstance(target, ModuleFile):
                    current = target
                elif isinstance(target, Path):
                    current = self.parse(target, target.name == "mod.rs")
                else:
                    return True, ""
                depth_path.append(segment)
                continue
            if segment in current.fns:
                return True, ""
            if index > 0 and segment in current.words:
                return True, ""
            where = "::".join(depth_path) or "the target root"
            what = "module" if index + 1 < len(segments) else "module or test fn"
            return False, f"no {what} `{segment}` in {where}"
        return True, ""


# --------------------------------------------------------------------------
# Command extraction
# --------------------------------------------------------------------------


@dataclass
class Command:
    """One literal command: tokens plus where its text came from."""

    file: Path
    line: int
    tokens: list[str]
    # Candidate (file, line, text) rows for attributing a token to a line.
    window: list[tuple[Path, int, str]] = field(default_factory=list)
    fallback: list[tuple[Path, int, str]] = field(default_factory=list)
    token_lines: list[int] | None = None

    def locate(self, needle: str, token_index: int | None = None) -> tuple[Path, int]:
        if self.token_lines is not None and token_index is not None:
            return self.file, self.token_lines[token_index]
        pattern = re.compile(
            rf"(?<![A-Za-z0-9_:-]){re.escape(needle)}(?![A-Za-z0-9_-])"
        )
        for rows in (self.window, self.fallback):
            for path, number, text in rows:
                if pattern.search(text):
                    return path, number
        return self.file, self.line


SHELL_COMMENT_RE = re.compile(r"(^|\s)#.*$")
REDIRECT_RE = re.compile(r"\d*(?:>>?|<)(?:&\d+|\s*[^\s;&|()]+)")


def shell_segments(text: str) -> list[list[str]]:
    """Split shell-ish text into literal word segments at command boundaries."""
    text = re.sub(r"\$\{\{.*?\}\}", f" {UNRESOLVED} ", text, flags=re.S)
    text = re.sub(r"\$\{?CARGO\}?(?![A-Za-z0-9_])", "cargo", text)
    text = re.sub(r"\$\{[^}]*\}", UNRESOLVED, text)
    text = re.sub(r"\$(?:[A-Za-z_][A-Za-z0-9_]*|[0-9@*#?$!-])", UNRESOLVED, text)
    text = text.replace('"', "").replace("'", "")
    # A `<placeholder>` in prose (`cargo test --test <name>`) is a template,
    # not a redirection target. Mark it unresolved so the selector it stands
    # for is skipped rather than read as the next literal word. A real shell
    # redirect (`< file`, `2>&1`) has no closing `>` and is unaffected.
    text = re.sub(r"<[A-Za-z_][A-Za-z0-9_.:-]*>", f" {UNRESOLVED} ", text)
    text = REDIRECT_RE.sub(" ", text)
    for separator in ("$(", "`", "&&", "||", ";", "|", "(", ")", "&", "\n"):
        text = text.replace(separator, f" {SEPARATOR} ")
    segments: list[list[str]] = [[]]
    for token in text.split():
        if token == SEPARATOR or token in {"then", "do", "else", "elif"}:
            segments.append([])
        else:
            segments[-1].append(token)
    return [segment for segment in segments if segment]


def logical_lines(text: str) -> list[tuple[int, int, str]]:
    """Join backslash continuations; (first line, last line, text), comments dropped."""
    rows: list[tuple[int, int, str]] = []
    buffer: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), 1):
        stripped = raw.strip()
        if not buffer:
            start = number
        if stripped.startswith("#"):
            if buffer and not raw.rstrip().endswith("\\"):
                rows.append((start, number - 1, " ".join(buffer)))
                buffer = []
            continue
        line = SHELL_COMMENT_RE.sub("", raw) if " #" in raw or "\t#" in raw else raw
        if line.rstrip().endswith("\\"):
            buffer.append(line.rstrip()[:-1])
            continue
        buffer.append(line)
        rows.append((start, number, " ".join(buffer)))
        buffer = []
    if buffer:
        rows.append((start, start + len(buffer) - 1, " ".join(buffer)))
    return rows


def _window(path: Path, lines: list[str], first: int, last: int):
    return [(path, n, lines[n - 1]) for n in range(first, min(last, len(lines)) + 1)]


def shell_commands(path: Path, text: str) -> list[Command]:
    lines = text.splitlines()
    commands = []
    for first, last, logical in logical_lines(text):
        if "cargo" not in logical.lower():
            continue
        for segment in shell_segments(logical):
            commands.append(
                Command(path, first, segment, window=_window(path, lines, first, last))
            )
    return commands


# --- Make ------------------------------------------------------------------

MAKE_DEF_RE = re.compile(
    r"^(?:override\s+|export\s+)?([A-Za-z_][A-Za-z0-9_.-]*)\s*(::?=|:::=|\?=|\+=|!=|=)\s*(.*)$",
    re.S,
)
MAKE_INCLUDE_RE = re.compile(r"^-?include\s+(.+)$")


def _make_logical(text: str) -> list[tuple[int, int, str]]:
    rows = []
    buffer: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), 1):
        if not buffer:
            start = number
        if raw.endswith("\\"):
            buffer.append(raw[:-1].rstrip() if buffer else raw[:-1].rstrip())
            continue
        buffer.append(raw.strip() if buffer else raw)
        rows.append((start, number, " ".join(part for part in buffer if part)))
        buffer = []
    if buffer:
        rows.append((start, start + len(buffer) - 1, " ".join(buffer)))
    return rows


def _split_top(text: str, limit: int = -1) -> list[str]:
    parts, depth, current = [], 0, []
    for character in text:
        if character in "({":
            depth += 1
        elif character in ")}":
            depth -= 1
        if character == "," and depth == 0 and (limit < 0 or len(parts) < limit):
            parts.append("".join(current))
            current = []
        else:
            current.append(character)
    parts.append("".join(current))
    return parts


class MakeExpander:
    """Literal-only Make expansion: unknown references become UNRESOLVED."""

    def __init__(self, variables: dict[str, str]) -> None:
        self.variables = variables

    def expand(self, text: str, args: list[str] | None = None, depth: int = 0) -> str:
        if depth > 24:
            return UNRESOLVED
        out: list[str] = []
        index = 0
        while index < len(text):
            character = text[index]
            if character != "$" or index + 1 >= len(text):
                out.append(character)
                index += 1
                continue
            following = text[index + 1]
            if following == "$":
                out.append("$")
                index += 2
                continue
            if following in "({":
                closing = ")" if following == "(" else "}"
                level, end = 0, index + 1
                while end < len(text):
                    if text[end] == following:
                        level += 1
                    elif text[end] == closing:
                        level -= 1
                        if level == 0:
                            break
                    end += 1
                inner = text[index + 2 : end]
                out.append(self._reference(inner, args, depth))
                index = end + 1
                continue
            if following.isdigit() and args is not None:
                position = int(following)
                out.append(args[position - 1] if 0 < position <= len(args) else "")
            else:
                out.append(UNRESOLVED)
            index += 2
        return "".join(out)

    def _reference(self, inner: str, args: list[str] | None, depth: int) -> str:
        if inner.isdigit():
            if args is None:
                return UNRESOLVED
            position = int(inner)
            return args[position - 1] if 0 < position <= len(args) else ""
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", inner):
            # An empty definition is a caller knob (`PACKAGE ?=`): unknown, not empty.
            if self.variables.get(inner, "").strip():
                return self.expand(self.variables[inner], args, depth + 1)
            return UNRESOLVED
        function, _, rest = inner.partition(" ")
        if function == "call":
            parts = _split_top(rest)
            name = self.expand(parts[0].strip(), args, depth + 1)
            body = self.variables.get(name)
            if body is None:
                return UNRESOLVED
            call_args = [self.expand(part, args, depth + 1) for part in parts[1:]]
            return self.expand(body, call_args, depth + 1)
        if function == "foreach":
            parts = _split_top(rest, 2)
            if len(parts) != 3:
                return UNRESOLVED
            variable = parts[0].strip()
            words = self.expand(parts[1], args, depth + 1).split()
            saved = self.variables.get(variable)
            rendered = []
            for word in words:
                self.variables[variable] = word
                rendered.append(self.expand(parts[2], args, depth + 1))
            if saved is None:
                self.variables.pop(variable, None)
            else:
                self.variables[variable] = saved
            return " ".join(rendered)
        if function == "if":
            # Both branches: a selector that is only reached on one OS is still a selector.
            parts = _split_top(rest, 2)
            return " ".join(self.expand(part, args, depth + 1) for part in parts[1:])
        if function in {"strip", "sort"}:
            return self.expand(rest, args, depth + 1)
        if function in {"error", "warning", "info"}:
            return ""
        return UNRESOLVED


def make_commands(paths: list[Path], root: Path) -> list[Command]:
    texts: dict[Path, str] = {}
    for path in paths:
        try:
            texts[path] = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
    variables: dict[str, str] = {}
    rows: list[tuple[Path, int, int, str, str]] = []
    for path, text in texts.items():
        in_define = False
        for first, last, logical in _make_logical(text):
            stripped = logical.strip()
            if stripped.startswith("define "):
                in_define = True
                continue
            if in_define:
                in_define = stripped != "endef"
                continue
            if logical.startswith("\t"):
                rows.append(
                    (path, first, last, "recipe", logical.lstrip("\t").lstrip("@-+"))
                )
                continue
            if stripped.startswith("#"):
                continue
            match = MAKE_DEF_RE.match(stripped)
            if match and ":" not in match.group(1):
                name, operator, value = match.groups()
                if operator == "+=":
                    variables[name] = f"{variables.get(name, '')} {value}".strip()
                elif operator == "?=":
                    variables.setdefault(name, value)
                else:
                    variables[name] = value
                rows.append((path, first, last, "definition", value))
    fallback = [
        (path, number, line)
        for path, text in texts.items()
        for number, line in enumerate(text.splitlines(), 1)
        if not line.lstrip().startswith("#")
    ]
    expander = MakeExpander(variables)
    commands = []
    for path, first, last, _kind, raw in rows:
        expanded = expander.expand(raw)
        if "cargo" not in expanded.lower():
            continue
        lines = texts[path].splitlines()
        for segment in shell_segments(expanded):
            commands.append(
                Command(
                    path,
                    first,
                    segment,
                    window=_window(path, lines, first, last),
                    fallback=fallback,
                )
            )
    return commands


def makefile_family(root: Path) -> list[Path]:
    makefile = root / "Makefile"
    if not makefile.is_file():
        return []
    family = [makefile]
    for line in makefile.read_text(encoding="utf-8", errors="replace").splitlines():
        match = MAKE_INCLUDE_RE.match(line.strip())
        if match:
            for name in match.group(1).split():
                if "$" not in name and (root / name).is_file():
                    family.append(root / name)
    return family


# --- Python ------------------------------------------------------------------

CARGO_TEXT_RE = re.compile(r"\bcargo\s+(?:\+\S+\s+)?[a-z]")


def _literal(node: ast.AST) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return UNRESOLVED


def _joined_text(node: ast.JoinedStr) -> str:
    parts = []
    for value in node.values:
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            parts.append(value.value)
        else:
            parts.append(UNRESOLVED)
    return "".join(parts)


def python_commands(path: Path, text: str) -> list[Command]:
    try:
        tree = ast.parse(text, filename=str(path))
    except (SyntaxError, ValueError):
        return shell_commands(path, text)
    lines = text.splitlines()
    commands = []
    in_joined: set[int] = set()
    # One walk, breadth-first: a JoinedStr is visited before its values, so its
    # children are already marked when the same walk reaches them. Two walks
    # doubled this scan over every node of every Python source in the tree.
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            in_joined.update(id(value) for value in node.values)
        if isinstance(node, (ast.List, ast.Tuple)):
            tokens = [_literal(element) for element in node.elts]
            literals = [token for token in tokens if token != UNRESOLVED]
            if "cargo" in tokens or (
                literals and tokens[0] in CARGO_SUBCOMMANDS and len(literals) > 1
            ):
                if "cargo" not in tokens:
                    tokens = ["cargo", *tokens]
                    token_lines = [node.lineno, *(e.lineno for e in node.elts)]
                else:
                    token_lines = [e.lineno for e in node.elts]
                commands.append(
                    Command(path, node.lineno, tokens, token_lines=token_lines)
                )
            continue
        if isinstance(node, ast.JoinedStr):
            content = _joined_text(node)
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in in_joined
        ):
            content = node.value
        else:
            continue
        if not CARGO_TEXT_RE.search(content):
            continue
        end = getattr(node, "end_lineno", node.lineno) or node.lineno
        for command in shell_commands(path, content):
            # Shell windows index the string; re-anchor to the file.
            offset = node.lineno - 1
            command.line = command.line + offset
            command.window = _window(path, lines, node.lineno, end)
            commands.append(command)
    return commands


# --------------------------------------------------------------------------
# Cargo command parsing
# --------------------------------------------------------------------------

CARGO_SUBCOMMANDS = frozenset(
    {
        "test",
        "bench",
        "build",
        "check",
        "clippy",
        "run",
        "doc",
        "rustdoc",
        "rustc",
        "nextest",
        "llvm-cov",
        "tree",
        "update",
        "fix",
        "fmt",
        "hack",
        "miri",
        "mutants",
        "udeps",
    }
)
WRAPPERS = frozenset({"nextest", "llvm-cov", "hack", "miri"})
TESTING = frozenset({"test", "bench", "nextest-run"})
# Subcommands whose -p may name any locked package, not only a member.
DEPENDENCY_SPEC = frozenset(
    {"build", "check", "doc", "rustdoc", "tree", "update", "clippy"}
)
GLOBAL_VALUE_FLAGS = frozenset({"--color", "--config", "-Z", "-C"})
CARGO_VALUE_FLAGS = frozenset(
    {
        "-p",
        "--package",
        "--exclude",
        "--test",
        "--bin",
        "--example",
        "--bench",
        "-F",
        "--features",
        "--manifest-path",
        "--target",
        "--target-dir",
        "--profile",
        "-j",
        "--jobs",
        "--color",
        "--message-format",
        "--config",
        "-Z",
        "--depth",
        "-e",
        "--edges",
        "-i",
        "--invert",
        "--format",
        "--prefix",
        "--precise",
        "--lockfile-path",
        "-E",
        "--filterset",
        "--partition",
        "--archive-file",
        "--cargo-profile",
    }
)
HARNESS_VALUE_FLAGS = frozenset(
    {
        "--test-threads",
        "--skip",
        "--format",
        "--logfile",
        "-Z",
        "--color",
        "--shuffle-seed",
    }
)


@dataclass
class Invocation:
    subcommand: str
    packages: list[tuple[str, int]] = field(default_factory=list)
    excludes: list[tuple[str, int]] = field(default_factory=list)
    unresolved_selection: bool = False
    manifest: str | None = None
    targets: dict[str, list[tuple[str, int]]] = field(
        default_factory=lambda: {"test": [], "bin": [], "example": [], "bench": []}
    )
    flags: set[str] = field(default_factory=set)
    features: list[tuple[str, int]] = field(default_factory=list)
    filters: list[tuple[str, int]] = field(default_factory=list)
    suites: list[tuple[str, int]] = field(default_factory=list)


def _is_cargo(token: str) -> bool:
    return token == "cargo" or token.endswith("/cargo") or token == "cargo.exe"


def parse_invocations(tokens: list[str]) -> list[Invocation]:
    """Every cargo invocation in one command segment (suites attach to the next one)."""
    invocations = []
    pending_suites: list[tuple[str, int]] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.endswith("cargo_test_suites.py"):
            index += 1
            while index < len(tokens) and tokens[index] != "--":
                if tokens[index] == "--suite" and index + 1 < len(tokens):
                    pending_suites.append((tokens[index + 1], index + 1))
                    index += 2
                    continue
                if tokens[index].startswith("--suite="):
                    pending_suites.append((tokens[index][8:], index))
                index += 1
            continue
        if _is_cargo(token):
            invocation, index = _parse_cargo(tokens, index + 1)
            if invocation is not None:
                invocation.suites.extend(pending_suites)
                pending_suites = []
                invocations.append(invocation)
            continue
        index += 1
    return invocations


def _parse_cargo(tokens: list[str], index: int) -> tuple[Invocation | None, int]:
    while index < len(tokens) and (
        tokens[index].startswith("+") or tokens[index].startswith("-")
    ):
        flag = tokens[index].split("=", 1)[0]
        index += 2 if flag in GLOBAL_VALUE_FLAGS and "=" not in tokens[index] else 1
    if index >= len(tokens):
        return None, index
    subcommand = tokens[index]
    if (
        subcommand == UNRESOLVED
        and index + 1 < len(tokens)
        and tokens[index + 1] in CARGO_SUBCOMMANDS
    ):
        index += 1
        subcommand = tokens[index]
    if subcommand not in CARGO_SUBCOMMANDS:
        return None, index + 1
    index += 1
    if (
        subcommand in WRAPPERS
        and index < len(tokens)
        and not tokens[index].startswith("-")
    ):
        inner = tokens[index]
        if subcommand == "nextest" and inner in {"run", "list", "archive"}:
            subcommand, index = "nextest-run", index + 1
        elif inner in CARGO_SUBCOMMANDS:
            subcommand, index = inner, index + 1
    invocation = Invocation(subcommand)
    harness = False
    while index < len(tokens):
        token = tokens[index]
        if _is_cargo(token) or token.endswith("cargo_test_suites.py"):
            break
        if token == "--":
            if subcommand not in TESTING:
                # run/build trailing arguments belong to the program or rustc.
                return invocation, _skip_to_next_cargo(tokens, index + 1)
            harness = True
            index += 1
            continue
        if harness:
            flag = token.split("=", 1)[0]
            if token.startswith("-"):
                index += 2 if flag in HARNESS_VALUE_FLAGS and "=" not in token else 1
                continue
            if UNRESOLVED not in token:
                invocation.filters.append((token, index))
            index += 1
            continue
        if token.startswith("-"):
            flag, has_inline, inline = token.partition("=")
            # Cargo accepts an attached short-option value (`-pfoo`, `-Fbar`).
            # Normalize the two selector-bearing shorts and only those: `-j4`
            # and `-Zfoo` are not selectors and stay flags.
            if len(flag) > 2 and not flag.startswith("--") and flag[:2] in {"-p", "-F"}:
                flag, has_inline, inline = flag[:2], "=", flag[2:]
            if flag in CARGO_VALUE_FLAGS:
                if has_inline:
                    value, value_index = inline, index
                    index += 1
                elif index + 1 < len(tokens) and not tokens[index + 1].startswith("-"):
                    value, value_index = tokens[index + 1], index + 1
                    index += 2
                else:
                    index += 1
                    continue
                _record(invocation, flag, value, value_index)
                continue
            invocation.flags.add(flag)
            index += 1
            continue
        if subcommand in TESTING and UNRESOLVED not in token:
            invocation.filters.append((token, index))
        index += 1
    return invocation, index


def _skip_to_next_cargo(tokens: list[str], index: int) -> int:
    while index < len(tokens) and not (
        _is_cargo(tokens[index]) or tokens[index].endswith("cargo_test_suites.py")
    ):
        index += 1
    return index


def _record(invocation: Invocation, flag: str, value: str, index: int) -> None:
    if flag in {"-p", "--package"}:
        if UNRESOLVED in value:
            invocation.unresolved_selection = True
        else:
            invocation.packages.append((value, index))
    elif flag == "--exclude":
        if UNRESOLVED not in value:
            invocation.excludes.append((value, index))
    elif flag in {"--test", "--bin", "--example", "--bench"}:
        if UNRESOLVED not in value:
            invocation.targets[flag[2:]].append((value, index))
    elif flag in {"-F", "--features"}:
        for feature in re.split(r"[ ,]+", value):
            if feature and UNRESOLVED not in feature:
                invocation.features.append((feature, index))
    elif flag == "--manifest-path":
        if UNRESOLVED in value:
            invocation.unresolved_selection = True
        else:
            invocation.manifest = value


# --------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Finding:
    file: str
    line: int
    kind: str
    text: str
    reason: str
    consequence: str
    heuristic: bool

    def render(self) -> str:
        label = " (heuristic)" if self.heuristic else ""
        return (
            f"{self.file}:{self.line}: {self.kind}: {self.text} -> {self.reason}{label}"
        )


def _spec_name(spec: str) -> str | None:
    if "/" in spec or "#" in spec or ":" in spec:
        return None
    return spec.split("@", 1)[0]


def _matching(pattern: str, names: Iterable[str]) -> list[str]:
    if any(character in pattern for character in "*?["):
        return sorted(name for name in names if fnmatch.fnmatchcase(name, pattern))
    return [pattern] if pattern in set(names) else []


class Checker:
    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace
        self.modules = ModuleIndex()
        self.findings: dict[tuple, Finding] = {}
        # Selectors examined per rule kind, so a clean run proves it looked.
        self.checked: Counter[str] = Counter()

    def report(
        self, command: Command, kind: str, text: str, reason: str, index: int | None
    ) -> None:
        path, line = command.locate(text, index)
        repository = repo_root_for(self.workspace.root)
        if path.is_relative_to(self.workspace.root):
            relative = path.relative_to(self.workspace.root).as_posix()
        elif path.is_relative_to(repository):
            relative = path.relative_to(repository).as_posix()
        else:
            relative = str(path)
        finding = Finding(
            relative,
            line,
            kind,
            text,
            reason,
            CONSEQUENCE[kind],
            kind in HEURISTIC_KINDS,
        )
        self.findings.setdefault((relative, line, kind, text, reason), finding)

    def check_command(self, command: Command) -> None:
        for invocation in parse_invocations(command.tokens):
            self._check_invocation(command, invocation)

    def _check_invocation(self, command: Command, invocation: Invocation) -> None:
        members = self.workspace.packages
        allowed = set(members)
        if invocation.subcommand in DEPENDENCY_SPEC:
            allowed |= self.workspace.locked
        selected: list[Package] = []
        explicit = bool(invocation.packages)
        # A selection that is not fully literal is unknown: skip dependent checks.
        unknown = invocation.unresolved_selection
        for spec, index in invocation.packages:
            self.checked["package"] += 1
            name = _spec_name(spec)
            if name is None:
                unknown = True
                continue
            found = _matching(name, allowed)
            if not found:
                self.report(
                    command,
                    "package",
                    spec,
                    "no workspace member"
                    + (
                        " or locked dependency"
                        if invocation.subcommand in DEPENDENCY_SPEC
                        else ""
                    )
                    + " has this name",
                    index,
                )
            else:
                selected.extend(members[n] for n in found if n in members)
        for spec, index in invocation.excludes:
            self.checked["exclude"] += 1
            name = _spec_name(spec)
            if name is not None and not _matching(name, members):
                self.report(
                    command,
                    "exclude",
                    spec,
                    "no workspace member has this name; Cargo only warns and the exclusion is a no-op",
                    index,
                )
        if unknown:
            return
        if not explicit:
            if invocation.manifest is not None:
                package = self.workspace.by_manifest(invocation.manifest)
                if package is None:
                    return
                selected = [package]
            else:
                excluded = {_spec_name(spec) for spec, _ in invocation.excludes}
                selected = [p for n, p in sorted(members.items()) if n not in excluded]
        if not selected:
            return  # every named package is already reported missing
        self._check_targets(command, invocation, selected, explicit)
        self._check_features(command, invocation, selected)
        self._check_paths(command, invocation, selected)

    def _check_targets(
        self,
        command: Command,
        invocation: Invocation,
        selected: list[Package],
        explicit: bool,
    ) -> None:
        for kind, values in invocation.targets.items():
            for name, index in values:
                self.checked["test-target" if kind == "test" else "target"] += 1
                if kind == "test":
                    # The ambiguity rule examines every `--test` selector. An
                    # explicit `-p` caps the selection and cannot over-select,
                    # but the rule still classified this name; counting only
                    # the implicit case left a clean run reporting zero, which
                    # is indistinguishable from the rule never running.
                    self.checked["test-ambiguous"] += 1
                owners = [p.name for p in selected if _matching(name, p.targets[kind])]
                flag = f"--{kind}"
                scope = (
                    ", ".join(sorted({p.name for p in selected}))
                    if explicit
                    else "any workspace member"
                )
                if not owners:
                    self.report(
                        command,
                        "test-target" if kind == "test" else "target",
                        name,
                        f"`{flag} {name}` matches no {kind} target in {scope}",
                        index,
                    )
                elif kind == "test" and not explicit and len(owners) > 1:
                    how = (
                        "--workspace"
                        if invocation.flags & {"--workspace", "--all"}
                        else "implicit workspace selection"
                    )
                    self.report(
                        command,
                        "test-ambiguous",
                        name,
                        f"`--test {name}` without -p ({how}) selects {len(owners)} "
                        f"packages' targets ({', '.join(owners)})",
                        index,
                    )

    def _check_features(
        self, command: Command, invocation: Invocation, selected: list[Package]
    ) -> None:
        members = self.workspace.packages
        for feature, index in invocation.features:
            self.checked["feature"] += 1
            if feature.startswith("dep:"):
                continue
            if "/" in feature:
                owner, _, name = feature.partition("/")
                owner = owner.rstrip("?")
                if owner in members:
                    if name not in members[owner].features:
                        self.report(
                            command,
                            "feature",
                            feature,
                            f"package {owner} defines no feature `{name}`",
                            index,
                        )
                    elif owner not in {p.name for p in selected} and not any(
                        owner in p.dependencies for p in selected
                    ):
                        self.report(
                            command,
                            "feature",
                            feature,
                            f"{owner} is neither selected nor a dependency of the selection",
                            index,
                        )
                elif not any(owner in p.dependencies for p in selected):
                    self.report(
                        command,
                        "feature",
                        feature,
                        f"`{owner}` is no workspace member and no dependency of the selection",
                        index,
                    )
                continue
            if not any(feature in p.features for p in selected):
                scope = ", ".join(p.name for p in selected[:3])
                if len(selected) > 3:
                    scope = f"any of {len(selected)} selected packages"
                self.report(
                    command,
                    "feature",
                    feature,
                    f"not defined by {scope}",
                    index,
                )

    def _roots(self, invocation: Invocation, selected: list[Package]) -> list[Path]:
        flags = invocation.flags
        named = {k: v for k, v in invocation.targets.items() if v}
        roots: list[Path] = []
        everything = "--all-targets" in flags
        for package in selected:
            if everything:
                for kind in ("lib", "bin", "test", "example", "bench"):
                    roots.extend(package.targets[kind].values())
                continue
            chose = False
            if "--lib" in flags:
                roots.extend(package.targets["lib"].values())
                chose = True
            for kind, plural in (
                ("test", "--tests"),
                ("bin", "--bins"),
                ("example", "--examples"),
                ("bench", "--benches"),
            ):
                if plural in flags:
                    roots.extend(package.targets[kind].values())
                    chose = True
                for name, _ in named.get(kind, []):
                    for match in _matching(name, package.targets[kind]):
                        roots.append(package.targets[kind][match])
                    chose = True
            if "--doc" in flags:
                chose = True
            if not chose:
                for kind in ("lib", "bin", "test"):
                    roots.extend(package.targets[kind].values())
        return roots

    def _check_paths(
        self, command: Command, invocation: Invocation, selected: list[Package]
    ) -> None:
        if not invocation.suites and not invocation.filters:
            return
        roots = self._roots(invocation, selected)
        scope = ", ".join(p.name for p in selected[:3]) + (
            f" (+{len(selected) - 3} more)" if len(selected) > 3 else ""
        )
        for kind, values, pattern in (
            ("suite", invocation.suites, SUITE_RE),
            ("filter", invocation.filters, FILTER_RE),
        ):
            for value, index in values:
                if not pattern.match(value):
                    continue
                if kind == "filter" and "::" not in value:
                    continue
                if "--doc" in invocation.flags and not roots:
                    continue
                self.checked[kind] += 1
                segments = value.split("::")
                reasons = []
                for root in roots:
                    ok, reason = self.modules.resolves(root, segments)
                    if ok:
                        break
                    reasons.append(reason)
                else:
                    detail = (
                        reasons[0] if reasons else "no target root to resolve against"
                    )
                    if not roots:
                        detail = "the selection has no target roots"
                    tail = (
                        "; libtest exits 0 running zero tests"
                        if kind == "filter"
                        else "; cargo_test_suites.py will refuse the empty selection"
                    )
                    self.report(
                        command,
                        kind,
                        value,
                        f"{detail} of {scope}{tail}",
                        index,
                    )

    def check_profiles(self, path: Path) -> None:
        if not path.is_file():
            return
        try:
            text = path.read_text(encoding="utf-8")
            document = tomllib.loads(text)
        except (OSError, UnicodeError, tomllib.TOMLDecodeError) as error:
            raise WorkspaceError(f"{path}: {error}") from error
        lines = text.splitlines()
        known = set(self.workspace.packages) | self.workspace.locked
        for profile, table in (document.get("profile") or {}).items():
            if not isinstance(table, dict):
                continue
            for spec in table.get("package") or {}:
                if spec == "*":
                    continue
                self.checked["profile-package"] += 1
                name = _spec_name(spec)
                if name is None or name in known:
                    continue
                header = re.compile(
                    rf"^\s*\[\s*profile\.{re.escape(profile)}\.package\.\"?{re.escape(spec)}\"?\s*\]"
                )
                number = next(
                    (n for n, line in enumerate(lines, 1) if header.match(line)),
                    next((n for n, line in enumerate(lines, 1) if spec in line), 1),
                )
                command = Command(
                    path,
                    number,
                    [],
                    window=[(path, number, lines[number - 1] if lines else "")],
                )
                self.report(
                    command,
                    "profile-package",
                    spec,
                    f"[profile.{profile}.package.{spec}] names no workspace member or "
                    "locked package; Cargo warns and the override does nothing",
                    None,
                )

    def check_pyproject(self, path: Path) -> None:
        """`[tool.maturin] manifest-path` must name a workspace member manifest.

        The wheel build turns this value into the cargo invocation, so a path
        left behind by a crate move builds nothing (or the wrong crate) while
        the configuration still looks valid.
        """
        if not path.is_file():
            return
        try:
            text = path.read_text(encoding="utf-8")
            document = tomllib.loads(text)
        except (OSError, UnicodeError, tomllib.TOMLDecodeError) as error:
            raise WorkspaceError(f"{path}: {error}") from error
        tool = document.get("tool")
        maturin = tool.get("maturin") if isinstance(tool, dict) else None
        if not isinstance(maturin, dict):
            return
        manifest = maturin.get("manifest-path")
        if not isinstance(manifest, str):
            return
        self.checked["manifest"] += 1
        if self.workspace.by_manifest(manifest) is not None:
            return
        lines = text.splitlines()
        number = next(
            (n for n, line in enumerate(lines, 1) if "manifest-path" in line),
            next((n for n, line in enumerate(lines, 1) if manifest in line), 1),
        )
        command = Command(
            path,
            number,
            [],
            window=[(path, number, lines[number - 1] if lines else "")],
        )
        self.report(
            command,
            "manifest",
            manifest,
            "[tool.maturin] manifest-path names no workspace member manifest; "
            "the wheel build would build nothing or the wrong crate",
            None,
        )

    def check_rust_doc_targets(self, root: Path) -> None:
        """A `--bench`/`--example` name in a Rust `//` comment names a real target.

        Usage comments are copied verbatim into shells; a target renamed by a
        crate move leaves them failing with "no bench target named ...".
        """
        count, findings = _doc_target_findings(
            str(root), _declared_targets(self.workspace)
        )
        self.checked["doc-target"] += count
        for finding in findings:
            self.findings.setdefault(
                (
                    finding.file,
                    finding.line,
                    finding.kind,
                    finding.text,
                    finding.reason,
                ),
                finding,
            )


def _declared_targets(workspace: Workspace) -> dict[str, tuple[str, ...]]:
    """Every declared bench and example target name, keyed by kind."""
    return {
        kind: tuple(
            sorted({n for p in workspace.packages.values() for n in p.targets[kind]})
        )
        for kind in ("bench", "example")
    }


def _doc_target_findings(
    root_str: str, declared: dict[str, tuple[str, ...]]
) -> tuple[int, list[Finding]]:
    """Worker: documented target names that no workspace member declares."""
    root = Path(root_str)
    crates = root / "crates"
    if not crates.is_dir():
        return 0, []
    checked = 0
    findings: list[Finding] = []
    candidates = [str(path) for path in _rust_sources(crates)]
    # Reading every crate source is the whole cost of this rule and the marker
    # test drops almost all of them, so the reads run in workers and only the
    # few matching texts come back.
    for found in parallel_scan.ordered_map(_doc_target_markers, candidates, minimum=64):
        if found is None:
            continue
        path_str, text = found
        path = Path(path_str)
        for number, line in enumerate(text.splitlines(), 1):
            comment = RUST_COMMENT_RE.search(line)
            if comment is None:
                continue
            for match in DOC_TARGET_RE.finditer(comment.group(0)):
                kind, name = match.groups()
                checked += 1
                if name in declared[kind]:
                    continue
                findings.append(
                    Finding(
                        path.relative_to(root).as_posix(),
                        number,
                        "doc-target",
                        name,
                        f"`--{kind} {name}` in a usage comment matches no {kind} "
                        "target of any workspace member",
                        CONSEQUENCE["doc-target"],
                        "doc-target" in HEURISTIC_KINDS,
                    )
                )
    return checked, findings


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def _rust_sources(crates: Path) -> list[Path]:
    """Every crate source, without descending into a build-output ``target``.

    ``Path.rglob`` walks the excluded directories and then discards them, and it
    is the single largest fixed cost of this scan.
    """
    found: list[Path] = []
    for directory, children, files in os.walk(crates):
        children[:] = sorted(name for name in children if name != "target")
        found.extend(Path(directory) / name for name in files if name.endswith(".rs"))
    return sorted(found)


def _doc_target_markers(path_str: str) -> tuple[str, str] | None:
    """Worker: one source's text, when it documents a bench or example target."""
    path = Path(path_str)
    text = _text(path)
    if text is None or ("--bench" not in text and "--example" not in text):
        return None
    return path_str, text


def _text(path: Path) -> str | None:
    try:
        if path.stat().st_size > MAX_SOURCE_BYTES:
            return None
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None


def source_files(root: Path) -> list[Path]:
    files: list[Path] = sorted(p for p in root.glob("Dockerfile*") if p.is_file())
    # Workflows live at the repository root, above the workspace.
    workflows = repo_root_for(root) / ".github/workflows"
    if workflows.is_dir():
        files.extend(
            sorted(p for p in workflows.iterdir() if p.suffix in {".yml", ".yaml"})
        )
    tools = root / "tools"
    if tools.is_dir():
        files.extend(sorted(p for p in tools.glob("*.py") if p.resolve() != SELF))
    for tree in ("dev", "scripts"):
        base = root / tree
        if base.is_dir():
            files.extend(
                sorted(
                    p
                    for p in base.rglob("*")
                    if p.is_file()
                    and p.suffix not in SKIP_DEV_SUFFIXES
                    and "__pycache__" not in p.parts
                    and "node_modules" not in p.parts
                )
            )
    return files


def _file_commands(path_str: str) -> list[Command]:
    """Worker: the literal commands one non-Makefile source declares."""
    path = Path(path_str)
    text = _text(path)
    if text is None:
        return []
    if path.suffix == ".py":
        return python_commands(path, text)
    if path.name == "Makefile" or path.suffix == ".mk":
        return []
    return shell_commands(path, text)


def collect_commands(root: Path) -> list[Command]:
    commands = make_commands(makefile_family(root), root)
    makefiles: list[Path] = []
    parseable: list[str] = []
    for path in source_files(root):
        if path.name == "Makefile" or path.suffix == ".mk":
            makefiles.append(path)
        else:
            # The worker reads the file: the parent must not serialize this
            # I/O, and it is the only read of each file.
            parseable.append(str(path))
    commands.extend(make_commands(makefiles, root))
    for found in parallel_scan.ordered_map(_file_commands, parseable, minimum=8):
        commands.extend(found)
    return commands


def surface_rank(path: str) -> int:
    if path.startswith(".github/workflows/"):
        return 0
    if path == "Makefile" or path.endswith(".mk"):
        return 1
    if path.startswith(".cargo/") or path in {"Cargo.toml", "pyproject.toml"}:
        return 2
    if path.startswith("Dockerfile"):
        return 3
    if path.startswith("tools/"):
        return 3
    return 4


def danger_key(finding: Finding) -> tuple:
    return (
        0 if finding.consequence == "silent" else 1,
        surface_rank(finding.file),
        KIND_DANGER[finding.kind],
        finding.file,
        finding.line,
        finding.text,
    )


def scan(root: Path) -> tuple[list[Finding], dict[str, int]]:
    """Findings in stable order, plus how many selectors each rule examined."""
    workspace = load_workspace(root)
    checker = Checker(workspace)
    # The documented-target scan shares no input with command checking, so it
    # runs in a worker while the parent resolves selectors.
    doc_targets = parallel_scan.submit(
        _doc_target_findings, str(root), _declared_targets(workspace)
    )
    commands = collect_commands(root)
    if not commands:
        raise WorkspaceError(
            f"{root}: no automation commands scanned; refusing vacuous selector proof"
        )
    for command in commands:
        checker.check_command(command)
    checker.check_profiles(root / ".cargo/config.toml")
    checker.check_profiles(root / "Cargo.toml")
    checker.check_pyproject(root / "pyproject.toml")
    if doc_targets is None:
        checker.check_rust_doc_targets(root)
    else:
        count, findings = doc_targets.result()
        checker.checked["doc-target"] += count
        for finding in findings:
            checker.findings.setdefault(
                (
                    finding.file,
                    finding.line,
                    finding.kind,
                    finding.text,
                    finding.reason,
                ),
                finding,
            )
    checked = {kind: checker.checked[kind] for kind in KINDS}
    if not any(checked.values()):
        raise WorkspaceError(
            f"{root}: no package selectors examined; refusing vacuous selector proof"
        )
    findings = sorted(
        checker.findings.values(), key=lambda f: (f.file, f.line, f.kind, f.text)
    )
    return findings, checked


def check(root: Path) -> list[Finding]:
    return scan(root)[0]


def counts(findings: list[Finding]) -> dict[str, int]:
    found = Counter(f.kind for f in findings)
    return {kind: found[kind] for kind in KINDS}


def render_markdown(findings: list[Finding], checked: dict[str, int], top: int) -> str:
    out = ["# Package selector report", ""]
    out.append(
        "Generated by `python tools/check_package_selectors.py --markdown`. "
        "`suite` and `filter` findings come from a source-layout heuristic "
        "(module declarations in the selected target roots), not from compiled "
        "test listings."
    )
    out += ["", f"Total findings: {len(findings)}", "", "## Counts by kind", ""]
    out += [
        "| kind | findings | selectors checked | consequence when stale |",
        "| --- | ---: | ---: | --- |",
    ]
    for kind, count in counts(findings).items():
        out.append(f"| `{kind}` | {count} | {checked[kind]} | {CONSEQUENCE[kind]} |")
    ranked = sorted(findings, key=danger_key)[:top]
    out += ["", f"## Most dangerous ({len(ranked)})", ""]
    out.append(
        "Ranked silent-before-loud, then CI workflows, Makefile, Cargo config, "
        "tools, dev; then by kind."
    )
    out.append("")
    for number, finding in enumerate(ranked, 1):
        out.append(f"{number}. `{finding.render()}` ({finding.consequence})")
    out += ["", "## All findings", "", "```text"]
    out += [finding.render() for finding in findings]
    out += ["```", ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="print one line per finding (default); exit 1 on findings",
    )
    mode.add_argument("--json", action="store_true", help="emit a JSON report")
    mode.add_argument("--markdown", action="store_true", help="emit a Markdown report")
    parser.add_argument(
        "--top", type=int, default=10, help="ranked findings in the Markdown report"
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    parallel_scan.enable()
    try:
        findings, checked = scan(root)
    except WorkspaceError as error:
        print(f"check_package_selectors: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(
            json.dumps(
                {
                    "counts": counts(findings),
                    "checked": checked,
                    "findings": [asdict(f) for f in findings],
                    "ranked": [asdict(f) for f in sorted(findings, key=danger_key)],
                },
                indent=2,
            )
        )
    elif args.markdown:
        print(render_markdown(findings, checked, args.top))
    else:
        for finding in findings:
            print(finding.render())
        if findings:
            summary = ", ".join(f"{k}={v}" for k, v in counts(findings).items() if v)
            print(f"{len(findings)} stale selector(s): {summary}", file=sys.stderr)
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
