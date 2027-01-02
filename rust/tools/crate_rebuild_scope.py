#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Record the size and per-edit rebuild scope of every workspace crate.

This is a record of the crate ownership model, not a gate. It never fails because a number is large.

Authorities
    Cargo decides the workspace graph and the compiler decides which source
    files exist in a build. Nothing here walks ``mod`` declarations, resolves
    ``#[path]`` or parses a ``Cargo.toml`` by hand.

    Graph: ``cargo metadata --format-version 1 --no-deps`` (members, exclude,
    globs, the implicit root member, inherited and renamed dependencies,
    dependency kinds, source identity); ``--root`` must be the workspace root.
    A dependency is a workspace edge only when it is a path dependency whose
    directory is a member.

    Sources: the rustc dep-info (``.d``) of each unit, found beside the
    ``filenames`` of cargo's ``--message-format json`` ``compiler-artifact``
    messages. A unit's dep-info is identified exactly (never newest-by-mtime)
    and a missing one is a clear failure. Production files are the sources of
    the lib/bin/build-script units of the build command (so ``#[path]``, custom
    ``[lib]``/``[[bin]]`` paths, ``include!`` and macro-included modules are all
    covered); a test build contributes only its test and example units. Test-only
    files are the sources of test-target units minus the production set, plus
    ``tests/`` and ``benches/``. Examples count as production.

``static`` (default)
    ``--target-dir DIR`` runs ``cargo build`` and then ``cargo test --no-run``
    with ``--message-format json`` there (a warm directory makes that instant),
    reading the production dep-info before the test build, under a shared lock
    on the checkout so it never compiles a dynamic probe's marked leaf. Per
    member it reports production, test and uncompiled lines, test targets,
    direct dependencies and reverse closures, all excluding the crate itself.
    Every report records the measured revision: git HEAD and whether the tree
    was clean, or, without git, the ``--revision`` label (else ``unknown``,
    stated in the report header).

    ``build_rebuild_set``: crates recompiled by ``cargo build --workspace``,
    the reverse closure over declared normal and build dependencies. Optional
    and target-conditioned edges count whatever the features and platform, so
    it is an upper bound; ``unconditional_build_rebuild_set`` follows only the
    unconditional edges and is the lower bound.

    ``test_rebuild_set``: crates whose targets rebuild under
    ``cargo test --no-run``: the build closure plus the dev-dependents of the
    edited crate and of every crate in that closure. A dev-only dependent
    contributes only its own test targets.

``dynamic`` (needs cargo; run on remote capacity, never a workstation)
    Takes an exclusive ``flock`` on the checkout's workspace ``Cargo.toml``
    (whatever target or temp directory each run uses) for the whole run, so a
    second run on the same checkout fails instead of reading a half-edited leaf,
    and
    refuses a dirty tree (``git status --untracked-files=all``; a git that
    cannot say is also a refusal; no ``.git`` is accepted). Warm
    ``cargo build --workspace -v --message-format json``, resolve every
    production unit's dep-info immediately (before any test build), and with
    ``--tests`` also warm ``cargo test --no-run --workspace``. The leaf is
    chosen from the library's sources (else the production sources), never any
    unit's root file, a test-only file, one that declares child modules or one
    that does not open with an item (an ``include!``d expression);
    ``--edit-file CRATE=RELPATH`` must also be a
    production source. Before each probe the exact per-probe command (same
    ``-p`` set, same ``--tests``) is warmed so feature unification matches and
    the probe measures only the edit. The probe appends a trailing comment and
    an empty ``const _: () = ();`` item, rebuilds with ``-v``, records wall time
    and the crates that recompiled (``Compiling`` lines), checks the edited crate
    recompiled and that the set lies between the two build closures, then
    restores the file byte for byte and rebuilds once more (reconvergence) so
    the next probe starts warm. Both writes are given an mtime strictly after
    the preceding build, so coarse filesystem timestamps cannot hide them. The
    original mtime is never put back: another cargo or IDE may have compiled the
    marked bytes into a different target directory, and a current mtime forces
    that build to recompile from the restored source instead of trusting it.

    Any failed build, SIGTERM or SIGINT aborts the run with the leaf restored
    (signals are only recorded; cargo runs in its own process group, which is
    sent SIGTERM and then SIGKILL after a grace period, so no rustc outlives the
    run; the abort happens after the restore, so no signal can skip it) and a non-zero exit status. A SIGKILL
    cannot be handled and may leave the probe edit behind; restore it by hand.

Line counting
    A line counts when a real token touches it, so blank lines and ``//``,
    ``///``, ``//!`` and ``/* */`` (nested) lines are excluded. A small lexer
    handles line and nested block comments, char and byte literals, lifetimes,
    and normal, byte, C, raw and raw-byte strings with ``#`` delimiters.

    Inside a production file, the brace-matched body of an inline
    ``#[cfg(test)] mod x { ... }`` counts as test lines, as does one gated by
    ``cfg(all(...))`` with a bare ``test`` among its predicates (it compiles
    only under test). ``cfg(any(test, ...))`` and ``cfg(not(test))`` modules
    count as production. A cfg on anything else (a function, ``use``, impl,
    struct field, enum variant) is not classified and counts as production.
    Macro-generated code is not expanded. A file included by ``include_str!``
    from production code counts as production even if a test module also loads
    it. Files in a directory with its own ``Cargo.toml`` below a member are a
    separate package and are not counted into that member.

    Without test units for a crate (a dynamic run without ``--tests``, or a
    crate with no test unit) every ``.rs`` file of that crate the production
    build did not compile is counted as test, including feature- or
    platform-gated production files; with test units such a file is reported as
    ``uncompiled_lines`` instead. Each row's ``classification`` says which rule
    applied, and the report-level one is ``mixed`` when rows differ.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA = "crate-rebuild-scope/v1"
TEST_DIRS = ("tests", "benches")
SKIP_DIRS = {"target", ".git", "node_modules"}
CRATE_ROOTS = ("lib.rs", "main.rs")

COMPILING = re.compile(r"^\s*Compiling (\S+) v(\S+)")
UNIT_HASH = re.compile(r"(?<![0-9a-f])[0-9a-f]{16}(?![0-9a-f])")
HASH_SUFFIX = re.compile(r"-([0-9a-f]{16})$")
#: Kinds of a target that other crates link against (the crate's library).
LIB_KINDS = {"lib", "rlib", "dylib", "cdylib", "staticlib", "proc-macro"}
TERMINATION_SIGNALS = (signal.SIGTERM, signal.SIGINT)
#: Tokens that open a Rust item: a file starting with one is a module body.
ITEM_STARTS = {
    "pub", "use", "fn", "mod", "struct", "enum", "union", "impl", "trait",
    "const", "static", "type", "extern", "unsafe", "async", "macro_rules",
}  # fmt: skip


class AbortRun(RuntimeError):
    """A measurement could not be completed; the run stops with exit 1."""


class Interrupted(AbortRun):
    """SIGTERM or SIGINT arrived; unwinding restores the edited file."""


# --------------------------------------------------------------------------
# Rust lexer
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Token:
    kind: str  # ident, punct, str, char, lifetime, num
    text: str
    line: int
    end_line: int


def _is_ident_char(ch: str) -> bool:
    # `ch` may be an empty slice at end of input (e.g. a trailing `r#`).
    return bool(ch) and (ch.isalnum() or ch == "_" or ord(ch) > 127)


class _Lexer:
    def __init__(self, text: str) -> None:
        self.t = text
        self.i = 0
        self.line = 1
        self.out: list[Token] = []

    def run(self) -> list[Token]:
        while self.i < len(self.t):
            self._step()
        return self.out

    def _peek(self, offset: int = 0) -> str:
        j = self.i + offset
        return self.t[j] if j < len(self.t) else ""

    def _emit(self, kind: str, end: int) -> None:
        text = self.t[self.i : end]
        start_line = self.line
        self.line += text.count("\n")
        self.out.append(Token(kind, text, start_line, self.line))
        self.i = end

    def _skip(self, end: int) -> None:
        self.line += self.t.count("\n", self.i, end)
        self.i = end

    def _step(self) -> None:
        ch = self.t[self.i]
        if ch.isspace():
            self._skip(self.i + 1)
        elif self.t.startswith("//", self.i):
            end = self.t.find("\n", self.i)
            self._skip(len(self.t) if end < 0 else end)
        elif self.t.startswith("/*", self.i):
            self._skip(self._block_comment_end())
        elif ch == '"':
            self._emit("str", self._string_end(self.i))
        elif ch == "'":
            self._quote()
        elif ch.isdigit():
            self._emit("num", self._run_of(self.i, lambda c: c.isalnum() or c == "_"))
        elif _is_ident_char(ch):
            self._word()
        else:
            self._emit("punct", self.i + 1)

    def _run_of(self, start: int, pred) -> int:
        j = start
        while j < len(self.t) and pred(self.t[j]):
            j += 1
        return j

    def _block_comment_end(self) -> int:
        depth, j, n = 0, self.i, len(self.t)
        while j < n:
            if self.t.startswith("/*", j):
                depth += 1
                j += 2
            elif self.t.startswith("*/", j):
                depth -= 1
                j += 2
                if depth == 0:
                    return j
            else:
                j += 1
        return n

    def _string_end(self, quote: int) -> int:
        j, n = quote + 1, len(self.t)
        while j < n:
            if self.t[j] == "\\":
                j += 2
            elif self.t[j] == '"':
                return j + 1
            else:
                j += 1
        return n

    def _raw_string_end(self, start: int) -> int:
        """End of a raw string whose ``#``/quote run starts at ``start``, or -1."""
        j = start
        while j < len(self.t) and self.t[j] == "#":
            j += 1
        if j >= len(self.t) or self.t[j] != '"':
            return -1
        closer = '"' + "#" * (j - start)
        end = self.t.find(closer, j + 1)
        return len(self.t) if end < 0 else end + len(closer)

    def _char_end(self, quote: int) -> int:
        """End of a char literal opening at ``quote``, or -1 for a lifetime."""
        if self.t[quote + 1 : quote + 2] == "\\":
            end = self.t.find("'", quote + 3)
            return len(self.t) if end < 0 else end + 1
        if self.t[quote + 2 : quote + 3] == "'":
            return quote + 3
        return -1

    def _quote(self) -> None:
        end = self._char_end(self.i)
        if end > 0:
            self._emit("char", end)
        else:
            self._emit("lifetime", self._run_of(self.i + 1, _is_ident_char))

    def _word(self) -> None:
        end = self._run_of(self.i, _is_ident_char)
        word, nxt = self.t[self.i : end], self.t[end : end + 1]
        if word in ("r", "br", "cr") and nxt in ('"', "#"):
            raw_end = self._raw_string_end(end)
            if raw_end > 0:
                self._emit("str", raw_end)
                return
            if word == "r" and nxt == "#" and _is_ident_char(self.t[end + 1 : end + 2]):
                self._emit("ident", self._run_of(end + 1, _is_ident_char))
                return
        elif word in ("b", "c") and nxt == '"':
            self._emit("str", self._string_end(end))
            return
        elif word == "b" and nxt == "'" and self._char_end(end) > 0:
            self._emit("char", self._char_end(end))
            return
        self._emit("ident", end)


def tokenize(text: str) -> list[Token]:
    return _Lexer(text).run()


# --------------------------------------------------------------------------
# Inline test modules
# --------------------------------------------------------------------------


@dataclass
class _Frame:
    test: bool
    start_line: int
    open_depth: int
    parent_test: bool


@dataclass
class Structure:
    code_lines: set[int] = field(default_factory=set)
    test_ranges: list[tuple[int, int]] = field(default_factory=list)
    declares_modules: bool = False
    #: The file opens with an item (or is empty), so appending an item is valid.
    #: A file spliced in by ``include!`` as an expression does not.
    accepts_items: bool = True


class _Scanner:
    """Finds inline ``#[cfg(test)] mod x { ... }`` bodies by brace matching."""

    def __init__(self, tokens: list[Token]) -> None:
        self.tok = tokens
        self.i = 0
        self.depth = 0
        self.frames: list[_Frame] = []
        self.result = Structure()

    def run(self) -> Structure:
        for token in self.tok:
            self.result.code_lines.update(range(token.line, token.end_line + 1))
        self.result.accepts_items = _opens_with_item(self.tok)
        while self.i < len(self.tok):
            self._step()
        return self.result

    def _text(self, j: int) -> str:
        return self.tok[j].text if j < len(self.tok) else ""

    def _step(self) -> None:
        text = self._text(self.i)
        if text == "#":
            self._attributes()
        elif text == "mod" and self.tok[self.i].kind == "ident":
            self._module(cfg_test=False, start_line=self.tok[self.i].line)
        elif self._macro_input():
            pass
        elif text == "{":
            self.depth += 1
            self.i += 1
        elif text == "}":
            self._close()
        else:
            self.i += 1

    def _macro_input(self) -> bool:
        """Skip a macro invocation's balanced input (``name!(...)``).

        Macro input is a token tree, not items: an apparent ``#[cfg(test)] mod``
        inside ``stringify!(...)`` is not a test module. Its lines still count.
        """
        tok = self.tok[self.i]
        opener = self._text(self.i + 2)
        if tok.kind != "ident" or self._text(self.i + 1) != "!":
            return False
        closer = {"(": ")", "[": "]", "{": "}"}.get(opener)
        if closer is None:
            return False
        self.i = self._matching(self.i + 2, opener, closer)
        return True

    def _close(self) -> None:
        self.depth -= 1
        if self.frames and self.frames[-1].open_depth == self.depth:
            frame = self.frames.pop()
            if frame.test and not frame.parent_test:
                end = self.tok[self.i].end_line
                self.result.test_ranges.append((frame.start_line, end))
        self.i += 1

    def _matching(self, open_index: int, opener: str, closer: str) -> int:
        depth, j = 0, open_index
        while j < len(self.tok):
            depth += {opener: 1, closer: -1}.get(self._text(j), 0)
            j += 1
            if depth == 0:
                break
        return j

    def _attributes(self) -> None:
        cfg_test = False
        # Inner attributes (`#![...]`) apply to the enclosing item, so only the
        # first outer attribute can start a test module's range.
        start_line: int | None = None
        origin = self.i
        while self._text(self.i) == "#":
            j = self.i + 1
            inner = self._text(j) == "!"
            j += 1 if inner else 0
            if self._text(j) != "[":
                break
            end = self._matching(j, "[", "]")
            if not inner:
                if start_line is None:
                    start_line = self.tok[self.i].line
                cfg_test = cfg_test or _is_cfg_test(self.tok[j + 1 : end - 1])
            self.i = end
        if self.i == origin:
            self.i += 1  # a lone `#` that does not open an attribute
            return
        self._skip_visibility()
        if self._text(self.i) == "mod":
            line = self.tok[self.i].line if start_line is None else start_line
            self._module(cfg_test=cfg_test, start_line=line)

    def _skip_visibility(self) -> None:
        if self._text(self.i) == "pub":
            self.i += 1
            if self._text(self.i) == "(":
                self.i = self._matching(self.i, "(", ")")

    def _module(self, *, cfg_test: bool, start_line: int) -> None:
        name, after = self._text(self.i + 1), self._text(self.i + 2)
        if after not in (";", "{") or not name:
            self.i += 1
            return
        if after == ";":
            self.result.declares_modules = True
        else:
            parent_test = bool(self.frames) and self.frames[-1].test
            test = parent_test or cfg_test
            frame = _Frame(test, start_line, self.depth, parent_test)
            self.frames.append(frame)
            self.depth += 1
        self.i += 3


#: Keywords that also open an expression block (`const {`, `unsafe {`,
#: `async {` / `async move {`), valid only where an expression is expected.
_BLOCK_KEYWORDS = {"const", "unsafe", "async"}


def _opens_with_item(tokens: list[Token]) -> bool:
    """Whether the first token starts an item, so appending an item is valid."""
    if not tokens:
        return True
    first = tokens[0]
    if first.kind == "ident" and first.text in _BLOCK_KEYWORDS:
        second = tokens[1].text if len(tokens) > 1 else ""
        return second not in ("{", "move")
    return (first.kind == "ident" and first.text in ITEM_STARTS) or first.text == "#"


def _is_cfg_test(attr: list[Token]) -> bool:
    """``cfg(test)``, or ``cfg(all(...))`` requiring a bare ``test``."""
    texts = [t.text for t in attr]
    if texts[:2] != ["cfg", "("] or texts[-1:] != [")"]:
        return False
    return _requires_test(texts[2:-1])


def _requires_test(predicate: list[str]) -> bool:
    """Whether a cfg predicate holds only when ``test`` is set.

    ``test`` and ``all(..., test, ...)`` (recursively) do; ``any(...)`` and
    ``not(...)`` do not, since they can hold without ``test``.
    """
    if predicate == ["test"]:
        return True
    if predicate[:2] != ["all", "("] or predicate[-1:] != [")"]:
        return False
    return any(_requires_test(arg) for arg in _cfg_args(predicate[2:-1]))


def _cfg_args(tokens: list[str]) -> list[list[str]]:
    """Split a cfg argument list on its top-level commas."""
    args, current, depth = [], [], 0
    for text in tokens:
        if text == "," and depth == 0:
            args.append(current)
            current = []
            continue
        depth += {"(": 1, ")": -1}.get(text, 0)
        current.append(text)
    if current:
        args.append(current)
    return args


def analyze_source(text: str) -> Structure:
    return _Scanner(tokenize(text)).run()


_STRUCTURES: dict[tuple[Path, int, int], Structure] = {}


def read_structure(path: Path) -> Structure:
    """Analyse a file, memoised on its identity so a rescan is free."""
    stat = path.stat()
    key = (path, stat.st_mtime_ns, stat.st_size)
    if key not in _STRUCTURES:
        text = path.read_text(encoding="utf-8", errors="replace")
        _STRUCTURES[key] = analyze_source(text)
    return _STRUCTURES[key]


def count_structure(structure: Structure, *, all_test: bool) -> tuple[int, int]:
    """``(production, test)`` counted lines of one analysed file."""
    if all_test:
        return 0, len(structure.code_lines)
    test = sum(
        1
        for line in structure.code_lines
        if any(lo <= line <= hi for lo, hi in structure.test_ranges)
    )
    return len(structure.code_lines) - test, test


def count_source(text: str) -> tuple[int, int]:
    """``(production, test)`` for one source text in isolation."""
    return count_structure(analyze_source(text), all_test=False)


# --------------------------------------------------------------------------
# Workspace graph from cargo metadata
# --------------------------------------------------------------------------


@dataclass
class Crate:
    name: str
    path: str
    directory: Path
    test_targets: int
    normal_deps: set[str] = field(default_factory=set)
    dev_deps: set[str] = field(default_factory=set)
    #: Normal/build edges that only some builds activate: optional or
    #: target-conditioned dependencies (a subset of ``normal_deps``).
    conditional_deps: set[str] = field(default_factory=set)


def run_cargo_metadata(root: Path) -> dict:
    if shutil.which("cargo") is None:
        raise AbortRun("cargo is not on PATH")
    proc = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--no-deps"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AbortRun(f"cargo metadata failed: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def load_metadata(root: Path) -> dict:
    """Metadata must describe ``root`` itself: Cargo reports the workspace it
    finds, and a ``--root`` that is not that directory would silently re-root
    every member to a path that does not exist.
    """
    metadata = run_cargo_metadata(root)
    workspace = Path(metadata["workspace_root"]).resolve()
    if workspace != root:
        raise AbortRun(
            f"--root {root} is not the workspace root {workspace}; "
            f"pass --root {workspace}"
        )
    return metadata


def _local(root: Path, workspace_root: str, absolute: str) -> Path:
    """Re-root a path from the metadata's machine onto ``root``."""
    return root / Path(absolute).relative_to(workspace_root)


def load_crates(root: Path, metadata: dict) -> dict[str, Crate]:
    workspace_root = metadata["workspace_root"]
    members = set(metadata["workspace_members"])
    by_dir: dict[str, str] = {}
    crates: dict[str, Crate] = {}
    for pkg in metadata["packages"]:
        if pkg["id"] not in members:
            continue
        manifest_dir = str(Path(pkg["manifest_path"]).parent)
        directory = _local(root, workspace_root, manifest_dir)
        tests = sum(1 for t in pkg["targets"] if "test" in t["kind"])
        crates[pkg["name"]] = Crate(
            pkg["name"], directory.relative_to(root).as_posix(), directory, tests
        )
        by_dir[manifest_dir] = pkg["name"]
    for pkg in metadata["packages"]:
        if pkg["id"] in members:
            _add_edges(crates[pkg["name"]], pkg, by_dir)
    return crates


def _add_edges(crate: Crate, pkg: dict, by_dir: dict[str, str]) -> None:
    conditional: set[str] = set()
    unconditional: set[str] = set()
    for dep in pkg["dependencies"]:
        target = by_dir.get(dep.get("path") or "")
        if target is None or target == crate.name:
            continue
        if dep.get("kind") == "dev":
            crate.dev_deps.add(target)
            continue
        crate.normal_deps.add(target)
        is_conditional = dep.get("optional") or dep.get("target")
        (conditional if is_conditional else unconditional).add(target)
    # One unconditional declaration keeps the edge active in every build.
    crate.conditional_deps |= conditional - unconditional


def _reverse(
    crates: dict[str, Crate], *, dev: bool, conditional: bool = True
) -> dict[str, set[str]]:
    reverse: dict[str, set[str]] = {name: set() for name in crates}
    for crate in crates.values():
        deps = crate.dev_deps if dev else crate.normal_deps
        if not conditional:
            deps = deps - crate.conditional_deps
        for dep in deps:
            reverse[dep].add(crate.name)
    return reverse


def build_closure(
    crates: dict[str, Crate], target: str, *, conditional: bool = True
) -> list[str]:
    """Crates recompiled by ``cargo build`` when ``target`` changes.

    The graph is the declared one (``cargo metadata --no-deps``), so by default
    an optional or target-conditioned edge counts whether or not the measured
    features and platform activate it: the set is an upper bound. With
    ``conditional=False`` only unconditional edges are followed: a lower bound.
    """
    reverse = _reverse(crates, dev=False, conditional=conditional)
    seen: set[str] = set()
    stack = [target]
    while stack:
        for parent in reverse[stack.pop()]:
            if parent not in seen and parent != target:
                seen.add(parent)
                stack.append(parent)
    return sorted(seen)


def rebuild_closure_with_tests(crates: dict[str, Crate], target: str) -> list[str]:
    """Crates whose test targets rebuild: the build closure plus dev-dependents.

    A dev-only dependent adds only itself, never its normal reverse deps.
    """
    built = set(build_closure(crates, target))
    dev_reverse = _reverse(crates, dev=True)
    result = set(built)
    for name in built | {target}:
        result |= dev_reverse[name]
    result.discard(target)
    return sorted(result)


# --------------------------------------------------------------------------
# Compiler artifacts: which source files each unit compiled
# --------------------------------------------------------------------------


@dataclass
class UnitSources:
    production: set[Path] = field(default_factory=set)
    test: set[Path] = field(default_factory=set)
    example: set[Path] = field(default_factory=set)
    test_units: int = 0
    #: Every unit's root source (``target.src_path``): never a probe leaf.
    roots: set[Path] = field(default_factory=set)
    #: Sources of the crate's library unit, which its dependents link.
    lib: set[Path] = field(default_factory=set)


def merge_units(
    left: dict[str, UnitSources], right: dict[str, UnitSources]
) -> dict[str, UnitSources]:
    merged: dict[str, UnitSources] = {}
    for name in sorted(set(left) | set(right)):
        a, b = left.get(name, UnitSources()), right.get(name, UnitSources())
        merged[name] = UnitSources(
            a.production | b.production,
            a.test | b.test,
            a.example | b.example,
            a.test_units + b.test_units,
            a.roots | b.roots,
            a.lib | b.lib,
        )
    return merged


def parse_cargo_output(output: str) -> list[str]:
    """Package names cargo compiled (``Compiling`` lines), in order, once each."""
    compiled: list[str] = []
    for line in output.splitlines():
        match = COMPILING.match(line)
        if match and match.group(1) not in compiled:
            compiled.append(match.group(1))
    return compiled


def dep_info_sources(text: str) -> list[str]:
    """Source paths from the first rule of a rustc dep-info (``.d``) file."""
    line = text.split("\n", 1)[0]
    words = [w.replace("\\ ", " ") for w in re.split(r"(?<!\\) +", line) if w]
    for index, word in enumerate(words):
        if word.endswith(":"):
            return words[index + 1 :]
    return []


def _dep_info_candidates(unit: dict) -> list[Path]:
    """Dep-info beside the unit's reported outputs (uplifted or hashed)."""
    paths = [Path(name) for name in unit.get("filenames", [])]
    if unit.get("executable"):
        exe = Path(unit["executable"])
        paths += [exe, exe.with_name(exe.name.replace("-", "_"))]
    found = []
    for path in paths:
        found.append(path.with_name(path.name + ".d"))
        found.append(path.with_suffix(".d"))
        if path.name.startswith("lib"):
            found.append(path.with_name(path.name[3:]).with_suffix(".d"))
    return found


def _profile_dir(path: Path) -> Path | None:
    """Nearest ancestor holding a ``deps`` or ``build`` directory."""
    for parent in path.parents:
        if (parent / "deps").is_dir() or (parent / "build").is_dir():
            return parent
    return None


def _unit_hashes(unit: dict) -> set[str]:
    """The 16-hex unit hashes named by the unit's own output paths."""
    hashes: set[str] = set()
    for name in unit.get("filenames", []):
        path = Path(name)
        hashes.update(UNIT_HASH.findall(path.name))
        for parent in path.parents:
            if UNIT_HASH.fullmatch(parent.name):
                hashes.add(parent.name)  # split build-dir layout: build/<pkg>/<hash>
            elif match := HASH_SUFFIX.search(parent.name):
                hashes.add(match.group(1))  # classic build script: build/<pkg>-<hash>
    return hashes


def _hashed_dep_info(unit: dict) -> Path | None:
    """The ``.d`` carrying this exact unit's hash, in either layout."""
    for name in unit.get("filenames", []):
        profile = _profile_dir(Path(name))
        if profile is None:
            continue
        for unit_hash in sorted(_unit_hashes(unit)):
            hits = {*(profile / "deps").glob(f"*-{unit_hash}.d")}
            hits |= {*(profile / "build").glob(f"*/{unit_hash}/out/*.d")}
            hits |= {*(profile / "build").glob(f"*/{unit_hash}/*.d")}
            hits |= {*(profile / "build").glob(f"*-{unit_hash}/*.d")}
            if hits:
                return sorted(hits)[0]
    return None


def _unit_dep_info(unit: dict) -> Path | None:
    """Exact dep-info for one compiler-artifact unit, or ``None``.

    A dep-info named by the unit's own hash wins over an uplifted one: a later
    feature-distinct unit of the same target may replace the uplifted file.
    """
    hashed = _hashed_dep_info(unit)
    if hashed is not None:
        return hashed
    for candidate in _dep_info_candidates(unit):
        if candidate.is_file():
            return candidate
    return None


def _json_line(line: str) -> dict:
    try:
        value = json.loads(line)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def unit_class(message: dict) -> str:
    """``test``, ``example`` or ``production`` for a compiler-artifact."""
    kinds = message.get("target", {}).get("kind", [])
    if message.get("profile", {}).get("test") or {"test", "bench"} & set(kinds):
        return "test"
    return "example" if "example" in kinds else "production"


def _unit_files(message: dict, crate: Crate, root: Path) -> set[Path]:
    files = {Path(message.get("target", {}).get("src_path", ""))}
    info = _unit_dep_info(message)
    if info is None:
        target = message.get("target", {}).get("name")
        raise AbortRun(
            f"no dep-info found for unit {target!r} of {crate.name}; build the "
            "workspace in that target directory first"
        )
    words = dep_info_sources(info.read_text(encoding="utf-8", errors="replace"))
    files |= {root / word for word in words}
    crate_dir = crate.directory.resolve()
    resolved = {p.resolve() for p in files if p.suffix == ".rs" and p.is_file()}
    return {p for p in resolved if crate_dir in p.parents}


def collect_unit_sources(
    cargo_json: str,
    crates: dict[str, Crate],
    root: Path,
    *,
    classes: frozenset[str] = frozenset({"production", "test", "example"}),
) -> dict[str, UnitSources]:
    """Per-crate source sets from cargo's ``--message-format json`` output.

    dep-info lists workspace sources relative to the workspace root, so
    relative entries resolve against ``root``, never the working directory.
    Only units of the given ``classes`` are read: a test build's non-test
    library units are dependencies of its test targets, possibly feature-
    distinct, and are not the production build's units.
    """
    by_manifest = {str(c.directory / "Cargo.toml"): c.name for c in crates.values()}
    units: dict[str, UnitSources] = {}
    for line in cargo_json.splitlines():
        message = _json_line(line)
        if message.get("reason") != "compiler-artifact":
            continue
        manifest = message.get("manifest_path", "")
        name = by_manifest.get(manifest)
        if name is None:
            continue
        cls = unit_class(message)
        if cls not in classes:
            continue
        sources = units.setdefault(name, UnitSources())
        files = _unit_files(message, crates[name], root)
        target = message.get("target", {})
        sources.roots.add(Path(target.get("src_path", "")).resolve())
        if cls == "test":
            sources.test |= files
            sources.test_units += 1
        elif cls == "example":
            sources.example |= files
        else:
            sources.production |= files
            if LIB_KINDS & set(target.get("kind", [])):
                sources.lib |= files
    return units


def cargo_json_in(
    root: Path, target_dir: Path, cargo_args: list[str], command: list[str]
) -> str:
    """Run one artifact-emitting build in a (warm) target directory."""
    if shutil.which("cargo") is None:
        raise AbortRun("--target-dir needs cargo on PATH")
    env = dict(os.environ, CARGO_TERM_COLOR="never", CARGO_TARGET_DIR=str(target_dir))
    full = ["cargo", *command, "--message-format", "json", *cargo_args]
    proc = subprocess.run(
        full, cwd=root, env=env, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise AbortRun(f"{' '.join(full)} exited {proc.returncode}")
    return proc.stdout


def pick_leaf_file(crate: Crate, units: UnitSources) -> Path | None:
    """Smallest production ``src`` file that is no unit's root and has no child mods.

    The library's sources are preferred when the crate has a library: an edit
    there invalidates what dependents link, while a file compiled only by a
    binary recompiles that binary alone.
    """
    src = (crate.directory / "src").resolve()
    best: tuple[int, str, Path] | None = None
    for path in sorted(units.lib or units.production):
        if (
            path in units.roots
            or path.name in (*CRATE_ROOTS, "mod.rs")
            or src not in path.parents
        ):
            continue
        structure = read_structure(path)
        if (
            structure.declares_modules
            or not structure.accepts_items
            or len(structure.code_lines) < 5
        ):
            continue
        key = (len(structure.code_lines), path.as_posix(), path)
        best = min(best, key) if best else key
    return best[2] if best else None


# --------------------------------------------------------------------------
# Crate line counts
# --------------------------------------------------------------------------


def _rs_files(root: Path) -> list[Path]:
    """Rust sources under a crate, not descending into nested package roots.

    A directory with its own ``Cargo.toml`` is a separate package (possibly its
    own workspace), so it is not part of the member being measured.
    """
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in SKIP_DIRS and not Path(dirpath, d, "Cargo.toml").is_file()
        )
        found.extend(Path(dirpath, f) for f in sorted(filenames) if f.endswith(".rs"))
    return sorted(found)


def classify_file(relative: Path, resolved: Path, units: UnitSources) -> str:
    """``production``, ``test`` or ``uncompiled`` for one file of a crate."""
    top = relative.parts[0]
    if top in TEST_DIRS:
        return "test"
    if resolved in units.production or resolved in units.example or top == "examples":
        return "production"
    if resolved in units.test:
        return "test"
    return "uncompiled" if units.test_units else "test"


def count_crate_lines(crate: Crate, units: UnitSources) -> dict[str, int]:
    files = _rs_files(crate.directory)
    totals = {"production": 0, "test": 0, "uncompiled": 0}
    for path in files:
        cls = classify_file(path.relative_to(crate.directory), path.resolve(), units)
        structure = read_structure(path)
        if cls == "production":
            prod, tst = count_structure(structure, all_test=False)
            totals["production"] += prod
            totals["test"] += tst
        else:
            totals[cls] += len(structure.code_lines)
    return {
        "production_lines": totals["production"],
        "test_lines": totals["test"],
        "uncompiled_lines": totals["uncompiled"],
        "total_lines": sum(totals.values()),
        "rs_files": len(files),
    }


def static_report(root: Path, metadata: dict, units: dict[str, UnitSources]) -> dict:
    crates = load_crates(root, metadata)
    missing = sorted(set(crates) - set(units))
    if missing:
        raise AbortRun(f"no compiler artifacts for: {', '.join(missing)}")
    rows = {}
    for name in sorted(crates):
        crate = crates[name]
        rows[name] = {
            "path": crate.path,
            **count_crate_lines(crate, units[name]),
            "classification": (
                "test-units" if units[name].test_units else "remaining-as-test"
            ),
            "test_targets": crate.test_targets,
            "test_units": units[name].test_units,
            "direct_dependencies": sorted(crate.normal_deps),
            "direct_conditional_dependencies": sorted(crate.conditional_deps),
            "direct_dev_dependencies": sorted(crate.dev_deps - crate.normal_deps),
            "build_rebuild_set": build_closure(crates, name),
            "unconditional_build_rebuild_set": build_closure(
                crates, name, conditional=False
            ),
            "test_rebuild_set": rebuild_closure_with_tests(crates, name),
        }
    kinds = {row["classification"] for row in rows.values()}
    classification = kinds.pop() if len(kinds) == 1 else "mixed"
    return {"schema": SCHEMA, "classification": classification, "crates": rows}


# --------------------------------------------------------------------------
# Dynamic measurement
# --------------------------------------------------------------------------


@dataclass
class CargoResult:
    wall: float
    stdout: str
    stderr: str
    code: int


#: Seconds a terminated cargo gets to exit before it is killed.
TERMINATE_GRACE = 10.0


#: POSIX: cargo runs in its own session, so its whole process group (cargo and
#: every rustc it spawned) can be stopped together. Ctrl-C from the terminal no
#: longer reaches that group directly; the tool's own handler records it and
#: ``stop_process`` forwards the termination to the group.
_OWN_GROUP = os.name == "posix"


def _signal_group(proc: subprocess.Popen, sig: int) -> None:
    # A new session's group id is its leader's pid; an empty group is done.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, sig)


def _reap_after_kill(proc: subprocess.Popen) -> None:
    """Reap a killed ``proc`` without waiting on its output pipes forever.

    A process that left cargo's group (for example a ``setsid`` wrapper) can
    still hold the stdout/stderr pipes open, so an unbounded ``communicate``
    could block the caller before it restores the probed source file. Drain
    for a bounded time, then close our pipe ends and reap the killed process.
    """
    try:
        proc.communicate(timeout=TERMINATE_GRACE)
    except subprocess.TimeoutExpired:
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                with contextlib.suppress(OSError):
                    pipe.close()
        proc.wait()


def stop_process(proc: subprocess.Popen) -> None:
    """Stop ``proc`` and, on POSIX, every process in its group.

    SIGTERM first; after the grace period (cargo exited, or not) SIGKILL the
    group, so no rustc child keeps writing to the target directory. Every wait
    is bounded, so a stray pipe holder cannot block the source restore.
    """
    if not _OWN_GROUP:  # pragma: no cover - dynamic mode is POSIX only
        proc.terminate()
        try:
            proc.communicate(timeout=TERMINATE_GRACE)
        except subprocess.TimeoutExpired:
            proc.kill()
            _reap_after_kill(proc)
        return
    _signal_group(proc, signal.SIGTERM)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.communicate(timeout=TERMINATE_GRACE)
    _signal_group(proc, signal.SIGKILL)
    _reap_after_kill(proc)


@dataclass
class Runner:
    root: Path
    cargo_args: list[str]
    tests: bool
    log_dir: Path | None

    def cargo(self, label: str, args: list[str]) -> CargoResult:
        """Run cargo; a recorded termination signal stops it and aborts."""
        check_interrupt()
        env = dict(os.environ, CARGO_TERM_COLOR="never")
        started = time.perf_counter()
        proc = subprocess.Popen(
            ["cargo", *args, *self.cargo_args],
            cwd=self.root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=_OWN_GROUP,
        )
        while True:
            try:
                stdout, stderr = proc.communicate(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                if _PENDING:
                    stop_process(proc)
                    check_interrupt()
        # A signal that landed as cargo finished must not be lost either.
        check_interrupt()
        result = CargoResult(
            time.perf_counter() - started, stdout, stderr, proc.returncode
        )
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            (self.log_dir / f"{label}.log").write_text(
                stderr + stdout, encoding="utf-8"
            )
        return result

    def checked(self, label: str, args: list[str]) -> CargoResult:
        result = self.cargo(label, args)
        if result.code != 0:
            raise AbortRun(f"cargo {' '.join(args)} exited {result.code}")
        return result

    def steps(self, dependents: list[str]) -> list[list[str]]:
        """The exact commands one probe runs (also what is warmed first)."""
        steps = [["build", "--workspace", "-v"]]
        if self.tests and dependents:
            packages = [arg for name in dependents for arg in ("-p", name)]
            steps.append(["test", "--no-run", "-v", *packages])
        return steps

    def run_steps(self, label: str, dependents: list[str]) -> dict:
        wall, compiled = 0.0, []
        for index, args in enumerate(self.steps(dependents)):
            result = self.checked(f"{label}-{index}", args)
            wall += result.wall
            for name in parse_cargo_output(result.stderr):
                if name not in compiled:
                    compiled.append(name)
        return {"wall_seconds": round(wall, 2), "recompiled": compiled}

    def warm(self, crates: dict[str, Crate]) -> dict:
        """Warm the workspace and read every unit's sources.

        The production units' dep-info is resolved before any test build runs,
        and by exact unit identity, so a later test-profile unit of the same
        crate cannot substitute its source set.
        """
        build = self.checked(
            "warm-build",
            ["build", "--workspace", "-v", "--message-format", "json"],
        )
        units = collect_unit_sources(build.stdout, crates, self.root)
        wall = build.wall
        if self.tests:
            test = self.checked(
                "warm-test",
                ["test", "--no-run", "--workspace", "-v"]
                + ["--message-format", "json"],
            )
            tested = collect_unit_sources(
                test.stdout, crates, self.root, classes=frozenset({"test", "example"})
            )
            units = merge_units(units, tested)
            wall = wall + test.wall
        return {"units": units, "wall_seconds": round(wall, 2)}


def touch_after(path: Path, instant_ns: int, *, budget: float = 10.0) -> None:
    """Make ``path``'s mtime strictly later than ``instant_ns``.

    Cargo treats a source as changed only when its mtime is newer than the
    unit's dep-info, which is written when a build finishes. On a filesystem
    with coarse timestamps a write in the same tick would look unchanged, so
    the file is re-touched until its recorded mtime is past the instant.
    """
    delay, deadline = 0.01, time.monotonic() + budget
    while path.stat().st_mtime_ns <= instant_ns:
        if time.monotonic() > deadline:
            raise AbortRun(f"could not give {path} a timestamp after the last build")
        time.sleep(delay)
        os.utime(path)
        delay = min(delay * 2, 1.0)


def measure_edit(runner: Runner, name: str, leaf: Path, dependents: list[str]) -> dict:
    """Edit ``leaf``, rebuild and record, then restore it exactly.

    The restored file keeps a current mtime. A failed edit build, a failed
    reconvergence or a termination signal restores the content and aborts.
    """
    original = leaf.read_bytes()
    # An item rather than a bare comment, so the edit reaches the compiler's
    # item tree instead of only the lexer (a comment-only edit understates the
    # rebuild cost under incremental compilation).
    marker = f"\n// crate-rebuild-scope probe {name}\nconst _: () = ();\n".encode()
    try:
        before_edit = time.time_ns()
        leaf.write_bytes(original + marker)
        touch_after(leaf, before_edit)
        measured = runner.run_steps(f"edit-{name}", dependents)
    finally:
        # Under `terminate_as_abort` a signal is only recorded, so nothing can
        # interrupt this restore; the run aborts at the checkpoint below.
        built = time.time_ns()
        leaf.write_bytes(original)
        if leaf.read_bytes() != original:
            raise SystemExit(f"FATAL: failed to restore {leaf}")
        touch_after(leaf, built)
    check_interrupt()
    # The restored file keeps its current mtime (see the module docstring);
    # rebuild from it so the next probe starts from a warm, restored build.
    runner.run_steps(f"reconverge-{name}", dependents)
    check_interrupt()
    return measured


@contextlib.contextmanager
def exclusive_lock(path: Path, *, shared: bool = False) -> Iterator[None]:
    """Hold a ``flock`` on the checkout for the whole run, or fail at once.

    Dynamic runs hold it exclusively while they may edit a leaf; static builds
    hold it shared, so they never compile a probe-marked leaf into their target
    directory but can run alongside each other.
    """
    try:
        import fcntl
    except ImportError:  # pragma: no cover - POSIX only
        fcntl = None
    if fcntl is None:  # pragma: no cover - POSIX only
        if not shared:
            raise AbortRun("dynamic mode needs POSIX flock")
        yield  # no dynamic run (POSIX only) can hold the checkout here
        return
    mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
    with path.open("rb") as handle:
        try:
            fcntl.flock(handle, mode | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise AbortRun(f"another run holds the lock {path}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


#: Termination signals received under ``terminate_as_abort``, oldest first.
_PENDING: list[int] = []


def _record_signal(signum: int, _frame) -> None:
    _PENDING.append(signum)


def check_interrupt() -> None:
    """Abort at a safe point if a termination signal has been recorded.

    Raising consumes the recorded signals: the abort is already propagating.
    """
    if _PENDING:
        signum = _PENDING[0]
        _PENDING.clear()
        raise Interrupted(f"interrupted by signal {signum}")


@contextlib.contextmanager
def terminate_as_abort() -> Iterator[None]:
    """Record SIGTERM/SIGINT instead of raising wherever they land.

    The run aborts with ``Interrupted`` at its next checkpoint: a running cargo
    is terminated, and an edited leaf is restored before the abort, so a signal
    can never skip the restore.
    """
    _PENDING.clear()
    previous = {sig: signal.signal(sig, _record_signal) for sig in TERMINATION_SIGNALS}
    try:
        yield
        check_interrupt()  # a signal recorded after the last checkpoint
    finally:
        for sig, old in previous.items():
            signal.signal(sig, old)
        _PENDING.clear()


def git_state(root: Path) -> str:
    """``clean`` or ``absent`` (no ``.git`` at or above ``root``); else aborts.

    The worktree is discovered from ``root``, so a Cargo workspace nested below
    the git root is still checked; only the workspace's own paths count.
    """
    # A `.git` directory or file (linked worktree) in the workspace or any
    # ancestor marks a worktree; if git cannot then verify it, that is not
    # `absent` but unverifiable, and the run refuses.
    has_dot_git = any((d / ".git").exists() for d in (root, *root.parents))
    if shutil.which("git") is None:
        if has_dot_git:
            raise AbortRun(
                "cannot establish cleanliness: .git exists but git is missing"
            )
        return "absent"
    inside = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if inside.returncode != 0 or inside.stdout.strip() != "true":
        if has_dot_git:
            raise AbortRun(
                f"cannot establish cleanliness: git rev-parse failed: {inside.stderr}"
            )
        return "absent"
    proc = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", "."],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AbortRun(
            f"cannot establish cleanliness: git status failed: {proc.stderr}"
        )
    if proc.stdout.strip():
        raise AbortRun("refusing to run: the working tree is dirty")
    return "clean"


def source_revision(root: Path, label: str | None) -> dict:
    """The revision the numbers describe, for the record.

    From git when ``root`` is in a worktree: HEAD and whether the workspace's
    paths were clean. Inside a worktree (a ``.git`` at or above ``root``) whose
    HEAD git cannot read: ``unverified``. Without git, the caller's
    ``--revision`` label, or ``unknown`` when none was given. ``run`` warns on
    stderr for both of the last two.
    """
    in_worktree = any((d / ".git").exists() for d in (root, *root.parents))
    if shutil.which("git") is not None:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if head.returncode == 0:
            status = subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=all", "--", "."],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            )
            if status.returncode != 0:
                tree = "unknown"
            else:
                tree = "dirty" if status.stdout.strip() else "clean"
            return {"source": "git", "head": head.stdout.strip(), "tree": tree}
    if in_worktree:
        return {"source": "unverified", "head": "unverified", "tree": "unknown"}
    if label:
        return {"source": "label", "head": label, "tree": "unknown"}
    return {"source": "unknown", "head": "unknown", "tree": "unknown"}


def parse_overrides(items: list[str], selected: list[str]) -> dict[str, str]:
    """Parse ``--edit-file CRATE=RELPATH``; reject malformed and unused keys."""
    overrides: dict[str, str] = {}
    for item in items:
        crate, sep, relpath = item.partition("=")
        if not sep or not crate or not relpath:
            raise AbortRun(f"--edit-file {item!r}: expected CRATE=RELPATH")
        overrides[crate] = relpath
    unused = sorted(set(overrides) - set(selected))
    if unused:
        raise AbortRun(
            f"--edit-file names crates that are not selected: {', '.join(unused)}"
        )
    return overrides


def lock_path(root: Path) -> Path:
    """The run lock: the checkout's own workspace manifest.

    Two runs on one checkout must exclude each other whatever target directory
    or temp directory each uses, so the lock is a file every run on that
    checkout shares. ``flock`` on a read-only handle never changes it, so the
    tree stays clean.
    """
    return root.resolve() / "Cargo.toml"


def dynamic_run(root: Path, args: argparse.Namespace, metadata: dict) -> dict:
    crates = load_crates(root, metadata)
    selected = args.crates or sorted(crates)
    unknown = sorted(set(selected) - set(crates))
    if unknown:
        raise AbortRun(f"unknown crates: {', '.join(unknown)}")
    overrides = parse_overrides(args.edit_file, selected)
    if shutil.which("cargo") is None:
        raise AbortRun("dynamic mode needs cargo on PATH (run it remotely)")
    log_dir = Path(args.log_dir) if args.log_dir else None
    runner = Runner(root, args.cargo_arg, args.tests, log_dir)
    with exclusive_lock(lock_path(root)), terminate_as_abort():
        state = git_state(root)
        revision = source_revision(root, args.revision)
        warm = runner.warm(crates)
        report = static_report(root, metadata, warm["units"])
        report["revision"] = revision
        edits = {}
        for name in sorted(selected):
            edits[name] = _measure_crate(
                runner, crates, name, overrides, report, warm["units"][name]
            )
    report["dynamic"] = {
        "git": state,
        "warm_build": {"wall_seconds": warm["wall_seconds"]},
        "edits": edits,
    }
    return report


def _choose_leaf(runner, crates, name, overrides, units: UnitSources) -> Path:
    if name in overrides:
        leaf = (runner.root / overrides[name]).resolve()
        if leaf not in units.production:
            raise AbortRun(
                f"{overrides[name]} is not a production source of {name} "
                "in the measured build"
            )
        if not read_structure(leaf).accepts_items:
            raise AbortRun(
                f"{overrides[name]} does not open with an item (an `include!`d "
                "expression?), so the probe item cannot be appended"
            )
        return leaf
    leaf = pick_leaf_file(crates[name], units)
    if leaf is None:
        raise AbortRun(f"no eligible production leaf file in {name}")
    return leaf


def _measure_crate(runner, crates, name, overrides, report, units) -> dict:
    leaf = _choose_leaf(runner, crates, name, overrides, units)
    dependents = [name, *report["crates"][name]["test_rebuild_set"]]
    # Warm exactly this probe's commands (same -p set and features) so the
    # measured run compiles only what the edit invalidates.
    runner.run_steps(f"warm-{name}", dependents)
    measured = measure_edit(runner, name, leaf, dependents)
    workspace = sorted(n for n in measured["recompiled"] if n in crates)
    if name not in workspace:
        raise AbortRun(f"{name} did not recompile after editing {leaf}")
    row = report["crates"][name]
    # Declared conditional edges may be inactive in the measured build, so the
    # recompiled set must lie between the unconditional and declared closures.
    lower = {name, *row["unconditional_build_rebuild_set"]}
    upper = {name, *row["build_rebuild_set"]}
    within = lower <= set(workspace) <= upper
    # The closures are library closures: a leaf only a binary or build script
    # compiles invalidates nothing dependents link, so no comparison applies.
    library_leaf = not units.lib or leaf in units.lib
    comparable = library_leaf and not runner.tests
    return {
        "leaf_file": leaf.relative_to(runner.root.resolve()).as_posix(),
        "leaf_in_library": library_leaf,
        "wall_seconds": measured["wall_seconds"],
        "workspace_recompiled": workspace,
        "external_recompiled": len(measured["recompiled"]) - len(workspace),
        "matches_static_closure": within if comparable else None,
    }


# --------------------------------------------------------------------------
# Rendering and entry point
# --------------------------------------------------------------------------


def _revision_line(revision: dict) -> str:
    if revision["source"] == "git":
        return f"Revision: {revision['head']} ({revision['tree']} tree)."
    if revision["source"] == "unverified":
        return (
            "Revision: UNVERIFIED (inside a git worktree, but git could not read "
            "HEAD): these numbers are not tied to a source revision."
        )
    if revision["source"] == "label":
        return f"Revision: {revision['head']} (label given with --revision; no git)."
    return (
        "Revision: UNKNOWN (no git and no --revision label): these numbers are "
        "not tied to a source revision."
    )


def render_markdown(report: dict) -> str:
    out = [
        _revision_line(report["revision"]),
        "",
        "| crate | prod lines | test lines | uncompiled lines | test targets | build rebuilds | test rebuilds |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for name, row in report["crates"].items():
        out.append(
            f"| {name} | {row['production_lines']} | {row['test_lines']} | "
            f"{row['uncompiled_lines']} | {row['test_targets']} | "
            f"{_names(row['build_rebuild_set'])} | {_names(row['test_rebuild_set'])} |"
        )
    out.append("")
    out.append(f"Classification: {report['classification']}.")
    if report.get("dynamic"):
        out += ["", _dynamic_table(report["dynamic"])]
    return "\n".join(out) + "\n"


def _names(values: list[str]) -> str:
    return ", ".join(v.removeprefix("aiperf-") for v in values) or "-"


def _dynamic_table(dynamic: dict) -> str:
    lines = [
        f"Warm build: {dynamic['warm_build']['wall_seconds']} s (git: {dynamic['git']}).",
        "",
        "| edited crate | leaf file | wall s | workspace crates recompiled | external | matches static |",
        "| --- | --- | ---: | --- | ---: | --- |",
    ]
    for name, row in dynamic["edits"].items():
        match = {True: "yes", False: "no", None: "n/a"}[row["matches_static_closure"]]
        lines.append(
            f"| {name} | {row['leaf_file']} | {row['wall_seconds']} | "
            f"{_names(row['workspace_recompiled'])} | {row['external_recompiled']} | {match} |"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mode", choices=("static", "dynamic"), default="static")
    parser.add_argument("--root", default=".", help="workspace root (default: cwd)")
    parser.add_argument("--target-dir", help="warm target dir to build and read")
    parser.add_argument(
        "--revision", help="revision label to record when the tree has no git"
    )
    parser.add_argument("--crates", nargs="*", help="package names to edit (dynamic)")
    parser.add_argument("--tests", action="store_true", help="also cargo test --no-run")
    parser.add_argument(
        "--cargo-arg", action="append", default=[], help="extra cargo arg"
    )
    parser.add_argument(
        "--edit-file", action="append", default=[], metavar="CRATE=RELPATH"
    )
    parser.add_argument("--log-dir", help="keep each cargo invocation's output here")
    parser.add_argument("--json-out", help="write JSON here (default: stdout markdown)")
    parser.add_argument("--md-out", help="write the markdown table here")
    return parser


def static_units(args: argparse.Namespace, root: Path, metadata: dict) -> dict:
    crates = load_crates(root, metadata)
    if not args.target_dir:
        raise AbortRun("static mode needs --target-dir DIR (a target directory)")
    target_dir, extra = Path(args.target_dir), args.cargo_arg
    with exclusive_lock(lock_path(root), shared=True):
        build = cargo_json_in(root, target_dir, extra, ["build", "--workspace"])
        # Read the production dep-info now: the test build may replace it.
        units = collect_unit_sources(build, crates, root)
        test = cargo_json_in(
            root, target_dir, extra, ["test", "--no-run", "--workspace"]
        )
        tested = collect_unit_sources(
            test, crates, root, classes=frozenset({"test", "example"})
        )
    return merge_units(units, tested)


#: Options that only one mode reads; passing one to the other mode is an error.
_DYNAMIC_ONLY = ("crates", "edit_file", "log_dir", "tests")
_STATIC_ONLY = ("target_dir",)


def validate_mode_options(args: argparse.Namespace) -> None:
    """Reject options the selected mode would silently ignore."""
    ignored = _STATIC_ONLY if args.mode == "dynamic" else _DYNAMIC_ONLY
    given = [f"--{name.replace('_', '-')}" for name in ignored if getattr(args, name)]
    if given:
        raise AbortRun(f"{', '.join(given)} not used in {args.mode} mode")


def run(args: argparse.Namespace) -> int:
    validate_mode_options(args)
    root = Path(args.root).resolve()
    metadata = load_metadata(root)
    if args.mode == "dynamic":
        report = dynamic_run(root, args, metadata)
    else:
        units = static_units(args, root, metadata)
        report = static_report(root, metadata, units)
        report["revision"] = source_revision(root, args.revision)
    if report["revision"]["source"] == "unknown":
        sys.stderr.write(
            "crate_rebuild_scope: warning: no git and no --revision; the report "
            "records the revision as unknown\n"
        )
    elif report["revision"]["source"] == "unverified":
        sys.stderr.write(
            "crate_rebuild_scope: warning: inside a git worktree but git could not "
            "read HEAD; the report records the revision as unverified\n"
        )
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    markdown = render_markdown(report)
    if args.md_out:
        Path(args.md_out).write_text(markdown, encoding="utf-8")
    if not args.md_out and not args.json_out:
        sys.stdout.write(markdown)
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        return run(build_parser().parse_args(argv))
    except AbortRun as exc:
        sys.stderr.write(f"crate_rebuild_scope: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
