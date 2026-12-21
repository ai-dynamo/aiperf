# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate native environment docs from co-located Rust doc comments."""

from __future__ import annotations

import os
import re
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from .markdown_mdx import escape_mdx
    from .repo_layout import NATIVE_ROOT, PUBLISHED_NATIVE_DOCS
else:
    # Direct and isolated (``python -I``) runs need the script's own directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from markdown_mdx import escape_mdx
    from repo_layout import NATIVE_ROOT, PUBLISHED_NATIVE_DOCS

# Rust sources are read, and cited in the document, relative to the native root;
# the document itself is native documentation and lives in the native docs tree.
ROOT = NATIVE_ROOT
DOCUMENT = PUBLISHED_NATIVE_DOCS / "environment-variables.md"
DOCUMENT_HEADER = (
    b"<!--\n"
    b"# SPDX-FileCopyrightText: Copyright (c) 2026 "
    b"NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
    b"# SPDX-License-Identifier: Apache-2.0\n"
    b"-->\n"
)
CRATES = ROOT / "crates"
CONFIG_ENV = CRATES / "workloads/src/resolve/options/config/env.rs"
MACROS = CRATES / "macros/src/lib.rs"
LIST_MACROS = CRATES / "macros/src/list.rs"
SUPPORT_PACKAGES = frozenset(
    {"aiperf-macros", "aiperf-mock-server", "aiperf-test-support"}
)
ANNOTATION = re.compile(
    r"[ \t]*/// @env type: (?P<type>.*)\r?\n"
    r"[ \t]*/// @env default: (?P<default>.*)\r?\n"
    r"[ \t]*/// @env description: (?P<description>.*)\r?\n"
)
ANNOTATION_LINE = re.compile(r"(?m)^[ \t]*/// @env")
ENV_MARKER = re.compile(rb"(?m)^[ \t]*(?:/{2,}|//!)[ \t]*@env")
CANONICAL_MARKER = re.compile(rb"^[ \t]*/// @env (?:type|default|description): ", re.M)
ENV_METADATA = rb"@env[ \t]+(?:type|default|description)[ \t]*:"
BLOCK_ENV_MARKER = re.compile(
    rb"(?m)/\*+[*!]?(?:[ \t]*"
    + ENV_METADATA
    + rb"|(?:(?!\*/)[\s\S])*?^[ \t]*\*?[ \t]*"
    + ENV_METADATA
    + rb")"
)
DOC_ATTRIBUTE_ENV = re.compile(
    rb"#\s*\[\s*doc\s*=\s*(?:"
    rb"\"(?:\\[\s\S]|[^\"\\])*?"
    rb"|r(?P<doc_hashes>#*)\"(?:(?!\"(?P=doc_hashes))[\s\S])*?"
    rb"|concat\s*!\s*\((?:(?!\)\s*\])[\s\S])*?"
    rb")" + ENV_METADATA
)
CONST_SYNTAX = (
    r"(?:pub(?:\([^)]*\))?\s+)?const\s+([A-Z][A-Z0-9_]*)\s*:\s*"
    r"&\s*(?:'[A-Za-z_][A-Za-z0-9_]*\s+)?str\s*=\s*"
)
CONST_DECL = re.compile(r"\s*" + CONST_SYNTAX)
CONST_LINE = re.compile(r"(?m)^[ \t]*" + CONST_SYNTAX)
DEFAULT_DECL = re.compile(
    r"[ \t]*(?:pub(?:\([^)]*\))?\s+)?const[ \t]+"
    r"(?P<name>DEFAULT_[A-Z0-9_]*)[ \t]*:[^=\n;]+=[ \t]*"
)
DEFAULT_NUMBER = re.compile(
    r"[+-]?\d[\d_]*(?:\.\d[\d_]*)?(?:[eE][+-]?\d[\d_]*)?"
    r"(?:[iu](?:8|16|32|64|128|size)|f(?:32|64))?"
)
DEFAULT_SCALAR = re.compile(r"(?:true|false)\b|" + DEFAULT_NUMBER.pattern)
ENV_NAME = re.compile(r"[A-Z][A-Z0-9_]*")
STRING = re.compile(
    r"(?P<raw>r(?P<hashes>#*)\"[\s\S]*?\"(?P=hashes))"
    r"|(?P<plain>\"(?:\\[\s\S]|[^\"\\])*\")"
)
CFG = re.compile(r"#\s*\[\s*(?:cfg|cfg_attr)\s*\(")
OPTION_END = re.compile(r"\)\s*\]\s*([A-Za-z_]\w*)\s*:")


def _literal_group(name: str) -> str:
    return (
        rf"(?P<{name}>r(?P<{name}_hashes>#*)\"[\s\S]*?\"(?P={name}_hashes)"
        rf"|\"(?:\\[\s\S]|[^\"\\])*\")"
    )


DIRECT_CFG = re.compile(
    r"(?P<attribute>#\s*\[\s*(?:cfg|cfg_attr)\s*\((?:"
    + _literal_group("attribute_string")
    + r'|[^"\]{};])*?\)\s*\])'
    r"(?:\s|//[^\n]*|#\s*\[(?:"
    + _literal_group("trailing_attribute_string")
    + r'|[^"\]{};])*\])*$'
)

ENV_OPTION = re.compile(
    r"\benv\s*\(\s*var\s*=\s*"
    + _literal_group("env_var")
    + r"\s*,\s*type_hint\s*=\s*"
    + _literal_group("env_type")
    + r"\s*,\s*apply\s*=\s*\w+(?:\s*::\s*\w+)*"
    + r"(?:\s*,\s*(?:fallback|host_local))*\s*\)"
)
YAML_CANONICAL = re.compile(
    r"\byaml\s*\([^)]*\bcanonical\s*=\s*" + _literal_group("canonical")
)
PATH_OVERRIDE = re.compile(r"\bpath\s*=\s*" + _literal_group("path"))
PATH_PREFIX = re.compile(r"\bpath_prefix\s*:\s*\"([^\"]*)\"")
ENV_ONLY_FIELD = re.compile(
    r"ConfigEnvField\s*\{\s*path\s*:\s*"
    + _literal_group("path")
    + r"\s*,\s*env_var\s*:\s*"
    + _literal_group("env_var")
    + r"\s*,\s*type_hint\s*:\s*"
    + _literal_group("env_type")
)

PROLOGUE = """<!-- markdownlint-disable -->
<!-- vale off -->
# Native Rust Environment Variables

**Generated file — do not edit directly.** Generated from co-located `/// @env` declarations and canonical Config-v2 option declarations; regenerate with `make generate-env-vars-docs-rust` and commit this file. CI checks it with `make check-env-vars-docs-rust`.

This document covers `AIPERF_*` variables read directly by the native Rust `aiperf` binary and its libraries through the shared `aiperf-core` crate's `env` module: internal tunables (kill switches, timeouts, cache/path overrides, compatibility switches) plus the Config-v2 environment overlay layer. It does not cover Python aiperf's `pydantic-settings`-backed variables documented in [the Python environment-variables guide](${python_env_page}), nor Kubernetes container resource variables documented there under the `K8S` section.

This is a source-level union of declarations, not a guarantee that every variable is linked into every binary. Availability depends on the selected target, Cargo features, and compiled role.

> [!WARNING]
> Environment variable names, default values, and definitions are subject to change. These are internal tunables and compatibility switches, not a stable public configuration surface.

"""
CONFIG_PROLOGUE = """## Config-v2 environment overlay fields

Declared by `env(...)` on the canonical option declarations in `aiperf_workloads::resolve::options`, plus the env-only knobs in its Config-v2 config-env module. Each field participates in the ordinary `CLI > env > YAML > defaults` Config-v2 overlay precedence (`aiperf profile --show-env`, `aiperf config validate --show-env`, `aiperf config expand --show-env` print the winning layer per field). `AIPERF_API_SERVER_HOST`, `AIPERF_API_SERVER_PORT`, and `AIPERF_UI_REALTIME_METRICS_INTERVAL` are the exceptions: each only fills its unauthored `runtime.api_host` / `runtime.api_port` / `runtime.stats_interval` (`CLI > YAML > env > defaults`, decided per run and sweep coordinate), though a malformed value is still rejected. Null and empty `runtime.api_host` values leave its fallback eligible; every nonempty host, including `0.0.0.0`, remains authored. `AIPERF_METRICS_SKETCH` does not participate in this table; it is a separate OR-gated compatibility switch documented under `aiperf-workloads` above.

`{ssl_verify}` is also read by standalone `aiperf chat`, with the same secure default and boolean spellings; an invalid value fails startup. Explicitly disabling verification prints the same insecure-TLS warning `profile` prints for that policy, once per chat invocation, for `http://` and `https://` session URLs alike: the warning describes the configured policy, not the negotiated scheme. Use it only for trusted development and test endpoints — it disables both certificate-chain and hostname validation. This standalone consumer does not change the typed-run or Kubernetes materialization policies.

| Config Path | Environment Variable | Type |
|---|---|---|
"""


class SourceError(RuntimeError):
    """A declaration is outside the deliberately small supported grammar."""


@dataclass(frozen=True, slots=True)
class EnvVar:
    package: str
    name: str
    type_hint: str
    default: str | None
    description: str
    source: str
    file: str


@dataclass(frozen=True, slots=True)
class ConfigField:
    path: str
    env_var: str
    type_hint: str


@dataclass(slots=True)
class RustSource:
    path: Path
    text: str
    code: str
    markers: str
    package: str
    src: Path


def _error(source: RustSource, pos: int, message: str) -> SourceError:
    return SourceError(
        f"{source.path.relative_to(ROOT)}:{source.text.count(chr(10), 0, pos) + 1}: {message}"
    )


def _decode_source(path: Path, data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as error:
        line = data.count(b"\n", 0, error.start) + 1
        raise SourceError(f"{path.relative_to(ROOT)}:{line}: invalid UTF-8") from error


def _read_required(path: Path) -> bytes:
    if path.is_symlink():
        raise SourceError(f"{path}: symlinked required file is unsupported")
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        if path.is_symlink():
            raise SourceError(
                f"{path}: symlinked required file is unsupported"
            ) from error
        raise
    try:
        return os.read(descriptor, os.fstat(descriptor).st_size)
    finally:
        os.close(descriptor)


def _decode_string(raw: str) -> str:
    if raw.startswith("r"):
        hashes = raw.index('"') - 1
        return raw[hashes + 2 : -1 - hashes]
    if "\\" not in raw:
        return raw[1:-1]
    text = re.sub(r"\\(?:\r\n|\r|\n)[ \t]*", "", raw[1:-1])
    escapes = {
        "n": "\n",
        "r": "\r",
        "t": "\t",
        "\\": "\\",
        '"': '"',
        "'": "'",
        "0": "\0",
    }
    if re.search(r"\\(?:x|u)", text):
        raise ValueError("hex and Unicode escapes are unsupported")
    for escape in re.finditer(r"\\(.)", text):
        if escape.group(1) not in escapes:
            raise ValueError(f"unsupported string escape \\{escape.group(1)}")
    return re.sub(r"\\(.)", lambda match: escapes[match.group(1)], text)


def _attached_block_opening(code: str, attribute: int, end: int) -> int:
    """Return the `{` opening the item a cfg attribute is attached to, or -1.

    Scans from the attribute's `#` with bracket depth, so the attribute's own
    `[...]`, generic arguments and array types (`[u8; 4]`) are skipped. A `;`
    at depth zero ends a braceless item (`#[cfg(test)] pub const X: &str =
    "...";`), whose cfg cannot enclose anything after it; without this, the
    next unrelated `{` was mistaken for the attached item's body. An item-macro
    invocation attaches its whole delimited body, so braces nested inside its
    parentheses (`#[cfg(test)] wrap!(mod settings { ... });`) stay enclosed.
    """
    depth = 0
    for index in range(attribute, end):
        char = code[index]
        if (
            depth == 0
            and char == "!"
            and index > attribute
            and (code[index - 1].isalnum() or code[index - 1] == "_")
        ):
            # An item-macro invocation (`wrap!(mod settings { ... })`): its
            # delimited body is the attached item, braces inside included.
            # Only a macro path directly before `!` qualifies; `!(x)` after an
            # operator or `=` is logical negation, not an invocation.
            follow = index + 1
            while follow < end and code[follow] in " \t\r\n":
                follow += 1
            if follow < end and code[follow] in "([{":
                return follow
        if char in "([":
            depth += 1
        elif char in ")]":
            depth -= 1
        elif depth == 0 and char == "{":
            return index
        elif depth == 0 and char == ";":
            return -1
    return -1


def _annotation_context(source: RustSource, pos: int) -> str:
    """Handle attached cfg items and cfg enclosing blocks, nothing more general."""
    local_start = max(0, pos - 8192)
    local = source.code[local_start:pos]
    direct = DIRECT_CFG.search(local) if "cfg" in local else None
    if direct:
        attribute = direct.group("attribute")
        if re.fullmatch(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]", attribute):
            return "test"
        raise _error(
            source,
            local_start + direct.start(),
            "conditional env declarations are unsupported",
        )
    indentation = 0
    while source.code[pos + indentation : pos + indentation + 1] in {" ", "\t"}:
        indentation += 1
    if indentation and CFG.search(source.code, 0, pos):
        for match in CFG.finditer(source.code, 0, pos):
            opening = _attached_block_opening(source.code, match.start(), pos)
            if opening >= 0:
                depth = source.code.count("{", opening, pos) - source.code.count(
                    "}", opening, pos
                )
                if depth > 0:
                    if re.match(
                        r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]",
                        source.code[match.start() :],
                    ):
                        return "test"
                    raise _error(
                        source,
                        match.start(),
                        "conditional env declarations are unsupported",
                    )
    return "production"


def _function_text(source: RustSource, name: str) -> tuple[str, str]:
    match = re.search(rf"(?m)^fn\s+{name}\b", source.code)
    if match is None:
        raise _error(source, 0, f"cannot find function {name}")
    following = re.search(r"(?m)^(?:pub\s+)?fn\s+\w+", source.code[match.end() :])
    end = match.end() + following.start() if following else len(source.code)
    return source.code[match.start() : end], source.text[match.start() : end]


def _default_literal(source: RustSource, pos: int, name: str) -> str:
    error = f"default const {name} must use one single-line scalar literal"
    literal = STRING.match(source.code, pos)
    if (
        literal is not None
        and "\n" not in literal.group()
        and "\r" not in literal.group()
    ):
        value = _decode_string(source.text[literal.start() : literal.end()])
        end = literal.end()
    else:
        literal = DEFAULT_SCALAR.match(source.code, pos)
        if literal is None:
            raise ValueError(error)
        value = re.sub(
            r"(?:[iu](?:8|16|32|64|128|size)|f(?:32|64))?$",
            "",
            literal.group(),
        ).replace("_", "")
        end = literal.end()
    while end < len(source.code) and source.code[end] in " \t":
        end += 1
    if end >= len(source.code) or source.code[end] != ";":
        raise ValueError(error)
    end += 1
    while end < len(source.code) and source.code[end] in " \t":
        end += 1
    if end < len(source.code) and source.code[end] not in "\r\n":
        raise ValueError(error)
    return value


def _adjacent_default(source: RustSource, pos: int) -> str:
    cursor = pos
    while True:
        while cursor < len(source.code) and source.code[cursor].isspace():
            cursor += 1
        if not source.code.startswith("///", cursor):
            break
        newline = source.code.find("\n", cursor)
        cursor = len(source.code) if newline < 0 else newline + 1
    declaration = DEFAULT_DECL.match(source.code, cursor)
    if declaration is None:
        raise _error(
            source,
            cursor,
            "expected adjacent DEFAULT_ const with one single-line scalar literal",
        )
    try:
        return _default_literal(source, declaration.end(), declaration.group("name"))
    except ValueError as error:
        raise _error(source, declaration.end(), str(error)) from error


RUST_LEXEME = re.compile(
    rb"//[^\n]*"
    rb'|(?:b|c)?r(?P<hashes>#*)"[\s\S]*?"(?P=hashes)'
    rb"|b?'(?:\\(?:x[0-9A-Fa-f]{2}|u\{[0-9A-Fa-f_]+\}|[\s\S])"
    rb"|[\x00-\x7F]|[\xC2-\xDF][\x80-\xBF]"
    rb"|[\xE0-\xEF][\x80-\xBF]{2}|[\xF0-\xF4][\x80-\xBF]{3})'"
    rb'|"(?:\\[\s\S]|[^"\\])*"'
    rb"|/\*"
)
BLOCK_DELIMITER = re.compile(rb"/\*|\*/")
# Preserve newlines and non-ASCII bytes so decoded offsets stay aligned.
NONCODE = bytes.maketrans(
    bytes(range(256)),
    bytes(
        character if character in {10, 13} or character >= 128 else 32
        for character in range(256)
    ),
)


def _rust_code_views(data: bytes, filename: str) -> tuple[bytes, bytes]:
    """Return all-comment-clean code and marker-preserving views at equal offsets."""
    code = bytearray(data)
    markers = bytearray(data)
    cursor = 0

    def blank(start: int, end: int, *, markers_too: bool = True) -> None:
        replacement = data[start:end].translate(NONCODE)
        code[start:end] = replacement
        if markers_too:
            markers[start:end] = replacement

    def validate_literal(start: int, end: int) -> None:
        if b"@env" not in data[start:end]:
            return
        visible = code[:start] + data[start:end]
        marker = DOC_ATTRIBUTE_ENV.search(visible)
        if marker is not None and marker.start() < start:
            raise SourceError(f"{filename}: unsupported @env marker form")

    while (token := RUST_LEXEME.search(data, cursor)) is not None:
        start, cursor = token.span()
        lexeme = token.group()
        if lexeme == b"/*":
            depth = 1
            while depth:
                delimiter = BLOCK_DELIMITER.search(data, cursor)
                if delimiter is None:
                    cursor = len(data)
                    break
                cursor = delimiter.end()
                depth += 1 if delimiter.group() == b"/*" else -1
            marker = CANONICAL_MARKER.search(data, start, cursor)
            if marker is None:
                marker = BLOCK_ENV_MARKER.search(data, start, cursor)
            if marker is not None:
                line = data.count(b"\n", 0, marker.start()) + 1
                raise SourceError(
                    f"{filename}:{line}: unsupported @env marker in block comment"
                )
            blank(start + 2, max(start + 2, cursor - 2))
        elif lexeme.startswith(b"//"):
            line_start = data.rfind(b"\n", 0, start) + 1
            marker = ENV_MARKER.match(data, line_start)
            if marker is not None:
                if CANONICAL_MARKER.match(data, line_start) is None:
                    line = data.count(b"\n", 0, marker.start()) + 1
                    raise SourceError(f"{filename}:{line}: unsupported @env marker")
                blank(start + 3, cursor, markers_too=False)
                continue
            prefix = 3 if lexeme.startswith(b"///") else 2
            blank(start + prefix, cursor)
        elif token.group("hashes") is not None:
            validate_literal(start, cursor)
            opening_end = start + lexeme.index(b'"') + 1
            closing_start = cursor - len(token.group("hashes")) - 1
            blank(opening_end, closing_start)
        elif lexeme.startswith(b'"'):
            validate_literal(start, cursor)
            blank(start + 1, cursor - 1)
        else:
            blank(start, cursor)
    return bytes(code), bytes(markers)


def _literal_value(source: RustSource, match: re.Match[str], group: str | int) -> str:
    return _decode_string(source.text[match.start(group) : match.end(group)])


class Repository:
    def __init__(self) -> None:
        self.sources: dict[Path, RustSource] = {}
        self.data: dict[str, bytes] = {}
        self.code_data: dict[str, bytes] = {}
        self.marker_data: dict[str, bytes] = {}
        self.alias_data: dict[str, bytes] = {}
        self.alias_cache: dict[tuple[str, str], str] = {}
        self.literal_cache: dict[str, list[tuple[str, str]]] = {}
        self.packages: dict[Path, tuple[str, Path]] = {}
        self.env_files: list[Path] = []
        self.canonical_files: list[Path] = []
        source_roots: list[Path] = []
        workspace_manifest = ROOT / "Cargo.toml"
        workspace = _decode_source(
            workspace_manifest, _read_required(workspace_manifest)
        )
        members_match = re.search(r"(?ms)^members\s*=\s*\[(.*?)\]", workspace)
        if members_match is None:
            raise SourceError("Cargo.toml: cannot determine workspace members")
        members = set(re.findall(r'"([^"]+)"', members_match.group(1)))
        if not members:
            raise SourceError("Cargo.toml: workspace has no members")
        for member in sorted(members):
            if any(character in member for character in "*?["):
                raise SourceError(
                    f"Cargo.toml: unsupported workspace member glob {member}"
                )
            if not member.startswith("crates/") or ".." in Path(member).parts:
                raise SourceError(
                    f"Cargo.toml: unsupported workspace member path {member}"
                )
            member_path = ROOT
            for part in Path(member).parts:
                member_path /= part
                if member_path.is_symlink():
                    raise SourceError(
                        f"{member_path.relative_to(ROOT)}: symlinked workspace member path is unsupported"
                    )
            manifest = member_path / "Cargo.toml"
            if not manifest.is_file():
                raise SourceError(f"{manifest}: workspace member manifest is missing")
            package = (
                _read_required(manifest).split(b"[package]", 1)[-1].split(b"\n[", 1)[0]
            )
            match = re.search(rb'(?m)^name\s*=\s*"([^"]+)"', package)
            if match is None:
                raise SourceError(f"{manifest.relative_to(ROOT)}: missing package.name")
            name = match.group(1).decode("ascii")
            src = manifest.parent / "src"
            self.packages[manifest.parent] = (name, src)
            if src.is_symlink():
                raise SourceError(
                    f"{src.relative_to(ROOT)}: symlinked source root is unsupported"
                )
            if name not in SUPPORT_PACKAGES and src.is_dir():
                source_roots.append(src)
        if not source_roots:
            raise SourceError("Cargo.toml: workspace has no product source roots")
        self.owner_prefixes = sorted(
            (
                (os.fspath(directory) + os.sep, info)
                for directory, info in self.packages.items()
            ),
            key=lambda item: len(item[0]),
            reverse=True,
        )

        def source_paths():
            for src in source_roots:
                for directory, _, files in os.walk(src):
                    for name in files:
                        if name.endswith(".rs"):
                            yield os.path.join(directory, name)

        try:
            found = subprocess.run(
                (
                    "rg",
                    "--no-config",
                    "--no-ignore",
                    "--text",
                    "--hidden",
                    "--null",
                    "--files-with-matches",
                    "--glob",
                    "*.rs",
                    "--regexp",
                    r"@env|canonical_options\s*!\s*\{|_ENV\s*:",
                    "--",
                    *(os.fspath(src) for src in source_roots),
                ),
                capture_output=True,
            )
        except OSError:
            found = None
        paths = (
            sorted({os.fsdecode(item) for item in found.stdout.split(b"\0") if item})
            if found is not None and found.returncode == 0
            else sorted(source_paths())
        )
        nofollow = getattr(os, "O_NOFOLLOW", 0)
        for filename in paths:
            if not nofollow and os.path.islink(filename):
                continue
            try:
                descriptor = os.open(filename, os.O_RDONLY | nofollow)
            except OSError:
                if os.path.islink(filename):
                    continue
                raise
            try:
                data = os.read(descriptor, os.fstat(descriptor).st_size)
            finally:
                os.close(descriptor)
            self.data[filename] = data
            if b"_ENV" in data:
                self.alias_data[filename] = data
            code = data
            markers = data
            if b"@env" in data or b"canonical_options" in data or b"_ENV" in data:
                code, markers = _rust_code_views(data, filename)
                self.code_data[filename] = code
                self.marker_data[filename] = markers
            if b"/// @env" in markers:
                self.env_files.append(Path(filename))
            if re.search(rb"canonical_options\s*!\s*\{", code) and re.search(
                rb"\benv\s*\(\s*var\s*=", code
            ):
                self.canonical_files.append(Path(filename))

    def _owner(self, path: Path) -> tuple[str, Path] | None:
        filename = os.fspath(path)
        return next(
            (
                info
                for prefix, info in self.owner_prefixes
                if filename.startswith(prefix)
            ),
            None,
        )

    def source(self, path: Path) -> RustSource:
        if path not in self.sources:
            owner = self._owner(path)
            if owner is None:
                raise SourceError(f"{path}: unknown workspace package")
            package, src = owner
            data = self.data.get(os.fspath(path))
            if data is None:
                data = _read_required(path)
            filename = os.fspath(path)
            code = self.code_data.get(filename)
            markers = self.marker_data.get(filename)
            if code is None or markers is None:
                code, markers = _rust_code_views(data, filename)
            self.sources[path] = RustSource(
                path,
                _decode_source(path, data),
                _decode_source(path, code),
                _decode_source(path, markers),
                package,
                src,
            )
        return self.sources[path]

    def resolve_alias(self, source: RustSource, expression: str) -> str:
        """Resolve a shared const only when its terminal name has one literal value."""
        name = expression.rsplit("::", 1)[-1].strip()
        if not name.endswith("_ENV"):
            raise ValueError(
                f"shared const alias {name} must use an _ENV-suffixed constant"
            )
        qualifier = expression.split("::", 1)[0]
        package = (
            source.package if qualifier == "crate" else qualifier.replace("_", "-")
        )
        key = (package, name)
        if key in self.alias_cache:
            return self.alias_cache[key]
        roots = [src for owner, src in self.packages.values() if owner == package]
        prefix = os.fspath(roots[0]) + os.sep if roots else ""
        raw_values: set[str] = set()
        needle = name.encode()
        for filename, data in self.alias_data.items():
            if not filename.startswith(prefix) or needle not in data:
                continue
            if filename not in self.literal_cache:
                path = Path(filename)
                text = _decode_source(path, data)
                code = _decode_source(path, self.code_data[filename])
                literals = []
                for declaration in CONST_LINE.finditer(code):
                    literal = STRING.match(code, declaration.end())
                    if literal is not None:
                        literals.append(
                            (
                                declaration.group(1),
                                text[literal.start() : literal.end()],
                            )
                        )
                self.literal_cache[filename] = literals
            raw_values.update(
                literal
                for const_name, literal in self.literal_cache[filename]
                if const_name == name
            )
        values = {_decode_string(raw) for raw in raw_values}
        if len(values) != 1:
            raise ValueError(f"cannot uniquely resolve string constant {name}")
        self.alias_cache[key] = next(iter(values))
        return self.alias_cache[key]

    def registrations(self) -> list[EnvVar]:
        entries: list[EnvVar] = []
        for path in self.env_files:
            source = self.source(path)
            filename = os.fspath(path)
            relative_source = filename[len(os.fspath(source.src)) + 1 :].replace(
                os.sep, "/"
            )
            relative_file = filename[len(os.fspath(ROOT)) + 1 :].replace(os.sep, "/")
            annotations = []
            markers = source.markers
            cursor = 0
            while (marker := markers.find("/// @env type: ", cursor)) >= 0:
                start = markers.rfind("\n", 0, marker) + 1
                annotation = ANNOTATION.match(markers, start)
                if annotation is not None:
                    annotations.append(annotation)
                cursor = marker + 1
            expected = len(annotations) * 3
            if markers.count("/// @env") != expected:
                actual = len(list(ANNOTATION_LINE.finditer(markers)))
                if actual != expected:
                    raise _error(source, 0, "malformed @env metadata")
            for annotation in annotations:
                metadata = {
                    key: value.replace('\\"', '"')
                    for key, value in annotation.groupdict().items()
                }
                if not metadata["type"] or not metadata["description"]:
                    raise _error(
                        source, annotation.start(), "empty @env type or description"
                    )
                declaration = CONST_DECL.match(source.code, annotation.end())
                if declaration is None:
                    raise _error(
                        source,
                        annotation.end(),
                        "expected annotated plain string const",
                    )
                literal = STRING.match(source.code, declaration.end())
                alias = re.match(
                    r"((?:\w+\s*::\s*)*\w+)\s*;", source.code[declaration.end() :]
                )
                if literal is None and alias is None:
                    raise _error(
                        source,
                        declaration.end(),
                        "expected string literal or shared const",
                    )
                if literal:
                    end = literal.end()
                    while end < len(source.code) and source.code[end].isspace():
                        end += 1
                    if end >= len(source.code) or source.code[end] != ";":
                        raise _error(source, end, "expected semicolon after const")
                    item_end = end + 1
                else:
                    item_end = declaration.end() + alias.end()
                try:
                    name = (
                        _decode_string(source.text[literal.start() : literal.end()])
                        if literal
                        else self.resolve_alias(source, alias.group(1))
                    )
                    default_text = metadata["default"]
                    if default_text == "const":
                        default = _adjacent_default(source, item_end)
                    elif re.match(r"\s*const(?:\s|$)", default_text):
                        raise ValueError(
                            "adjacent default marker must be exactly 'const'"
                        )
                    elif STRING.fullmatch(default_text):
                        default = _decode_string(default_text)
                    elif default_text.startswith(('"', 'r"', "r#")):
                        raise ValueError("malformed quoted default")
                    else:
                        default = (
                            None if default_text in {"none", "null"} else default_text
                        )
                except ValueError as error:
                    raise _error(source, declaration.end(), str(error)) from error
                if ENV_NAME.fullmatch(name) is None:
                    raise _error(
                        source, declaration.end(), "invalid environment variable name"
                    )
                if _annotation_context(source, annotation.start()) == "production":
                    entries.append(
                        EnvVar(
                            source.package,
                            name,
                            metadata["type"],
                            default,
                            metadata["description"],
                            relative_source,
                            relative_file,
                        )
                    )
        entries.sort(key=lambda entry: (entry.package, entry.name, entry.file))
        return entries


def _owner_prefixes(repo: Repository) -> tuple[dict[str, str], set[str]]:
    prefixes: dict[str, str] = {}
    list_owners: set[str] = set()
    for path, function, pattern in (
        (MACROS, "owner_spec", r"\bowner\s*==\s*\"([^\"]+)\""),
        (LIST_MACROS, "list_owner_spec", r"\"([^\"]+)\"\s*=>"),
    ):
        source = repo.source(path)
        code, text = _function_text(source, function)
        branches = list(re.finditer(pattern, code))
        for index, branch in enumerate(branches):
            end = (
                branches[index + 1].start() if index + 1 < len(branches) else len(code)
            )
            prefix = PATH_PREFIX.search(code, branch.end(), end)
            if prefix is not None:
                owner = text[branch.start(1) : branch.end(1)]
                prefixes[owner] = text[prefix.start(1) : prefix.end(1)]
                if path == LIST_MACROS:
                    list_owners.add(owner)
            elif path == MACROS:
                raise _error(source, branch.start(), "missing literal path_prefix")
    return prefixes, list_owners


def _snake_case(key: str) -> str:
    snake = ""
    for character in key:
        if character.isascii() and character.isupper():
            if snake and not snake.endswith("_"):
                snake += "_"
            snake += character.lower()
        else:
            snake += character
    return snake


def _canonical_fields(repo: Repository) -> dict[str, list[ConfigField]]:
    prefixes, list_owners = _owner_prefixes(repo)
    fields: dict[str, list[ConfigField]] = {}
    for path in repo.canonical_files:
        source = repo.source(path)
        owners = list(re.finditer(r"\bowner\s*=\s*([A-Za-z_]\w*)\s*;", source.code))
        declarations = list(ENV_OPTION.finditer(source.code))
        if len(declarations) != len(list(re.finditer(r"\benv\s*\(", source.code))):
            raise _error(source, 0, "unsupported env declaration")
        for env in declarations:
            option_start = source.code.rfind("#[option", 0, env.start())
            if _annotation_context(source, option_start) != "production":
                continue
            field = OPTION_END.search(source.code, env.end())
            owner_match = max(
                (match for match in owners if match.start() < env.start()),
                key=lambda match: match.start(),
                default=None,
            )
            owner = owner_match.group(1) if owner_match else None
            if field is None or owner not in prefixes:
                raise _error(
                    source, env.start(), f"unsupported canonical option owner {owner}"
                )
            yaml = YAML_CANONICAL.search(source.code, option_start, field.start())
            override = PATH_OVERRIDE.search(source.code, option_start, field.start())
            if override:
                declared = _literal_value(source, override, "path")
                if owner in list_owners:
                    declared = f"{prefixes[owner]}.{declared}"
            else:
                leaf = (
                    _literal_value(source, yaml, "canonical")
                    if yaml
                    else field.group(1)
                )
                leaf = (
                    _snake_case(leaf)
                    if owner in list_owners
                    else ".".join(_snake_case(part) for part in leaf.split("."))
                )
                declared = ".".join(part for part in (prefixes[owner], leaf) if part)
            display = declared.removeprefix("benchmark.").replace(
                "datasets[].", "dataset.", 1
            )
            fields.setdefault(owner, []).append(
                ConfigField(
                    display,
                    _literal_value(source, env, "env_var"),
                    _literal_value(source, env, "env_type"),
                )
            )
    return fields


def _config_fields(repo: Repository) -> list[ConfigField]:
    canonical = _canonical_fields(repo)
    source = repo.source(CONFIG_ENV)
    function = re.search(
        r"pub fn config_env_fields\(\)[\s\S]*?\{([\s\S]*?)\n\}", source.code
    )
    static = re.search(
        r"static ENV_ONLY_FIELDS[\s\S]*?=\s*&\[([\s\S]*?)\n\];", source.code
    )
    if function is None or static is None:
        raise _error(source, 0, "cannot parse Config-v2 field declarations")
    owners = re.findall(
        r"\b(\w+)\s*::\s*[A-Z][A-Z0-9_]*_ENV_BINDINGS\b", function.group(1)
    )
    if not owners or len(owners) != len(set(owners)) or set(owners) != set(canonical):
        raise _error(source, function.start(), "Config-v2 owner inventory mismatch")
    fields = [field for owner in owners for field in canonical[owner]]
    matches = list(ENV_ONLY_FIELD.finditer(source.code, static.start(1), static.end(1)))
    if len(re.findall(r"\bConfigEnvField\s*\{", static.group(1))) != len(matches):
        raise _error(source, static.start(), "unsupported ConfigEnvField expression")
    return fields + [
        ConfigField(
            _literal_value(source, match, "path"),
            _literal_value(source, match, "env_var"),
            _literal_value(source, match, "env_type"),
        )
        for match in matches
    ]


def _ssl_verify(repo: Repository) -> str:
    source = repo.source(CONFIG_ENV)
    match = re.search(
        r"(?m)^\s*pub\s+const\s+SSL_VERIFY_ENV\s*:\s*&\s*str\s*=\s*", source.code
    )
    literal = STRING.match(source.code, match.end()) if match else None
    if literal is None:
        raise _error(source, 0, "SSL_VERIFY_ENV must be a string literal")
    return _literal_value(source, literal, 0)


def _escape_table_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _python_env_page_link() -> str:
    """The Python environment-variables page, relative to wherever DOCUMENT lives."""
    target = NATIVE_ROOT.parent / "docs" / "environment-variables.md"
    return Path(os.path.relpath(target, DOCUMENT.parent)).as_posix()


def generate() -> bytes:
    """Render the complete document from Rust declarations, without compiling."""
    repo = Repository()
    output = [PROLOGUE.replace("${python_env_page}", _python_env_page_link())]
    current_package: str | None = None
    for entry in repo.registrations():
        if entry.package != current_package:
            if current_package is not None:
                output.append("\n")
            output.extend(
                (
                    f"## {entry.package}\n\n",
                    "| Environment Variable | Type | Default | Source | Description |\n",
                    "|---|---|---|---|---|\n",
                )
            )
            current_package = entry.package
        default = (
            "none"
            if entry.default is None
            else f"`{_escape_table_cell(entry.default)}`"
        )
        output.append(
            f"| `{entry.name}` | {_escape_table_cell(entry.type_hint)} | {default} | `{entry.source}` | {_escape_table_cell(entry.description)} |\n"
        )
    if current_package is not None:
        output.append("\n")
    output.append(CONFIG_PROLOGUE.replace("{ssl_verify}", _ssl_verify(repo)))
    for field in _config_fields(repo):
        output.append(
            f"| `{field.path}` | `{field.env_var}` | {_escape_table_cell(field.type_hint)} |\n"
        )
    return escape_mdx(
        DOCUMENT_HEADER + ("".join(output).rstrip("\n") + "\n").encode("utf-8")
    )


def write_document(document: Path, content: bytes) -> None:
    """Replace a completed document atomically; preserve the original on failure."""
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=document.parent, delete=False) as stream:
            temporary = stream.name
            stream.write(content)
        mode = stat.S_IMODE(document.stat().st_mode) if document.exists() else 0o644
        os.chmod(temporary, mode)
        os.replace(temporary, document)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def main() -> int:
    usage = "usage: rust_env_docs.py (--check | --write)"
    arguments = sys.argv[1:]
    if arguments in (["-h"], ["--help"]):
        print(__doc__)
        print(usage)
        return 0
    if arguments not in (["--check"], ["--write"]):
        print(usage, file=sys.stderr)
        return 2
    try:
        content = generate()
        if arguments == ["--check"]:
            if not DOCUMENT.exists() or DOCUMENT.read_bytes() != content:
                print(
                    "Rust environment documentation is stale; run `make generate-env-vars-docs-rust` and commit the result.",
                    file=sys.stderr,
                )
                return 1
            return 0
        write_document(DOCUMENT, content)
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        print(
            f"Rust environment documentation generator failed: {error}", file=sys.stderr
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
