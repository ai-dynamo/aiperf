#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bundle complete source notices from one successful Cargo binary build report.

compiler-artifact messages select the actual normal/build graph, including fresh
cached artifacts, without resolving unrelated workspace or dev dependencies.
Nested native/vendor notices are included as raw bytes. No cache is modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import tomllib
from pathlib import Path

NOTICE_NAME = re.compile(
    r"^(?:licen[cs]es?|copying|notices?|copyrights?|authors?|attributions?|"
    r"third[-_ ]?party)(?:[._ -].*)?$",
    re.IGNORECASE,
)
MAX_FILE_BYTES = 4 * 1024 * 1024
MAX_BUNDLE_BYTES = 64 * 1024 * 1024
MAX_ENTRIES = 1_000_000
MAX_REPORT_BYTES = 64 * 1024 * 1024


def read_regular(fd: int, limit: int) -> bytes:
    """Bound bytes and reject non-regular or changing source files."""
    before = os.fstat(fd)
    if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
        raise ValueError("Oversized or non-regular notice input")
    chunks = []
    size = 0
    while True:
        chunk = os.read(fd, min(65536, limit + 1 - size))
        if not chunk:
            break
        chunks.append(chunk)
        size += len(chunk)
        if size > limit:
            raise ValueError("Notice input grew beyond limit")
    after = os.fstat(fd)
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ValueError("Notice input changed during read")
    return b"".join(chunks)


def read_relative(root: Path, relative: Path) -> bytes:
    """Open an explicit source file through no-follow directory descriptors."""
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError("Unsafe source-relative notice path")
    root = Path(os.path.abspath(root))
    if root != root.resolve(strict=True):
        raise ValueError("Notice source root has symlink components")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = os.open(root, flags)
    try:
        for part in relative.parts[:-1]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        file_fd = os.open(
            relative.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd
        )
        try:
            return read_regular(file_fd, MAX_FILE_BYTES)
        finally:
            os.close(file_fd)
    finally:
        os.close(fd)


def declared_notice(package: dict) -> tuple[str, bytes] | None:
    """Honor Cargo license-file, including workspace inheritance/custom names."""
    owner = package["root"]
    manifest = tomllib.loads(read_relative(owner, Path("Cargo.toml")).decode("utf-8"))
    value = manifest["package"].get("license-file")
    if isinstance(value, dict) and value.get("workspace") is True:
        value = None
        while owner != package["origin_root"]:
            owner = owner.parent
            if (owner / "Cargo.toml").exists():
                ancestor = tomllib.loads(
                    read_relative(owner, Path("Cargo.toml")).decode("utf-8")
                )
                value = (
                    ancestor.get("workspace", {}).get("package", {}).get("license-file")
                )
                if value is not None:
                    break
        if value is None:
            raise ValueError("Missing inherited Cargo license-file")
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("Invalid Cargo license-file")
    path = Path(os.path.abspath(owner / value))
    if not path.is_relative_to(package["origin_root"]):
        raise ValueError("Cargo license-file escapes its source origin")
    relative = path.relative_to(package["origin_root"])
    return "_declared/" + relative.as_posix(), read_relative(
        package["origin_root"], relative
    )


def build_packages(report: bytes, workspace: Path, cargo_home: Path) -> list[dict]:
    """Require a completed successful mock binary build and select its artifacts."""
    if len(report) > MAX_REPORT_BYTES:
        raise ValueError("Cargo build report exceeds limit")
    messages = [json.loads(line) for line in report.splitlines() if line.strip()]
    if not messages or messages[-1] != {"reason": "build-finished", "success": True}:
        raise ValueError(
            "Cargo report must end with a successful build-finished message"
        )
    packages = {}
    binary_seen = False
    for message in messages:
        if message.get("reason") != "compiler-artifact":
            continue
        identity = message["package_id"]
        source, fragment = identity.rsplit("#", 1)
        name, version = fragment.rsplit("@", 1)
        root = Path(message["manifest_path"]).parent
        if root != root.resolve(strict=True):
            raise ValueError("Package source root has symlink components")
        if source.startswith("path+"):
            origin_root = workspace
            source = "workspace:" + root.relative_to(workspace).as_posix()
        elif source.startswith("registry+") and root.is_relative_to(
            cargo_home / "registry/src"
        ):
            origin_root = root
        elif source.startswith("git+") and root.is_relative_to(
            cargo_home / "git/checkouts"
        ):
            # Cargo's checkout layout is git/checkouts/<repository>/<revision>.
            parts = root.relative_to(cargo_home / "git/checkouts").parts
            if len(parts) < 2:
                raise ValueError("Invalid Cargo git checkout root")
            origin_root = cargo_home / "git/checkouts" / parts[0] / parts[1]
        else:
            raise ValueError("Cargo artifact source is outside its allowed source root")
        if name == "aiperf-mock-server" and message["target"]["kind"] == ["bin"]:
            binary_seen = True
        packages[identity] = {
            "name": name,
            "version": version,
            "source": source,
            "root": root,
            "origin_root": origin_root,
        }
    if not binary_seen:
        raise ValueError("Cargo report does not include the native mock binary")
    return sorted(
        packages.values(), key=lambda p: (p["name"], p["version"], p["source"])
    )


def collect_notices(
    root: Path, budget: dict, *, recursive: bool = True
) -> dict[str, bytes]:
    """Read regular notice files beneath directory FDs with O_NOFOLLOW bounds."""
    notices = {}
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    if root != root.resolve(strict=True):
        raise ValueError(f"Notice source root has symlink components: {root}")

    def walk(fd: int, prefix: Path, in_notices: bool = False) -> None:
        names = []
        with os.scandir(fd) as entries:
            for entry in entries:
                budget["entries"] += 1
                if budget["entries"] > MAX_ENTRIES:
                    raise ValueError("Notice scan entry limit exceeded")
                names.append(entry.name)
        for name in sorted(names):
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            relative = prefix / name
            matched = in_notices or bool(NOTICE_NAME.fullmatch(name))
            if stat.S_ISLNK(info.st_mode):
                if matched:
                    raise ValueError(f"Refusing symlink notice: {relative}")
                continue
            if stat.S_ISDIR(info.st_mode):
                if recursive and name not in {".git", "target"}:
                    child = os.open(name, directory_flags, dir_fd=fd)
                    try:
                        walk(child, relative, matched)
                    finally:
                        os.close(child)
                continue
            if not matched:
                continue
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"Refusing non-regular notice: {relative}")
            file_fd = os.open(
                name,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                dir_fd=fd,
            )
            try:
                content = read_regular(file_fd, MAX_FILE_BYTES)
            finally:
                os.close(file_fd)
            budget["bytes"] += len(content)
            if budget["bytes"] > MAX_BUNDLE_BYTES:
                raise ValueError("Notice bundle byte limit exceeded")
            notices[relative.as_posix()] = content

    fd = os.open(root, directory_flags)
    try:
        walk(fd, Path())
    finally:
        os.close(fd)
    return notices


def supplement_notices(package: dict, root: Path, records: dict) -> tuple[dict, dict]:
    """Use only checksum/revision-bound, checked-in supplements for omitted files."""
    record = records.get(package["name"] + "@" + package["version"])
    if record is None:
        return {}, {}
    if not package["source"].startswith("registry+"):
        raise ValueError(
            "Registry license supplement cannot replace a different source"
        )
    vcs = read_relative(package["root"], Path(".cargo_vcs_info.json"))
    if hashlib.sha256(vcs).hexdigest() != record["vcs_info_sha256"]:
        raise ValueError("License supplement source revision/metadata mismatch")
    if json.loads(vcs)["git"]["sha1"] != record["revision"]:
        raise ValueError("License supplement revision mismatch")
    files = {}
    for notice in record["files"]:
        data = read_relative(root, Path(notice["path"]))
        if (
            hashlib.sha256(data).hexdigest() != notice["sha256"]
            or len(data) != notice["bytes"]
        ):
            raise ValueError("License supplement content hash mismatch")
        relative = Path(notice["upstream_path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe supplemented notice path")
        files["_supplement/" + relative.as_posix()] = data
    return files, record


def write_bundle(
    packages: list[dict], output: Path, supplements: Path | None = None
) -> dict:
    """Copy raw complete notices plus a deterministic source-relative hash index."""
    budget = {"entries": 0, "bytes": 0}
    records = (
        {}
        if supplements is None
        else json.loads(read_relative(supplements, Path("index.json")))
    )
    planned = []
    for package in packages:
        root = package["root"]
        files = collect_notices(root, budget)
        # Workspace and git crates can inherit a top-level license outside the
        # member directory. Include notice files at EVERY containing directory
        # through the verified origin root, without scanning sibling packages.
        parent = root
        while parent != package["origin_root"]:
            parent = parent.parent
            files.update(
                {
                    "_ancestors/"
                    + parent.relative_to(package["origin_root"]).as_posix()
                    + "/"
                    + name: data
                    for name, data in collect_notices(
                        parent, budget, recursive=False
                    ).items()
                }
            )
        explicit = declared_notice(package)
        if explicit is not None:
            name, content = explicit
            budget["bytes"] += len(content)
            if budget["bytes"] > MAX_BUNDLE_BYTES:
                raise ValueError("Notice bundle byte limit exceeded")
            files[name] = content
        provenance = {}
        if supplements is not None:
            added, provenance = supplement_notices(package, supplements, records)
            budget["bytes"] += sum(len(content) for content in added.values())
            if budget["bytes"] > MAX_BUNDLE_BYTES:
                raise ValueError("Notice bundle byte limit exceeded")
            files.update(added)
        if not files or not any(content.strip() for content in files.values()):
            raise ValueError(
                f"No source notice text for {package['name']} {package['version']}"
            )
        source_hash = hashlib.sha256(package["source"].encode()).hexdigest()[:12]
        key = f"{package['name']}-{package['version']}-{source_hash}"
        if not re.fullmatch(r"[A-Za-z0-9_.+-]+", key):
            raise ValueError("Unsafe Cargo package output identity")
        planned.append((key, package, files, provenance))

    # Finish validating source inputs before publishing any partial bundle.
    output.mkdir(parents=True, exist_ok=False)
    index = {
        "package": "aiperf-mock-server",
        "selection": "successful cargo build --release --bin aiperf-mock-server (normal and build dependencies, no tests)",
        "packages": [],
    }
    for key, package, files, provenance in sorted(planned, key=lambda row: row[0]):
        entry = {
            "name": package["name"],
            "version": package["version"],
            "source": package["source"],
            "files": [],
        }
        if provenance:
            entry["supplement_provenance"] = provenance
        for relative, content in sorted(files.items()):
            destination = Path("sources") / key / relative
            path = output / destination
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            entry["files"].append(
                {
                    "path": destination.as_posix(),
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "bytes": len(content),
                }
            )
        index["packages"].append(entry)
    (output / "index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--build-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--supplements", type=Path)
    args = parser.parse_args()
    workspace = args.workspace.resolve(strict=True)
    cargo_home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")).resolve(
        strict=True
    )
    fd = os.open(args.build_report, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        report = read_regular(fd, MAX_REPORT_BYTES)
    finally:
        os.close(fd)
    index = write_bundle(
        build_packages(report, workspace, cargo_home), args.output, args.supplements
    )
    print(
        f"Bundled complete source notices for {len(index['packages'])} native normal/build packages"
    )


if __name__ == "__main__":
    main()
