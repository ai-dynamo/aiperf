#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rename a wheel's distribution name without rebuilding.

Repacks the wheel with:
  - updated METADATA `Name:` field
  - self-referential `Requires-Dist:` names updated to the new distribution
  - renamed `*.dist-info/` and `*.data/` directories
  - per-entry permissions carried over from the input archive
  - regenerated RECORD with fresh sha256/size for every file
  - new filename per PEP 491

Defaults the new name to "<current-name>-nightly". Version, tags, and
other package contents are left untouched.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import logging
import re
import stat
import tempfile
import zipfile
from pathlib import Path

log = logging.getLogger("rename_wheel")

WHEEL_FILENAME_RE = re.compile(
    r"^(?P<name>[^-]+)-(?P<ver>[^-]+)"
    r"(-(?P<build>\d[^-]*))?"
    r"-(?P<py>[^-]+)-(?P<abi>[^-]+)-(?P<plat>[^-]+)\.whl$"
)


def escape_name(name: str) -> str:
    """Escape a distribution name for use in a wheel filename (PEP 491)."""
    return re.sub(r"[^\w\d.]+", "_", name, flags=re.UNICODE)


def sha256_record(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    b64 = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"sha256={b64}"


def _canonical_distribution(name: str) -> str:
    """Normalize a distribution name for exact semantic comparison."""
    return re.sub(r"[-_.]+", "-", name).lower()


def patch_self_requirements(
    metadata: str, old_name: str, new_name: str
) -> tuple[str, int]:
    """Rename only ``Requires-Dist`` requirements on this distribution."""
    pattern = re.compile(
        r"^(Requires-Dist:[ \t]*)([A-Za-z0-9][A-Za-z0-9._-]*)",
        flags=re.MULTILINE,
    )
    old_canonical = _canonical_distribution(old_name)
    replacements = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal replacements
        if _canonical_distribution(match.group(2)) != old_canonical:
            return match.group(0)
        replacements += 1
        return f"{match.group(1)}{new_name}"

    return pattern.sub(replace, metadata), replacements


def patch_source_version_bytes(
    contents: bytes, old_name: str, new_name: str
) -> tuple[bytes, int]:
    """Return source bytes with supported distribution-version lookups renamed."""
    pattern = re.compile(
        r"""\b(?:(?:importlib\.)?metadata\.version|version|get_version)"""
        r"""\(\s*(["'])""" + re.escape(old_name) + r"""\1\s*\)"""
    )

    def replace(match: re.Match[str]) -> str:
        full = match.group(0)
        quote = match.group(1)
        prefix = full[: full.index("(")]
        return f"{prefix}({quote}{new_name}{quote})"

    try:
        text = contents.decode("utf-8")
    except UnicodeDecodeError:
        return contents, 0
    patched, replacements = pattern.subn(replace, text)
    return patched.encode("utf-8"), replacements


def patch_source_version_calls(
    root: Path,
    dist_info: Path,
    old_name: str,
    new_name: str,
) -> dict[str, int]:
    """Rewrite `version("old-name")` -> `version("new-name")` in wheel .py files.

    The wheel typically contains source files that call
    `importlib.metadata.version("<dist>")` to populate `__version__`. After a
    rename, that lookup fails because the installed distribution now uses a
    different name. This walks every .py file outside the .dist-info dir,
    swaps the literal, and returns counts for logging.
    """
    files_touched = 0
    total_replacements = 0
    for py in root.rglob("*.py"):
        try:
            py.relative_to(dist_info)
            continue  # skip files inside the dist-info dir
        except ValueError:
            pass
        contents = py.read_bytes()
        new_contents, n = patch_source_version_bytes(contents, old_name, new_name)
        if n:
            py.write_bytes(new_contents)
            files_touched += 1
            total_replacements += n
            log.debug("  patched %d call(s) in %s", n, py.relative_to(root))
    return {"files": files_touched, "replacements": total_replacements}


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("wheel", type=Path, help="Path to the input .whl file")
    p.add_argument(
        "--new-name",
        help="New distribution name. Defaults to '<current>-nightly'.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        help="Where to write the renamed wheel (default: same dir as input).",
    )
    p.add_argument(
        "--remove",
        action="store_true",
        help="Delete the input wheel after a successful rename.",
    )
    p.add_argument(
        "--no-patch-source",
        action="store_true",
        help=(
            "Skip rewriting in-wheel .py files. By default, occurrences of "
            '`version("<old-name>")` are replaced with `version("<new-name>")` '
            "so importlib.metadata lookups keep working after the rename."
        ),
    )
    verbosity = p.add_mutually_exclusive_group()
    verbosity.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase log verbosity. -v=DEBUG, -vv=DEBUG with per-file detail.",
    )
    verbosity.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Only log warnings and errors.",
    )
    p.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Explicit log level (overrides -v/-q).",
    )
    args = p.parse_args()

    if args.log_level:
        level = getattr(logging, args.log_level)
    elif args.quiet:
        level = logging.WARNING
    elif args.verbose >= 1:
        level = logging.DEBUG
    else:
        level = logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    trace_files = args.verbose >= 2

    src: Path = args.wheel
    log.debug("input wheel: %s", src)
    if not src.is_file():
        log.error("not a file: %s", src)
        return 1

    m = WHEEL_FILENAME_RE.match(src.name)
    if not m:
        log.error("not a valid wheel filename: %s", src.name)
        return 1

    version = m.group("ver")
    build = m.group("build")
    py_tag, abi_tag, plat_tag = m.group("py"), m.group("abi"), m.group("plat")
    log.debug(
        "parsed filename: version=%s build=%s py=%s abi=%s plat=%s",
        version,
        build,
        py_tag,
        abi_tag,
        plat_tag,
    )

    out_dir = args.output_dir or src.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    log.debug("output dir: %s", out_dir)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        log.debug("extracting to %s", root)
        # `extractall` discards the archive's permission bits, and repacking with
        # `writestr(str, ...)` would invent mode 0o600. Capture each member's
        # `external_attr` here so the repack can replay it verbatim.
        src_infos: dict[str, zipfile.ZipInfo] = {}
        with zipfile.ZipFile(src) as zf:
            zf.extractall(root)
            log.debug("extracted %d entries", len(zf.namelist()))
            for info in zf.infolist():
                if not info.is_dir():
                    src_infos[info.filename] = info

        dist_info_dirs = [
            d for d in root.iterdir() if d.is_dir() and d.name.endswith(".dist-info")
        ]
        if len(dist_info_dirs) != 1:
            log.error(
                "expected exactly one .dist-info dir, found %d", len(dist_info_dirs)
            )
            return 1
        dist_info = dist_info_dirs[0]
        log.debug("found dist-info: %s", dist_info.name)

        metadata_path = dist_info / "METADATA"
        metadata_text = metadata_path.read_text(encoding="utf-8")
        name_match = re.search(r"^Name:[ \t]*(.+)$", metadata_text, flags=re.MULTILINE)
        if not name_match:
            log.error("METADATA has no Name field")
            return 1
        current_name = name_match.group(1).strip()
        # Re-suffixing an already-renamed wheel would yield `aiperf-nightly-nightly`.
        if args.new_name:
            new_name = args.new_name
        elif current_name.endswith("-nightly"):
            new_name = current_name
        else:
            new_name = f"{current_name}-nightly"
        log.info("distribution name: %s -> %s", current_name, new_name)

        new_metadata_text = re.sub(
            r"^Name:[ \t]*.+$",
            f"Name: {new_name}",
            metadata_text,
            count=1,
            flags=re.MULTILINE,
        )
        new_metadata_text, rewritten_requirements = patch_self_requirements(
            new_metadata_text, current_name, new_name
        )
        metadata_path.write_text(new_metadata_text, encoding="utf-8")
        log.debug(
            "rewrote %s (%d bytes, %d self requirement(s))",
            metadata_path.name,
            len(new_metadata_text),
            rewritten_requirements,
        )

        new_file_name_part = escape_name(new_name)
        new_dist_info = root / f"{new_file_name_part}-{version}.dist-info"
        if new_dist_info.exists() and new_dist_info != dist_info:
            log.error("target dist-info already exists: %s", new_dist_info.name)
            return 1
        if new_dist_info != dist_info:
            log.debug(
                "renaming dist-info: %s -> %s", dist_info.name, new_dist_info.name
            )
            dist_info.rename(new_dist_info)

        # Maps a repacked relative path back to its arcname in the input archive,
        # so renamed directories still find their original permission bits.
        dir_renames: list[tuple[str, str]] = []
        if new_dist_info != dist_info:
            dir_renames.append((f"{new_dist_info.name}/", f"{dist_info.name}/"))

        # PEP 427 keys the data directory off the distribution name too; leaving it
        # under the source distribution name works by accident and is a latent trap.
        data_dirs = [
            d for d in root.iterdir() if d.is_dir() and d.name.endswith(".data")
        ]
        if len(data_dirs) > 1:
            log.error("expected at most one .data dir, found %d", len(data_dirs))
            return 1
        for data_dir in data_dirs:
            new_data = root / f"{new_file_name_part}-{version}.data"
            if new_data == data_dir:
                continue
            if new_data.exists():
                log.error("target data dir already exists: %s", new_data.name)
                return 1
            log.debug("renaming data dir: %s -> %s", data_dir.name, new_data.name)
            data_dir.rename(new_data)
            dir_renames.append((f"{new_data.name}/", f"{data_dir.name}/"))

        def source_arcname(rel: str) -> str:
            for new_prefix, old_prefix in dir_renames:
                if rel.startswith(new_prefix):
                    return old_prefix + rel[len(new_prefix) :]
            return rel

        if not args.no_patch_source and current_name != new_name:
            patched = patch_source_version_calls(
                root, new_dist_info, current_name, new_name
            )
            log.info(
                "patched version() lookups: %d replacement(s) across %d file(s)",
                patched["replacements"],
                patched["files"],
            )

        record_rel = f"{new_dist_info.name}/RECORD"

        parts = [new_file_name_part, version]
        if build:
            parts.append(build)
        parts.extend([py_tag, abi_tag, plat_tag])
        new_wheel_path = out_dir / ("-".join(parts) + ".whl")
        log.debug("output wheel path: %s", new_wheel_path)

        files = sorted(f for f in root.rglob("*") if f.is_file())
        log.debug("packing %d files", len(files))

        with zipfile.ZipFile(new_wheel_path, "w", zipfile.ZIP_DEFLATED) as zf:
            record_rows: list[tuple[str, str, str]] = []
            total_bytes = 0
            for f in files:
                rel = f.relative_to(root).as_posix()
                if rel == record_rel:
                    continue
                data = f.read_bytes()
                hashval = sha256_record(data)
                record_rows.append((rel, hashval, str(len(data))))
                src_info = src_infos.get(source_arcname(rel))
                info = zipfile.ZipInfo(rel)
                if src_info is not None:
                    info.date_time = src_info.date_time
                    info.external_attr = src_info.external_attr
                    info.create_system = src_info.create_system
                if info.external_attr >> 16 == 0:
                    # Some producers emit external_attr 0; writing mode 0 would be
                    # worse than a sane regular-file default.
                    info.external_attr = (stat.S_IFREG | 0o644) << 16
                    info.create_system = 3  # Unix, so the mode bits are honored
                info.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(info, data)
                total_bytes += len(data)
                if trace_files:
                    log.debug("  + %s (%d bytes, %s)", rel, len(data), hashval)

            record_rows.append((record_rel, "", ""))
            buf = io.StringIO()
            csv.writer(buf, lineterminator="\n").writerows(record_rows)
            zf.writestr(record_rel, buf.getvalue())
            log.debug(
                "wrote RECORD with %d entries (%d uncompressed bytes total)",
                len(record_rows),
                total_bytes,
            )

    log.info("wrote: %s", new_wheel_path)

    if args.remove and new_wheel_path.resolve() != src.resolve():
        src.unlink()
        log.info("removed: %s", src)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
