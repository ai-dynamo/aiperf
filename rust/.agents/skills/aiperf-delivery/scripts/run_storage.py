# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Open configured run storage with no-follow descendant access.

The storage root is chosen in this order: an explicit ``--root`` argument, the
``AIPERF_RUN_STATE_ROOT`` environment variable, then ``.agents/runs`` beside the
shipped skills directory (ignored by the repository's ``.agents/*`` rule).
"""

from __future__ import annotations

import os
import re
import stat
from contextlib import suppress
from pathlib import Path

ROOT_ENVIRONMENT_VARIABLE = "AIPERF_RUN_STATE_ROOT"
DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "runs"
DIRECTORY_FLAGS = (
    os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
)


class RunLayoutError(ValueError):
    """A path does not have the project/run/worker layout."""


def open_directory(path: Path) -> int:
    """Open each absolute directory component without following symlinks."""
    descriptor = os.open(os.sep, DIRECTORY_FLAGS)
    try:
        for component in path.parts[1:]:
            next_descriptor = os.open(component, DIRECTORY_FLAGS, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = next_descriptor
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def configured_root(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Return the absolute storage root from the argument, environment or default."""
    if explicit is not None and str(explicit):
        return Path(explicit).expanduser().absolute()
    environment = os.environ.get(ROOT_ENVIRONMENT_VARIABLE)
    if environment:
        return Path(environment).expanduser().absolute()
    return DEFAULT_ROOT


def open_root(configured: Path, *, create: bool = False) -> tuple[Path, int]:
    """Resolve the configured root once and retain its directory descriptor."""
    if os.name != "posix" or not all(
        hasattr(os, flag) for flag in ("O_DIRECTORY", "O_NOFOLLOW")
    ):
        raise ValueError("secure run storage requires POSIX no-follow support")
    if create and not configured.exists() and not configured.is_symlink():
        configured.mkdir(mode=0o700, parents=True, exist_ok=True)
    root = configured.resolve(strict=True)
    descriptor = open_directory(root)
    info = os.fstat(descriptor)
    if info.st_uid != os.geteuid() or info.st_mode & 0o022:
        os.close(descriptor)
        raise ValueError(
            "run storage root must be owned by the caller and not writable by others"
        )
    return root, descriptor


def open_child(parent: int, name: str, *, create: bool = False) -> int:
    """Open an owned storage directory relative to its pinned parent."""
    if not name or name in (".", "..") or "/" in name:
        raise ValueError(f"invalid storage component: {name!r}")
    if create:
        with suppress(FileExistsError):
            os.mkdir(name, mode=0o700, dir_fd=parent)
    descriptor = os.open(name, DIRECTORY_FLAGS, dir_fd=parent)
    info = os.fstat(descriptor)
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.geteuid()
        or info.st_mode & 0o022
    ):
        os.close(descriptor)
        raise ValueError(
            f"storage directory must be owned and not writable by others: {name}"
        )
    return descriptor


def open_run(path: Path, configured: Path) -> tuple[Path, int]:
    """Accept configured or canonical root spelling, checking each descendant."""
    supplied = path.absolute()
    if ".." in supplied.parts:
        raise ValueError("run path must not contain parent traversal")
    root, descriptor = open_root(configured)
    try:
        suffix = None
        for spelling in (configured, root):
            try:
                suffix = supplied.relative_to(spelling)
                break
            except ValueError:
                continue
        if suffix is None or len(suffix.parts) < 2 or len(suffix.parts) % 2:
            raise RunLayoutError(
                "run path must identify project/run followed by workers/run pairs"
                " beneath the configured storage root"
            )
        for index, component in enumerate(suffix.parts):
            if index >= 2 and index % 2 == 0:
                if component != "workers":
                    raise RunLayoutError("nested run paths require workers/run pairs")
            else:
                pattern = r"[a-z0-9][a-z0-9-]{0,127}"
                if index % 2:
                    pattern = r"(?:[0-9]{1,32}-)?" + pattern
                if not re.fullmatch(pattern, component):
                    raise RunLayoutError(f"invalid run path identifier: {component!r}")
        for component in suffix.parts:
            next_descriptor = open_child(descriptor, component)
            os.close(descriptor)
            descriptor = next_descriptor
        return root / suffix, descriptor
    except BaseException:
        os.close(descriptor)
        raise
