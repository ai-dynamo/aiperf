# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Manifest/mtime coherence for cooperatively owned Cargo proof invocations.

This does not inspect Cargo's private fingerprint format or attest hermetic
builds. Unknown adopted targets receive conservative input invalidation, never
cache deletion. Bare Cargo writers do not participate in the advisory leases.

Build, test, check and Clippy producers share source/target custody. Producer receipts
retain Cargo's resolved per-artifact feature arrays: argv feature flags alone
do not establish an empty production feature set. Missing arrays stay unknown,
not empty; consumers must check the intended artifact and exact producer command.
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import os
import select
import signal
import stat
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

MANIFEST_ENV = "AIPERF_TEST_BUILD_INPUT_MANIFEST"
RECEIPTS_ENV = "AIPERF_TEST_BUILD_INPUT_RECEIPTS"
LEASE_OWNER_ENV = "AIPERF_TEST_PROOF_LEASE_OWNER_PID"
MAX_JSON_BYTES = 64 * 1024**2
MAX_INPUT_BYTES = 1024**3
MAX_TOTAL_INPUT_BYTES = 8 * 1024**3
MAX_ENTRIES = 250_000
MAX_DECISION_STDOUT_BYTES = 8 * 1024
SCHEMA = 1
SCOPE = "repository-controlled source-manifest/mtime coherence"
LEASE_PARENT_SIGNAL = signal.SIGTERM
_lease_watch_lock = threading.Lock()
_lease_watch: tuple[int, int] | None = None  # Owner process PID and its pidfd.


class FreshnessError(RuntimeError):
    """Refuse ambiguous source/target custody instead of certifying reuse."""


def _declared_owner() -> int | None:
    """The owner pid the process that spawned this one declared for it.

    ``getppid()`` alone cannot separate an owner that is still alive from one
    that already exited and was replaced by a subreaper: both report a live
    parent. The spawning shell or driver therefore states its own pid in
    ``AIPERF_TEST_PROOF_LEASE_OWNER_PID``, and ``arm_lease_lifetime`` compares
    against that explicit value instead of inferring one.
    """
    raw = os.environ.get(LEASE_OWNER_ENV)
    if raw is None:
        return None
    try:
        owner = int(raw)
    except ValueError as error:
        raise FreshnessError(
            f"{LEASE_OWNER_ENV} must be a decimal process id, not {raw!r}"
        ) from error
    if owner <= 0:
        raise FreshnessError(f"{LEASE_OWNER_ENV} must be a positive process id")
    return owner


def _pidfd_open(pid: int) -> int:
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    # Some Linux Python distributions omit these bindings although libc/kernel
    # provide them. Retain descriptor authority, never substitute kill(pid).
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        call = libc.pidfd_open
    except AttributeError as error:
        raise OSError(errno.ENOSYS, "Linux pidfd_open binding unavailable") from error
    call.argtypes = [ctypes.c_int, ctypes.c_uint]
    call.restype = ctypes.c_int
    fd = call(pid, 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "open process pidfd")
    return fd


def _watch_owner_process(pidfd: int, readiness: select.poll) -> None:
    """Cancel through the existing SIGTERM path when the owner process exits."""
    global _lease_watch
    try:
        readiness.poll()
    finally:
        # A watch failure must not silently leave unowned leases behind either.
        with _lease_watch_lock:
            _lease_watch = None
            os.close(pidfd)
        os.kill(os.getpid(), LEASE_PARENT_SIGNAL)


def _before_lease_fork() -> None:
    _lease_watch_lock.acquire()


def _after_lease_fork_parent() -> None:
    _lease_watch_lock.release()


def _after_lease_fork_child() -> None:
    global _lease_watch, _lease_watch_lock
    # Watcher threads do not survive fork. Drop the inherited descriptor/state
    # so an explicitly forked child can bind its own owner, without a stale lock.
    if _lease_watch is not None:
        os.close(_lease_watch[1])
    _lease_watch = None
    _lease_watch_lock = threading.Lock()


if sys.platform == "linux":
    os.register_at_fork(
        before=_before_lease_fork,
        after_in_parent=_after_lease_fork_parent,
        after_in_child=_after_lease_fork_child,
    )


def arm_lease_lifetime(owner_pid: int | None = None) -> None:
    """Bind leases to the spawning *process*, not its individual creator thread.

    Linux PR_SET_PDEATHSIG follows the thread that created a child, so retiring
    a thread in a still-live runner can spuriously cancel an exec'd proof owner.
    A pidfd instead becomes readable when the whole owner process exits. One
    daemon watch thread per proof process forwards that event as SIGTERM, keeping
    run_command's cancellation/reaping and the kernel's lease release intact.
    It creates no helper process, cannot hold up normal interpreter exit, and
    repeated arms reuse the same watch. Off Linux this remains a no-op.

    An explicit owner (argument or LEASE_OWNER_ENV) must match getppid before
    and after opening the pidfd. Without one, reject init/reparenting and compare
    getppid around acquisition as before; an already-adopted subreaper still
    requires the spawner's explicit declaration. A declared PID 1 is allowed.
    Refuse missing pidfd support or an already-dead/replaced owner before leases.
    """
    global _lease_watch
    if sys.platform != "linux":
        return
    if owner_pid is None:
        owner_pid = _declared_owner()
    owner = os.getppid()
    refusal = (
        "proof lease owner exited before the lease lifetime could be bound; "
        "refusing to take custody nothing would release"
    )
    if (owner_pid is not None and owner != owner_pid) or (
        owner_pid is None and owner == 1
    ):
        raise FreshnessError(refusal)
    with _lease_watch_lock:
        if _lease_watch is not None:
            if _lease_watch[0] != owner:
                raise FreshnessError(refusal)
            return
        try:
            pidfd = _pidfd_open(owner)
        except OSError as error:
            detail = (
                f"errno {errno.errorcode.get(error.errno, 'UNKNOWN')} "
                f"({error.errno}): {error.strerror}"
            )
            if error.errno == errno.ESRCH:
                raise FreshnessError(f"{refusal} ({detail})") from error
            raise FreshnessError(
                f"cannot watch proof lease owner process via pidfd ({detail})"
            ) from error
        try:
            readiness = select.poll()
            readiness.register(pidfd, select.POLLIN)
            if os.getppid() != owner or readiness.poll(0):
                raise FreshnessError(refusal)
            watcher = threading.Thread(
                target=_watch_owner_process,
                args=(pidfd, readiness),
                name="aiperf-lease-owner",
                daemon=True,
            )
            _lease_watch = (owner, pidfd)
            watcher.start()
        except BaseException:
            _lease_watch = None
            os.close(pidfd)
            raise


def _encoded(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _sha(value: Any) -> str:
    return hashlib.sha256(_encoded(value)).hexdigest()


def _decision_stdout(record: dict[str, Any], invocation: Path) -> str:
    """Bound terminal/log output; complete decision detail stays in its receipt."""
    target = record["target"]
    directory = str(invocation)
    head = record["source_head"]
    summary = {
        "schema": SCHEMA,
        "decision": record["decision"],
        "input_count": record["input_count"],
        "changed_count": len(record["changed_paths"]),
        "removed_count": len(record["removed_paths"]),
        "rolled_back_count": len(record["rolled_back_paths"]),
        "repaired_count": record["repaired_count"],
        "source_state": record["source_state"],
        "source_head": head[:128] if isinstance(head, str) else None,
        "source_digest": record["source_digest"],
        "manifest_sha256": record["manifest_sha256"],
        "context_sha256": record["context_sha256"],
        "target": target[:384],
        "target_sha256": _sha(target),
        "receipt_directory": directory[:384],
        "receipt_directory_sha256": _sha(directory),
        "paths_truncated": len(target) > 384 or len(directory) > 384,
        "detail": "full decision and repair arrays in receipt_directory/decision.json",
    }
    line = "BUILD_INPUT_DECISION " + json.dumps(summary, sort_keys=True)
    if len(line.encode()) > MAX_DECISION_STDOUT_BYTES:
        raise FreshnessError("build-input decision summary exceeds stdout byte bound")
    return line


def _regular(path: Path, *, writable: bool = False, create: bool = False) -> int:
    flags = os.O_RDWR if writable else os.O_RDONLY
    flags |= os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    if create:
        flags |= os.O_CREAT
    try:
        fd = os.open(path, flags, 0o600)
    except OSError as error:
        raise FreshnessError(
            f"cannot open regular proof input (errno {error.errno}): {path}; check path type, permissions and ownership"
        ) from error
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise FreshnessError(f"expected regular proof input: {path}")
    return fd


def _regular_source(root: Path, name: str) -> int:
    """Open each component relative to a no-follow directory descriptor."""
    parts = PurePosixPath(name).parts
    _input_path(root, name)
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in parts[:-1]:
            child = os.open(
                part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory
            )
            os.close(directory)
            directory = child
        fd = os.open(
            parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
        )
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise FreshnessError(f"source input is not regular: {name}")
        return fd
    finally:
        os.close(directory)


def _file_digest(
    path: Path,
    limit: int = MAX_INPUT_BYTES,
    *,
    source_root: Path | None = None,
    source_name: str | None = None,
) -> str:
    fd = (
        _regular_source(source_root, source_name)
        if source_root is not None and source_name is not None
        else _regular(path)
    )
    try:
        before = os.fstat(fd)
        if before.st_size > limit:
            raise FreshnessError(f"input exceeds {limit}-byte bound: {path}")
        digest = hashlib.sha256()
        remaining = before.st_size
        while remaining:
            block = os.read(fd, min(remaining, 1024**2))
            if not block:
                raise FreshnessError(f"input truncated while hashing: {path}")
            remaining -= len(block)
            digest.update(block)
        if os.read(fd, 1):
            raise FreshnessError(f"input grew while hashing: {path}")
        after = os.fstat(fd)
        live = path.lstat()
        fields = (
            "st_dev",
            "st_ino",
            "st_size",
            "st_mtime_ns",
            "st_ctime_ns",
            "st_mode",
        )
        if any(
            getattr(before, field) != getattr(after, field)
            or getattr(after, field) != getattr(live, field)
            for field in fields
        ):
            raise FreshnessError(f"input changed while hashing: {path}")
        return digest.hexdigest()
    finally:
        os.close(fd)


def _json_read(path: Path) -> Any:
    fd = _regular(path)
    try:
        if not 0 < os.fstat(fd).st_size <= MAX_JSON_BYTES:
            raise FreshnessError(f"proof JSON must be bounded and nonempty: {path}")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            raw = handle.read(MAX_JSON_BYTES + 1)
        if len(raw) > MAX_JSON_BYTES:
            raise FreshnessError(f"proof JSON grew past bound: {path}")
        return json.loads(raw)
    finally:
        os.close(fd)


def _private_directory(path: Path) -> None:
    # Do not resolve away a symlink presented as a private state directory.
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.geteuid()
        or info.st_mode & 0o077
    ):
        raise FreshnessError(
            f"proof state must be an owner-private real directory: {path}"
        )


def _atomic_json(path: Path, value: Any) -> None:
    raw = _encoded(value)
    if len(raw) > MAX_JSON_BYTES:
        raise FreshnessError("proof JSON exceeds bound")
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex)
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "wb", closefd=False) as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(fd)
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        os.close(fd)
        temporary.unlink(missing_ok=True)


def _input_path(root: Path, name: str) -> Path:
    relative = PurePosixPath(name)
    if (
        not name
        or relative.is_absolute()
        or any(part in {".", ".."} for part in relative.parts)
    ):
        raise FreshnessError(f"unsafe source-manifest path: {name!r}")
    path = root.joinpath(*relative.parts)
    for parent in path.parents:
        if parent == root:
            break
        if parent.is_symlink():
            raise FreshnessError(f"source input traverses a symlink: {name}")
    return path


def _capture(root: Path, supplied: Path | None) -> dict[str, Any]:
    deleted = []
    if supplied is not None:
        declaration = _json_read(supplied)
        entries = declaration.get("entries") if isinstance(declaration, dict) else None
        if not isinstance(entries, list) or not 0 < len(entries) <= MAX_ENTRIES:
            raise FreshnessError(
                "supplied source manifest must have bounded nonempty entries"
            )
        names = [entry["path"] for entry in entries]
        expected = {entry["path"]: entry for entry in entries}
        revision = declaration.get("head")
        source_state = "verified-supplied-manifest"
        # A synced checkout can retain deleted inputs from an earlier source
        # set. Do not certify a declaration while Cargo can see unlisted files
        # in its build-facing tree; never delete them automatically.
        visited = 0
        pending = [
            root / name
            for name in ("crates", "contracts", ".cargo", "tests/fixtures")
            if (root / name).exists()
        ]
        while pending:
            directory = pending.pop()
            if directory.is_symlink():
                raise FreshnessError("supplied build-facing tree traverses a symlink")
            for path in directory.iterdir():
                visited += 1
                if visited > MAX_ENTRIES:
                    raise FreshnessError("build-facing input inventory exceeds bound")
                info = path.lstat()
                if stat.S_ISDIR(info.st_mode):
                    pending.append(path)
                elif str(path.relative_to(root)) not in expected:
                    raise FreshnessError(
                        f"unmanifested build-facing input: {path.relative_to(root)}; use a complete verified sync or a fresh owned source namespace"
                    )
    else:
        result = subprocess.run(
            [
                "git",
                "ls-files",
                "-c",
                "-o",
                "--exclude-standard",
                "--deduplicate",
                "-z",
            ],
            cwd=root,
            capture_output=True,
        )
        revision_result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True
        )
        if result.returncode or revision_result.returncode:
            raise FreshnessError(
                f"non-Git source requires {MANIFEST_ENV} with an independently bound manifest"
            )
        deleted = sorted(
            os.fsdecode(name)
            for name in subprocess.check_output(
                ["git", "ls-files", "--deleted", "-z"], cwd=root
            ).split(b"\0")
            if name
        )
        names = [
            os.fsdecode(name)
            for name in result.stdout.split(b"\0")
            if name and os.fsdecode(name) not in deleted
        ]
        expected = None
        revision = revision_result.stdout.strip()
        source_state = (
            "dirty"
            if subprocess.check_output(["git", "status", "--porcelain"], cwd=root)
            else "clean"
        )
    if not 0 < len(names) <= MAX_ENTRIES or len(set(names)) != len(names):
        raise FreshnessError("source input set must be bounded, unique and nonempty")
    content = []
    metadata = {}
    total_bytes = 0
    for name in sorted(names):
        path = _input_path(root, name)
        try:
            info = path.lstat()
        except OSError as error:
            raise FreshnessError(
                f"cannot capture source input (errno {error.errno}): {name}; retry after edits settle or complete the source checkout"
            ) from error
        if stat.S_ISDIR(info.st_mode):
            raise FreshnessError(
                f"untracked nested checkout/directory is not covered: {name}; ignore auxiliary checkouts in Git or materialize and stage the intended build inputs"
            )
        if stat.S_ISLNK(info.st_mode):
            # Literal links are bound, not their external contents. Refuse all
            # links in the build-facing tree instead of following arbitrary input.
            if name.startswith(("crates/", ".cargo/", "contracts/")) or name.endswith(
                (".rs", ".toml")
            ):
                raise FreshnessError(
                    f"symlinked build input requires explicit safe materialization: {name}"
                )
            entry = {"path": name, "kind": "symlink", "target": os.readlink(path)}
        elif stat.S_ISREG(info.st_mode):
            total_bytes += info.st_size
            if total_bytes > MAX_TOTAL_INPUT_BYTES:
                raise FreshnessError(
                    "repository-controlled input set exceeds total byte bound"
                )
            entry = {
                "path": name,
                "kind": "file",
                "mode": stat.S_IMODE(info.st_mode),
                "sha256": _file_digest(path, source_root=root, source_name=name),
            }
        else:
            raise FreshnessError(f"unsupported source input kind: {name}")
        if expected is not None and entry != expected[name]:
            raise FreshnessError(
                f"source bytes/mode differ from supplied manifest: {name}"
            )
        content.append(entry)
        metadata[name] = {"mtime_ns": info.st_mtime_ns, "ctime_ns": info.st_ctime_ns}
    return {
        "head": revision,
        "source_state": source_state,
        "entries": content,
        "metadata": metadata,
        "git_deleted_paths": deleted,
        "digest": _sha(content),
    }


def _target_inventory(target: Path, state: Path) -> tuple[str, int]:
    """Observe filesystem generations, not Cargo's private fingerprint schema."""
    records = []
    watermark = 0
    pending = [target]
    visited = 0
    while pending:
        directory = pending.pop()
        for path in sorted(directory.iterdir()):
            if path == state or path.name in {".cargo-lock", ".rustc_info.json"}:
                continue
            visited += 1
            if visited > MAX_ENTRIES:
                raise FreshnessError(
                    "target inventory exceeds bound; use a fresh owned target namespace"
                )
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode):
                raise FreshnessError(
                    f"target custody traverses a symlink; use a fresh owned target: {path}"
                )
            if stat.S_ISDIR(info.st_mode):
                pending.append(path)
            elif stat.S_ISREG(info.st_mode):
                records.append(
                    (
                        str(path.relative_to(target)),
                        info.st_dev,
                        info.st_ino,
                        info.st_size,
                        info.st_mode,
                        info.st_mtime_ns,
                        info.st_ctime_ns,
                    )
                )
                watermark = max(watermark, info.st_mtime_ns)
            else:
                raise FreshnessError(
                    f"unsupported target entry; use a fresh owned target: {path}"
                )
            if len(records) + len(pending) > MAX_ENTRIES:
                raise FreshnessError(
                    "target inventory exceeds bound; use a fresh owned target namespace"
                )
    return _sha(sorted(records)), watermark


def _environment_hashes() -> dict[str, str]:
    # Bind artifact-affecting settings, not Make filters or authentication /
    # transport settings. Never emit an unsalted digest of credential-class data.
    settings = {
        "CARGO_HOME",
        "CARGO_TARGET_DIR",
        "CARGO_BUILD_TARGET",
        "CARGO_BUILD_JOBS",
        "CARGO_INCREMENTAL",
        "CARGO_ENCODED_RUSTFLAGS",
        "CARGO_ENCODED_RUSTDOCFLAGS",
        "RUSTC",
        "RUSTDOC",
        "RUSTC_WRAPPER",
        "RUSTC_WORKSPACE_WRAPPER",
        "RUSTFLAGS",
        "RUSTDOCFLAGS",
        "RUSTUP_HOME",
        "RUSTUP_TOOLCHAIN",
        "CC",
        "CXX",
        "CFLAGS",
        "CPPFLAGS",
        "AR",
    }
    return {
        name: hashlib.sha256(value.encode()).hexdigest()
        for name, value in os.environ.items()
        if not any(
            part in name.upper()
            for part in ("TOKEN", "PASSWORD", "SECRET", "AUTH", "PROXY", "CREDENTIAL")
        )
        and (
            name in settings
            or name.startswith(
                ("CARGO_BUILD_", "CARGO_PROFILE_", "CC_", "CFLAGS_", "CXX_")
            )
            or (
                name.startswith("CARGO_TARGET_")
                and name.endswith(("_RUSTFLAGS", "_LINKER"))
            )
        )
    }


def _config_hashes(cwd: Path, command: list[str] | None = None) -> dict[str, Any]:
    paths = [
        *(
            directory / name
            for directory in (cwd.absolute(), *cwd.absolute().parents)
            for name in (".cargo/config", ".cargo/config.toml")
        ),
        Path(os.environ.get("CARGO_HOME", str(Path.home() / ".cargo"))) / "config",
        Path(os.environ.get("CARGO_HOME", str(Path.home() / ".cargo"))) / "config.toml",
    ]
    for index, arg in enumerate(command or []):
        value = (
            command[index + 1]
            if arg == "--config"
            else (arg.split("=", 1)[1] if arg.startswith("--config=") else None)
        )
        if value is not None:
            candidate = Path(value) if Path(value).is_absolute() else cwd / value
            if candidate.is_file():
                paths.append(candidate)
    configs = {}
    for path in paths:
        if not path.exists() and not path.is_symlink():
            continue
        try:
            # Cargo follows user/CLI config links (dotfile managers). Bind both
            # the presented link and its resolved regular-file contents. Source
            # and proof-state inputs retain their separate no-follow rules.
            resolved = path.resolve(strict=True)
            link = os.readlink(path) if path.is_symlink() else None
            digest = _file_digest(resolved)
            if (
                path.resolve(strict=True) != resolved
                or (os.readlink(path) if path.is_symlink() else None) != link
            ):
                raise FreshnessError("Cargo configuration link changed while hashing")
            configs[str(path)] = {
                "resolved": str(resolved),
                "link": link,
                "sha256": digest,
            }
        except OSError as error:
            raise FreshnessError(
                f"cannot bind Cargo configuration (errno {error.errno}): {path}; check the link target and readable regular-file contents"
            ) from error
    return configs


def _cargo_context(command: list[str], cwd: Path) -> tuple[Path, Path, dict[str, Any]]:
    if (
        len(command) < 2
        or command[0] != "cargo"
        or command[1] not in {"build", "test", "check", "clippy"}
    ):
        raise FreshnessError(
            "freshness producer requires cargo build, test, check or clippy with explicit family arguments"
        )
    manifest = None
    cli_configs = []
    argv_target = None
    for index, arg in enumerate(command):
        if arg == "--manifest-path":
            manifest = Path(command[index + 1])
        elif arg.startswith("--manifest-path="):
            manifest = Path(arg.split("=", 1)[1])
        elif arg == "--config":
            cli_configs.extend([arg, command[index + 1]])
        elif arg.startswith("--config="):
            cli_configs.append(arg)
        elif arg == "--target-dir":
            argv_target = Path(command[index + 1])
        elif arg.startswith("--target-dir="):
            argv_target = Path(arg.split("=", 1)[1])
    metadata_env = os.environ.copy()
    if argv_target is not None:
        # metadata has no --target-dir option. Its environment override has the
        # same precedence as the producer's argv over environment/config.
        argv_target = Path(os.path.abspath(cwd / argv_target))
        metadata_env["CARGO_TARGET_DIR"] = str(argv_target)
    metadata = subprocess.run(
        [
            "cargo",
            "metadata",
            "--no-deps",
            "--locked",
            "--format-version",
            "1",
            *(["--manifest-path", str(manifest)] if manifest is not None else []),
            *cli_configs,
        ],
        cwd=cwd,
        env=metadata_env,
        capture_output=True,
        text=True,
    )
    if metadata.returncode:
        raise FreshnessError(
            f"cannot resolve Cargo source/target context (metadata exit {metadata.returncode}); inspect Cargo configuration and use an explicit owned target"
        )
    data = json.loads(metadata.stdout)
    root = Path(data["workspace_root"]).resolve()
    target = Path(os.path.abspath(data["target_directory"]))
    if argv_target is not None and target != argv_target:
        raise FreshnessError(
            "Cargo metadata did not resolve argv --target-dir; refuse mismatched target custody"
        )
    if target.is_symlink() or target == root or root.is_relative_to(target):
        raise FreshnessError(
            "Cargo target must be a distinct non-symlink descendant or explicit owned external directory"
        )
    for package in data["packages"]:
        if not Path(package["manifest_path"]).resolve().is_relative_to(root):
            raise FreshnessError(
                "workspace member outside source root is not covered by this input gate"
            )
    configuration = []
    for index, arg in enumerate(command[2:]):
        if (
            arg in {"--release", "--all-features", "--no-default-features"}
            or arg.startswith(("--features=", "--profile=", "--target="))
            or (arg.startswith("-F") and arg != "-F")
        ):
            configuration.append(arg)
        elif arg in {"--features", "--profile", "--target", "-F"}:
            configuration.extend([arg, command[index + 3]])
    env = _environment_hashes()
    configs = _config_hashes(cwd, command)
    context = {
        "configuration": configuration,
        "target_directory": str(target),
        "cli_config_sha256": _sha(cli_configs),
        "environment_hashes": env,
        "configs": configs,
        "cargo": subprocess.check_output(["cargo", "-vV"], cwd=cwd, text=True),
        "rustc": subprocess.check_output(
            [os.environ.get("RUSTC", "rustc"), "-vV"], cwd=cwd, text=True
        ),
    }
    return root, target, context


@dataclass(frozen=True)
class BuildInputVerdict:
    """A verified producer receipt, consumed by the independent snapshot owner."""

    path: Path
    sha256: str

    def provenance(
        self, artifact_log: Path, command: list[str], *, source_root: Path | None = None
    ) -> dict[str, Any]:
        if _file_digest(self.path, MAX_JSON_BYTES) != self.sha256:
            raise FreshnessError("build-input verdict receipt changed")
        record = _json_read(self.path)
        if (
            record.get("schema") != SCHEMA
            or record.get("scope") != SCOPE
            or record.get("verdict") != "producer-verified"
        ):
            raise FreshnessError("invalid build-input verdict")
        if record.get("producer_log_sha256") != _file_digest(
            artifact_log, MAX_JSON_BYTES
        ) or record.get("command_sha256") != _sha(command):
            raise FreshnessError(
                "build-input verdict does not bind this producer artifact log/argv"
            )
        if (
            _file_digest(Path(record["manifest"]), MAX_JSON_BYTES)
            != record["manifest_sha256"]
        ):
            raise FreshnessError("build-input manifest reference changed")
        if source_root is not None and record.get("source_root") != str(
            source_root.resolve()
        ):
            raise FreshnessError(
                "build-input verdict does not bind this producer source root"
            )
        return {
            "receipt": str(self.path),
            "sha256": self.sha256,
            "scope": SCOPE,
            "source_digest": record["source_digest"],
            "manifest": record["manifest"],
            "manifest_sha256": record["manifest_sha256"],
            "source_head": record["source_head"],
            "source_state": record["source_state"],
            "decision": record["decision"],
            "input_count": record["input_count"],
            "repaired_count": record["repaired_count"],
            "target": record["target"],
            "context_sha256": record["context_sha256"],
        }


class BuildInputGate:
    """Hold cooperative source/target custody through producer and owned chain."""

    def __init__(
        self,
        command: list[str],
        *,
        cwd: Path | None = None,
        source_manifest: Path | None = None,
        root: Path | None = None,
        target: Path | None = None,
        context: dict[str, Any] | None = None,
        lock_root: Path | None = None,
        receipt_root: Path | None = None,
    ) -> None:
        self.command = list(command)
        self.cwd = cwd or Path.cwd()
        self.root, self.target, self.context = (
            (root.resolve(), Path(os.path.abspath(target)), context)
            if root is not None and target is not None and context is not None
            else _cargo_context(command, self.cwd)
        )
        declared = os.environ.get(MANIFEST_ENV)
        self.supplied = (
            source_manifest
            if source_manifest is not None
            else (Path(declared) if declared else None)
        )
        self.lock_root = lock_root or Path.home() / ".cache/aiperf-proof-input-locks"
        self.state = self.target / ".aiperf-proof-inputs"
        self.receipt_root = Path(
            os.path.abspath(
                receipt_root
                or os.environ.get(
                    RECEIPTS_ENV,
                    str(Path.home() / ".local/state/aiperf/build-input-receipts"),
                )
            )
        )
        self.lock_fds: list[int] = []
        self.verified = False
        self.aborted = False

    def __enter__(self) -> BuildInputGate:
        import fcntl

        # Every lease holder is bound to its owner before the first lease is
        # taken, so no acquisition path can leave custody behind.
        arm_lease_lifetime()
        try:
            if (
                any(path.is_symlink() for path in (self.target, *self.target.parents))
                or self.target == self.root
                or self.root.is_relative_to(self.target)
            ):
                raise FreshnessError(
                    "unsafe target authority; select an explicit fresh owned target"
                )
            self.target.mkdir(parents=True, exist_ok=True)
            _private_directory(self.state)
            _private_directory(self.lock_root)
            for path in (
                self.lock_root / (_sha(str(self.root)) + ".lock"),
                self.state / "owner.lock",
            ):
                fd = _regular(path, writable=True, create=True)
                self.lock_fds.append(fd)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise FreshnessError(
                        "source/target already held by another proof gate; retry after its owner exits"
                    ) from error
            if (
                any(
                    path.is_symlink()
                    for path in (self.receipt_root, *self.receipt_root.parents)
                )
                or self.receipt_root.is_relative_to(self.target)
                or self.receipt_root.is_relative_to(self.root)
            ):
                raise FreshnessError(
                    "durable receipts require a distinct private directory outside source and Cargo target"
                )
            _private_directory(self.receipt_root)
            self.invocation = self.receipt_root / uuid.uuid4().hex
            _private_directory(self.invocation)
            self.before = _capture(self.root, self.supplied)
            generation, watermark = _target_inventory(self.target, self.state)
            context_sha = _sha(self.context)
            stamp_path = self.state / "last-success.json"
            previous = _json_read(stamp_path) if stamp_path.exists() else None
            if previous is not None and (
                not isinstance(previous, dict)
                or previous.get("schema") != SCHEMA
                or not isinstance(previous.get("entries"), list)
            ):
                raise FreshnessError(
                    "invalid prior target stamp; preserve it and choose a fresh owned target"
                )
            old = (
                {entry["path"]: entry for entry in previous["entries"]}
                if previous
                else {}
            )
            changed = [
                entry["path"]
                for entry in self.before["entries"]
                if old.get(entry["path"]) != entry
            ]
            removed = sorted(
                set(old) - {entry["path"] for entry in self.before["entries"]}
            )
            rolled_back = sorted(
                name
                for name, value in (previous or {}).get("metadata", {}).items()
                if name in self.before["metadata"]
                and self.before["metadata"][name]["mtime_ns"] < value["mtime_ns"]
            )
            if previous is None:
                decision = "unknown-adopted-cache"
            elif (
                previous.get("source_root") != str(self.root)
                or previous.get("context_sha256") != context_sha
            ):
                decision = "source-root-or-context-transition"
            elif previous.get("target_generation") != generation:
                decision = "target-generation-changed"
            elif rolled_back:
                decision = "source-metadata-rolled-back"
            elif changed or removed:
                decision = "source-inputs-changed"
            else:
                decision = "coherent-reuse"
            if (
                decision
                in {
                    "unknown-adopted-cache",
                    "source-root-or-context-transition",
                    "target-generation-changed",
                    "source-metadata-rolled-back",
                }
                or removed
                or rolled_back
            ):
                changed = [entry["path"] for entry in self.before["entries"]]
            self.record = {
                "schema": SCHEMA,
                "scope": SCOPE,
                "decision": decision,
                "source_root": str(self.root),
                "source_head": self.before["head"],
                "source_state": self.before["source_state"],
                "git_deleted_paths": self.before["git_deleted_paths"],
                "source_digest": self.before["digest"],
                "manifest": str(self.invocation / "manifest.json"),
                "repair_metadata": [],
                "input_count": len(self.before["entries"]),
                "target": str(self.target),
                "context_sha256": context_sha,
                "context": self.context,
                "prior_generation": generation,
                "watermark_ns": watermark,
                "changed_paths": changed,
                "removed_paths": removed,
                "rolled_back_paths": rolled_back,
                "repaired_count": 0,
                "command_sha256": _sha(self.command),
                "verdict": "prepared-unverified",
            }
            _atomic_json(self.invocation / "decision.json", self.record)
            if changed:
                if watermark > time.time_ns():
                    raise FreshnessError(
                        "target has future-clock artifacts; refuse reuse and select a fresh owned target namespace"
                    )
                refreshed = []
                for entry in self.before["entries"]:
                    if entry["path"] not in changed or entry["kind"] != "file":
                        continue
                    path = _input_path(self.root, entry["path"])
                    fd = _regular_source(self.root, entry["path"])
                    try:
                        before = os.fstat(fd)
                        timestamp = time.time_ns()
                        if timestamp <= watermark:
                            raise FreshnessError(
                                "cannot establish strict invalidation timestamp ordering; use a fresh owned target"
                            )
                        os.utime(fd, ns=(before.st_atime_ns, timestamp))
                        repaired = os.fstat(fd)
                        if repaired.st_mtime_ns <= watermark:
                            raise FreshnessError(
                                "filesystem timestamp resolution cannot establish ordering; use a fresh owned target"
                            )
                    finally:
                        os.close(fd)
                    refreshed.append(entry["path"])
                    self.record["repair_metadata"].append(
                        {
                            "path": entry["path"],
                            "before": {
                                "mtime_ns": before.st_mtime_ns,
                                "ctime_ns": before.st_ctime_ns,
                            },
                            "after": {
                                "mtime_ns": repaired.st_mtime_ns,
                                "ctime_ns": repaired.st_ctime_ns,
                            },
                            "sha256": entry["sha256"],
                            "mode": entry["mode"],
                        }
                    )
                after = _capture(self.root, self.supplied)
                if after["digest"] != self.before["digest"]:
                    raise FreshnessError(
                        "source bytes/modes changed during metadata-only repair"
                    )
                self.before = after
                self.record["repaired_count"] = len(refreshed)
                self.record["repaired_paths"] = refreshed
                self.record["repair_content_digest_unchanged"] = after["digest"]
            _atomic_json(self.invocation / "manifest.json", self.before)
            self.record["manifest_sha256"] = _file_digest(
                self.invocation / "manifest.json", MAX_JSON_BYTES
            )
            _atomic_json(self.invocation / "decision.json", self.record)
            print(_decision_stdout(self.record, self.invocation), flush=True)
            return self
        except BaseException as error:
            if hasattr(self, "invocation"):
                _atomic_json(
                    self.invocation / "final.json",
                    {
                        **getattr(self, "record", {}),
                        "schema": SCHEMA,
                        "scope": SCOPE,
                        "verdict": "refused-before-producer",
                        "error_type": type(error).__name__,
                        "message": str(error),
                    },
                )
            self._release()
            raise

    def producer_completed(self, log: Path, exit_status: int) -> BuildInputVerdict:
        if exit_status != 0:
            self.abort()
            raise FreshnessError(
                f"producer failed with exit {exit_status}; no successful freshness stamp"
            )
        finished = []
        artifacts = []
        consumed = 0
        fd = _regular(log)
        try:
            with os.fdopen(fd, "rb", closefd=False) as handle:
                while line := handle.readline(1024**2 + 1):
                    consumed += len(line)
                    if len(line) > 1024**2 or consumed > MAX_JSON_BYTES:
                        raise FreshnessError(
                            "Cargo producer JSON exceeds line/total byte bound"
                        )
                    message = json.loads(line)
                    if message.get("reason") == "build-finished":
                        finished.append(message.get("success"))
                    if message.get("reason") == "compiler-artifact":
                        features = message.get("features")
                        if features is not None and (
                            not isinstance(features, list)
                            or any(not isinstance(feature, str) for feature in features)
                        ):
                            raise FreshnessError(
                                "Cargo artifact features must be an array of strings when provided"
                            )
                        paths = list(message.get("filenames", []))
                        if message.get("executable"):
                            paths.append(message["executable"])
                        if any(
                            not Path(os.path.abspath(self.cwd / path)).is_relative_to(
                                self.target
                            )
                            for path in paths
                        ):
                            raise FreshnessError(
                                "Cargo artifact escaped the inspected target; use --target-dir for an explicit owned target and matching producer"
                            )
                        artifacts.append(
                            {
                                "package_id": message.get("package_id"),
                                "target": message.get("target", {}).get("name"),
                                "fresh": message.get("fresh"),
                                "features": features,
                                "executable": message.get("executable"),
                                "filenames": message.get("filenames", []),
                            }
                        )
        finally:
            os.close(fd)
        if finished != [True] or not artifacts:
            raise FreshnessError(
                "producer requires exactly one successful completion and nonempty artifact manifest"
            )
        self._verify_source()
        record = {
            **self.record,
            "verdict": "producer-verified",
            "producer_exit_status": exit_status,
            "producer_log_sha256": _file_digest(log, MAX_JSON_BYTES),
            "artifacts": artifacts,
        }
        path = self.invocation / "producer.json"
        _atomic_json(path, record)
        self.verified = True
        print("BUILD_INPUT_PRODUCER_VERIFIED " + str(path), flush=True)
        return BuildInputVerdict(path, _file_digest(path, MAX_JSON_BYTES))

    def _verify_source(self) -> None:
        if (
            "environment_hashes" in self.context
            and self.context["environment_hashes"] != _environment_hashes()
        ) or (
            "configs" in self.context
            and self.context["configs"] != _config_hashes(self.cwd, self.command)
        ):
            self.abort()
            raise FreshnessError(
                "Cargo configuration/environment changed during owned producer/proof; refuse freshness"
            )
        after = _capture(self.root, self.supplied)
        if any(
            after[field] != self.before[field]
            for field in ("head", "source_state", "digest", "metadata")
        ):
            self.abort()
            raise FreshnessError(
                "source bytes/identity/mtime changed during owned producer/proof; refuse freshness"
            )

    def abort(self) -> None:
        """Do not publish target trust after a failed/cancelled owned chain."""
        self.aborted = True

    def _release(self) -> None:
        for fd in reversed(self.lock_fds):
            os.close(fd)
        self.lock_fds.clear()

    def __exit__(self, kind: Any, value: Any, traceback: Any) -> None:
        try:
            if kind is None and self.verified and not self.aborted:
                self._verify_source()
                generation, _ = _target_inventory(self.target, self.state)
                _atomic_json(
                    self.state / "last-success.json",
                    {
                        "schema": SCHEMA,
                        "source_root": str(self.root),
                        "context_sha256": self.record["context_sha256"],
                        "entries": self.before["entries"],
                        "metadata": self.before["metadata"],
                        "source_digest": self.before["digest"],
                        "target_generation": generation,
                    },
                )
                _atomic_json(
                    self.invocation / "final.json",
                    {
                        **self.record,
                        "verdict": "chain-source-verified",
                        "target_generation": generation,
                    },
                )
                print(
                    "BUILD_INPUT_CHAIN_SOURCE_VERIFIED " + str(self.invocation),
                    flush=True,
                )
            elif hasattr(self, "invocation"):
                _atomic_json(
                    self.invocation / "final.json",
                    {
                        **getattr(self, "record", {}),
                        "verdict": "failed-or-unverified",
                        "error_type": kind.__name__ if kind else None,
                    },
                )
        except BaseException as error:
            if hasattr(self, "invocation"):
                _atomic_json(
                    self.invocation / "final.json",
                    {
                        **getattr(self, "record", {}),
                        "verdict": "source-verification-refused",
                        "error_type": type(error).__name__,
                        "message": str(error),
                    },
                )
            raise
        finally:
            self._release()
