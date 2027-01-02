#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compile the aiperf e2e harness once and hand it to the shard jobs.

`build` runs the Cargo producer under the unchanged ``BuildInputGate`` and
writes a flat bundle: the `aiperf` binary, the libtest `e2e` harness and a
strict ``manifest.json``. `run` and `run-exact` are the consumers: they need no
Rust toolchain and never invoke Cargo. They verify the manifest against their
own checkout and inherited job environment, stage the executables privately and
run the harness under the existing ``ExecutableSnapshot`` lifetime lease.
`run-exact` additionally requires its selector to appear in test discovery.

What the consumer does and does not establish. The Rust lease demands
``freshness_claim == "none"``, so the consumer makes no build-input freshness
claim of its own. Its evidence is a same-run manifest produced behind the
freshness gate, bound to the exact git HEAD, ``Cargo.lock`` hash, workspace
path (the harness bakes ``CARGO_MANIFEST_DIR`` and ``CARGO_BIN_EXE_aiperf`` as
absolute paths), platform, static build contract and executable hashes. The
toolchain is recorded as observed by the producer; the consumer has no Rust
installed and does not re-verify it.

Only the `aiperf` binary is leased: the ExecutableSnapshot pins its bytes and
pathname lifetime for the Rust test-support resolver. The libtest harness is a
hash-verified private copy in a 0700 scratch directory with no lease of its own.
Bundles are flat files only: no archive is ever extracted by this tool.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__:
    from . import build_input_freshness as freshness
    from . import native_executable_snapshot as snapshot
else:
    # `python -I` excludes the script directory; add only this tool directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import build_input_freshness as freshness
    import native_executable_snapshot as snapshot

SCHEMA = 1
KIND = "aiperf-ci-e2e-bundle"
MANIFEST_NAME = "manifest.json"
AIPERF_NAME = "aiperf"
HARNESS_NAME = "e2e-harness"
BUNDLE_FILES = frozenset({MANIFEST_NAME, AIPERF_NAME, HARNESS_NAME})
MAX_MANIFEST_BYTES = 1024**2
MAX_ATTEMPT = 1_000_000
PROOF_TARGET = Path("target") / "aiperf-proof"
MANIFEST_DIR = Path("crates") / "aiperf"
HARNESS_SOURCE_SUFFIX = "crates/aiperf/tests/e2e.rs"

# The exact producer command; the same Cargo build the shards' `--cargo-test`
# wrapper ran, minus the run leg. The manifest must carry it verbatim.
BUILD_ARGV = (
    "cargo",
    "test",
    "-p",
    "aiperf",
    "--test",
    "e2e",
    "--locked",
    "--no-run",
    "--message-format=json-render-diagnostics",
)
# Build-affecting environment the job declares. The producer and every consumer
# must inherit exactly these values; anything else that changes artifacts is
# refused outright rather than hashed and forgotten.
BUILD_ENV = {
    "CARGO_INCREMENTAL": "0",
    "CARGO_PROFILE_DEV_DEBUG": "0",
    "CARGO_PROFILE_DEV_STRIP": "symbols",
    "CARGO_PROFILE_TEST_DEBUG": "0",
    "CARGO_PROFILE_TEST_STRIP": "symbols",
}
FORBIDDEN_BUILD_ENV = (
    "RUSTFLAGS",
    "CARGO_ENCODED_RUSTFLAGS",
    "CARGO_BUILD_RUSTFLAGS",
    "RUSTC",
    "RUSTC_WRAPPER",
    "RUSTC_WORKSPACE_WRAPPER",
    "CARGO_BUILD_RUSTC",
    "CARGO_BUILD_RUSTC_WRAPPER",
    "CARGO_BUILD_TARGET",
    "CARGO_BUILD_TARGET_DIR",
    "CARGO_BUILD_JOBS",
)
# Opt-in or test-only features the shards' command never enables; a bundle
# that carries one was built for another lane. Defaults are not enumerated
# here: they change with the package, while these do not belong in this lane.
FORBIDDEN_FEATURES = frozenset(
    {
        "fake-container-runtime",
        "streaming-s3",
    }
)
MAX_LISTING_BYTES = 16 * 1024**2
RUN_ENV_FIELDS = ("GITHUB_REPOSITORY", "GITHUB_RUN_ID", "GITHUB_SHA")
# ABI/arch fields must match; ImageVersion is recorded and only warned about,
# so an image rollout between the two jobs does not fail a run on its own.
PLATFORM_ENV_FIELDS = ("ImageOS", "ImageVersion")
PLATFORM_VERSION_FIELD = "ImageVersion"
HEX64 = re.compile(r"[0-9a-f]{64}")
# Cargo elides the package name from a path package ID whose directory basename
# equals it (`path+file:///ws/crates/aiperf#0.16.0-dev.0`), so both spellings match.
TEST_PACKAGE_ID = re.compile(r"(?:^|#)aiperf(?:@| |$)|/aiperf#[^@#/]+$")


class BundleError(RuntimeError):
    """A bundle or its consuming context is not provably the same-run build."""


@dataclass(frozen=True)
class Artifact:
    path: Path
    features: list[str] | None


# --------------------------------------------------------------------------
# bounded, no-follow file primitives


def _open_regular(path: Path) -> tuple[Any, os.stat_result]:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as error:
        raise BundleError(
            f"cannot open {path} without following links: {error}"
        ) from error
    handle = os.fdopen(fd, "rb")
    info = os.fstat(handle.fileno())
    if not stat.S_ISREG(info.st_mode):
        handle.close()
        raise BundleError(f"not a regular file: {path}")
    return handle, info


def _read_bounded(path: Path, limit: int) -> bytes:
    handle, info = _open_regular(path)
    with handle:
        if not 0 < info.st_size <= limit:
            raise BundleError(f"{path} must be nonempty and at most {limit} bytes")
        data = handle.read(limit + 1)
    if len(data) != info.st_size:
        raise BundleError(f"{path} changed size while being read")
    return data


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise BundleError(f"duplicate manifest key: {key}")
        result[key] = value
    return result


def _no_constants(token: str) -> Any:
    raise BundleError(f"non-finite number in manifest: {token}")


def _loads(data: bytes) -> Any:
    try:
        return json.loads(
            data, object_pairs_hook=_no_duplicates, parse_constant=_no_constants
        )
    except (ValueError, UnicodeDecodeError) as error:
        raise BundleError(f"manifest is not valid JSON: {error}") from error


def _sha256_of(path: Path) -> tuple[str, int]:
    handle, info = _open_regular(path)
    with handle:
        digest = hashlib.sha256()
        total = 0
        while chunk := handle.read(1024**2):
            digest.update(chunk)
            total += len(chunk)
            if total > snapshot.MAX_BYTES:
                raise BundleError(f"{path} exceeds the executable byte bound")
        if total != info.st_size:
            raise BundleError(f"{path} changed while hashing")
    return digest.hexdigest(), total


def stage_file(
    source: Path, destination: Path, *, sha256: str, size: int, mode: int
) -> None:
    """Copy exactly `size` bytes matching `sha256` to a new path, never overwriting.

    The destination is created exclusively; a partial copy is removed on any
    failure so a refused bundle leaves no executable behind.
    """
    if not 0 < size <= snapshot.MAX_BYTES:
        raise BundleError(f"unbounded staged size for {source}")
    handle, info = _open_regular(source)
    created = False
    try:
        with handle:
            if info.st_size != size:
                raise BundleError(
                    f"{source} has size {info.st_size}, manifest says {size}"
                )
            digest = hashlib.sha256()
            try:
                fd = os.open(
                    destination,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o600,
                )
            except OSError as error:
                # `created` is still False: an existing destination is not ours
                # and must survive this refusal untouched.
                raise BundleError(
                    f"cannot exclusively create {destination}: {error}"
                ) from error
            created = True
            with os.fdopen(fd, "wb") as out:
                remaining = size
                while remaining:
                    chunk = handle.read(min(remaining, 1024**2))
                    if not chunk:
                        raise BundleError(f"{source} truncated while staging")
                    digest.update(chunk)
                    out.write(chunk)
                    remaining -= len(chunk)
                if handle.read(1):
                    raise BundleError(f"{source} grew while staging")
                out.flush()
                os.fsync(out.fileno())
            if digest.hexdigest() != sha256:
                raise BundleError(f"{source} content hash differs from manifest")
        os.chmod(destination, mode)
    except BaseException:
        if created:
            destination.unlink(missing_ok=True)
        raise


def _fresh_private_dir(path: Path) -> None:
    """Create `path` (and missing parents) refusing symlinks and any prior entry."""
    path = Path(os.path.abspath(path))
    for ancestor in (path, *path.parents):
        if ancestor.is_symlink():
            raise BundleError(f"refusing symlinked path component: {ancestor}")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.mkdir(mode=0o700)
    except FileExistsError as error:
        raise BundleError(
            f"expected a fresh directory, found existing: {path}"
        ) from error


# --------------------------------------------------------------------------
# source, platform and run identity


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    if result.returncode:
        raise BundleError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def source_identity(root: Path) -> dict[str, str]:
    """HEAD and Cargo.lock hash of a checkout whose tracked/untracked state is clean.

    `git status --porcelain` omits ignored paths, so a Cargo `target/` tree (or
    a staged consumer binary under it) does not count as source dirt.
    """
    status = _git(root, "status", "--porcelain=v1")
    if status:
        raise BundleError("e2e source is dirty before executable snapshot\n" + status)
    lock = root / "Cargo.lock"
    return {
        "head": _git(root, "rev-parse", "HEAD").strip(),
        "cargo_lock_sha256": hashlib.sha256(
            _read_bounded(lock, 64 * 1024**2)
        ).hexdigest(),
    }


def observed_platform(env: Mapping[str, str]) -> dict[str, str]:
    libc = platform.libc_ver()
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "libc": f"{libc[0]} {libc[1]}".strip(),
        **{name: env.get(name, "") for name in PLATFORM_ENV_FIELDS},
    }


def _attempt(env: Mapping[str, str]) -> int:
    raw = env.get("GITHUB_RUN_ATTEMPT", "")
    if not raw.isascii() or not raw.isdecimal() or not 0 < int(raw) <= MAX_ATTEMPT:
        raise BundleError(
            f"GITHUB_RUN_ATTEMPT must be a bounded positive integer, not {raw!r}"
        )
    return int(raw)


def run_identity(env: Mapping[str, str]) -> dict[str, Any]:
    missing = [name for name in RUN_ENV_FIELDS if not env.get(name)]
    if missing:
        raise BundleError(f"missing GitHub run identity: {', '.join(missing)}")
    run_id = env["GITHUB_RUN_ID"]
    if not run_id.isascii() or not run_id.isdecimal():
        raise BundleError("GITHUB_RUN_ID must be decimal")
    return {
        "repository": env["GITHUB_REPOSITORY"],
        "run_id": run_id,
        "sha": env["GITHUB_SHA"],
        "run_attempt": _attempt(env),
    }


def build_env_contract(env: Mapping[str, str]) -> dict[str, str]:
    """The inherited job environment must equal the static build contract.

    Producer and consumers both call this, so a consumer whose job env drifted
    from the producer's (or that sets a compiler knob) is refused rather than
    trusted to have "probably" matched.
    """
    forbidden = [name for name in FORBIDDEN_BUILD_ENV if name in env]
    if forbidden:
        raise BundleError(
            f"artifact-affecting environment is not allowed: {', '.join(forbidden)}"
        )
    actual = {name: env.get(name) for name in BUILD_ENV}
    if actual != BUILD_ENV:
        raise BundleError(
            f"inherited build environment {actual} differs from contract {BUILD_ENV}"
        )
    return dict(BUILD_ENV)


# --------------------------------------------------------------------------
# Cargo artifact selection


def _typed(value: Any, kind: type | tuple[type, ...], what: str) -> Any:
    if not isinstance(value, kind):
        raise BundleError(f"Cargo JSON field {what} is malformed")
    return value


def select_artifacts(log: Path) -> tuple[Artifact, Artifact]:
    """Pick exactly one aiperf bin and one aiperf `e2e` libtest harness."""
    binaries: dict[Path, Artifact] = {}
    harnesses: dict[Path, Artifact] = {}
    handle, _ = _open_regular(log)
    consumed = 0
    with handle:
        while line := handle.readline(snapshot.MAX_JSON_LINE + 1):
            consumed += len(line)
            if (
                len(line) > snapshot.MAX_JSON_LINE
                or consumed > freshness.MAX_JSON_BYTES
            ):
                raise BundleError("Cargo JSON line or total exceeds bound")
            try:
                message = json.loads(line)
            except ValueError as error:
                raise BundleError("Cargo JSON line is not valid JSON") from error
            _typed(message, dict, "message")
            if message.get("reason") != "compiler-artifact" or not message.get(
                "executable"
            ):
                continue
            target = _typed(message.get("target"), dict, "target")
            kinds = _typed(target.get("kind"), list, "target.kind")
            profile = _typed(message.get("profile"), dict, "profile")
            features = message.get("features")
            if features is not None:
                _typed(features, list, "features")
            artifact = Artifact(
                Path(_typed(message["executable"], str, "executable")), features
            )
            if (
                target.get("name") == "aiperf"
                and "bin" in kinds
                and profile.get("test") is False
            ):
                binaries[artifact.path] = artifact
            elif (
                target.get("name") == "e2e"
                and "test" in kinds
                and profile.get("test") is True
                and str(target.get("src_path", "")).endswith(HARNESS_SOURCE_SUFFIX)
                and TEST_PACKAGE_ID.search(str(message.get("package_id", "")))
            ):
                harnesses[artifact.path] = artifact
    if len(binaries) != 1 or len(harnesses) != 1:
        raise BundleError(
            f"expected exactly one aiperf binary and one e2e harness; found {len(binaries)} and {len(harnesses)}"
        )
    return next(iter(binaries.values())), next(iter(harnesses.values()))


# --------------------------------------------------------------------------
# manifest


def expected_cargo_bin_exe(workspace: Path) -> str:
    return str(workspace / PROOF_TARGET / "debug" / AIPERF_NAME)


def build_manifest(
    *,
    env: Mapping[str, str],
    workspace: Path,
    source: Mapping[str, str],
    cargo_bin_exe: Path,
    features: Mapping[str, list[str] | None],
    files: Mapping[str, Mapping[str, Any]],
    toolchain: Mapping[str, str],
    environment_hashes: Mapping[str, str],
    gate: Mapping[str, Any] | None,
) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "kind": KIND,
        "run": run_identity(env),
        "source": {
            **source,
            "workspace": str(workspace),
            "manifest_dir": str(workspace / MANIFEST_DIR),
        },
        "platform": observed_platform(env),
        "build": {
            "argv": list(BUILD_ARGV),
            "env": build_env_contract(env),
            "profile": "test",
            "features": [],
            "artifact_features": {key: value for key, value in features.items()},
            "cargo_bin_exe": str(cargo_bin_exe),
            # Observed by the producer; the consumer has no toolchain to compare.
            "toolchain_observed_by_producer": dict(toolchain),
            "environment_hashes": dict(environment_hashes),
            "freshness_gate": gate,
        },
        "files": {name: dict(entry) for name, entry in files.items()},
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise BundleError(message)


def validate_manifest(manifest: Any, *, workspace: Path) -> dict[str, Any]:
    """Structural and static-contract validation; no environment comparison."""
    _require(isinstance(manifest, dict), "manifest must be an object")
    _require(
        set(manifest)
        == {"schema", "kind", "run", "source", "platform", "build", "files"},
        "manifest has unexpected or missing top-level fields",
    )
    _require(
        manifest["schema"] == SCHEMA and manifest["kind"] == KIND,
        "unsupported manifest schema/kind",
    )
    run, source, build, files = (
        manifest[k] for k in ("run", "source", "build", "files")
    )
    _require(
        isinstance(run, dict)
        and set(run) == {"repository", "run_id", "sha", "run_attempt"}
        and all(
            isinstance(run[k], str) and run[k] for k in ("repository", "run_id", "sha")
        )
        and run["run_id"].isascii()
        and run["run_id"].isdecimal()
        and type(run["run_attempt"]) is int
        and 0 < run["run_attempt"] <= MAX_ATTEMPT,
        "manifest run identity is malformed",
    )
    _require(
        isinstance(source, dict)
        and set(source) == {"head", "cargo_lock_sha256", "workspace", "manifest_dir"}
        and all(isinstance(value, str) for value in source.values())
        and HEX64.fullmatch(source["cargo_lock_sha256"]) is not None
        and re.fullmatch(r"[0-9a-f]{40,64}", source["head"]) is not None,
        "manifest source identity is malformed",
    )
    _require(
        source["workspace"] == str(workspace)
        and source["manifest_dir"] == str(workspace / MANIFEST_DIR),
        "bundle was built at a different workspace path; the harness bakes absolute paths",
    )
    _require(isinstance(manifest["platform"], dict), "manifest platform is malformed")
    _require(
        isinstance(build, dict)
        and set(build)
        == {
            "argv",
            "env",
            "profile",
            "features",
            "artifact_features",
            "cargo_bin_exe",
            "toolchain_observed_by_producer",
            "environment_hashes",
            "freshness_gate",
        },
        "manifest build contract has unexpected fields",
    )
    _require(
        build["argv"] == list(BUILD_ARGV),
        "bundle was not built with the e2e build command",
    )
    _require(
        build["env"] == BUILD_ENV,
        "bundle build environment differs from the static contract",
    )
    _require(
        build["profile"] == "test" and build["features"] == [],
        "bundle profile/features differ from the contract",
    )
    features = build["artifact_features"]
    _require(
        isinstance(features, dict)
        and set(features) == {AIPERF_NAME, HARNESS_NAME}
        and all(
            isinstance(value, list) and all(isinstance(item, str) for item in value)
            for value in features.values()
        ),
        "manifest must record the resolved features of both executables",
    )
    _require(
        sorted(features[AIPERF_NAME]) == sorted(features[HARNESS_NAME])
        and "default" in features[AIPERF_NAME]
        and not FORBIDDEN_FEATURES.intersection(features[AIPERF_NAME]),
        "bundle features differ between executables or include a lane-specific feature",
    )
    _require(
        build["cargo_bin_exe"] == expected_cargo_bin_exe(workspace),
        "bundle aiperf path is not the proof-target CARGO_BIN_EXE path of this workspace",
    )
    _require(
        isinstance(files, dict) and set(files) == {AIPERF_NAME, HARNESS_NAME},
        "manifest must list exactly the aiperf binary and the e2e harness",
    )
    for name, entry in files.items():
        _require(
            isinstance(entry, dict)
            and set(entry) == {"sha256", "size"}
            and isinstance(entry["sha256"], str)
            and HEX64.fullmatch(entry["sha256"]) is not None
            and type(entry["size"]) is int
            and 0 < entry["size"] <= snapshot.MAX_BYTES,
            f"manifest entry for {name} is malformed",
        )
    return manifest


def verify_context(
    manifest: Mapping[str, Any],
    *,
    workspace: Path,
    env: Mapping[str, str],
) -> dict[str, str]:
    """Compare a validated manifest with this checkout and job. Returns source identity."""
    current = run_identity(env)
    produced = manifest["run"]
    for field in ("repository", "run_id", "sha"):
        _require(
            produced[field] == current[field],
            f"bundle {field} is from a different run or revision",
        )
    # A rerun of failed jobs may consume the surviving producer's earlier
    # attempt of the same run and revision; a later attempt cannot be consumed.
    _require(
        produced["run_attempt"] <= current["run_attempt"],
        "bundle claims a producer attempt later than this job's attempt",
    )
    build_env_contract(env)
    produced_platform, current_platform = manifest["platform"], observed_platform(env)
    abi = lambda record: {  # noqa: E731
        key: value for key, value in record.items() if key != PLATFORM_VERSION_FIELD
    }
    _require(
        abi(produced_platform) == abi(current_platform),
        "bundle platform (system/machine/libc/ImageOS) differs from this runner",
    )
    if (
        produced_platform.get(PLATFORM_VERSION_FIELD)
        != current_platform[PLATFORM_VERSION_FIELD]
    ):
        print(
            "::warning::ImageVersion mismatch: bundle built on "
            f"{produced_platform.get(PLATFORM_VERSION_FIELD)!r}, running on "
            f"{current_platform[PLATFORM_VERSION_FIELD]!r}; system/machine/libc/"
            "ImageOS match, but no comparability claim is made across image versions",
            file=sys.stderr,
            flush=True,
        )
    identity = source_identity(workspace)
    for field in ("head", "cargo_lock_sha256"):
        _require(
            manifest["source"][field] == identity[field],
            f"bundle {field} differs from this checkout",
        )
    _require(
        (workspace / MANIFEST_DIR / "Cargo.toml").is_file(),
        "package manifest directory is missing",
    )
    return identity


def load_bundle(bundle: Path, *, workspace: Path) -> tuple[dict[str, Any], str]:
    """Read a downloaded flat bundle: exact entries, regular files, bounded manifest."""
    _require(
        bundle.is_absolute() and not bundle.is_symlink() and bundle.is_dir(),
        f"bundle must be an absolute real directory: {bundle}",
    )
    entries = {entry.name for entry in bundle.iterdir()}
    _require(
        entries == BUNDLE_FILES,
        f"bundle entries {sorted(entries)} differ from {sorted(BUNDLE_FILES)}",
    )
    for name in BUNDLE_FILES:
        _require(
            stat.S_ISREG(os.lstat(bundle / name).st_mode),
            f"bundle entry is not a regular file: {name}",
        )
    raw = _read_bounded(bundle / MANIFEST_NAME, MAX_MANIFEST_BYTES)
    return validate_manifest(_loads(raw), workspace=workspace), hashlib.sha256(
        raw
    ).hexdigest()


# --------------------------------------------------------------------------
# shard selection (the pipeline this replaces:
#   `--list | awk -F': ' '/: test$/ {print $1}' | sort | awk 'NR % N == k'`)


def list_tests(listing: str) -> list[str]:
    names = [
        line.split(": ")[0] for line in listing.splitlines() if line.endswith(": test")
    ]
    return sorted(names)


def select_shard(tests: Sequence[str], shard: int, shards: int) -> list[str]:
    if shards < 1 or not 0 <= shard < shards:
        raise BundleError(f"shard {shard} is outside 0..{shards}")
    return [
        name for number, name in enumerate(tests, start=1) if number % shards == shard
    ]


# --------------------------------------------------------------------------
# commands


def cmd_build(out: Path, env: Mapping[str, str]) -> int:
    if sys.platform != "linux":
        raise BundleError("the e2e bundle producer is Linux-only")
    workspace = Path.cwd().resolve()
    build_env_contract(env)
    run_identity(env)
    target = env.get("CARGO_TARGET_DIR", "")
    _require(
        target and Path(os.path.abspath(target)) == workspace / PROOF_TARGET,
        f"CARGO_TARGET_DIR must be {workspace / PROOF_TARGET}",
    )
    _require(
        out.is_absolute() and not out.resolve().is_relative_to(workspace),
        "bundle output must be an absolute path outside the checkout",
    )
    source = source_identity(workspace)
    _fresh_private_dir(out)
    build = list(BUILD_ARGV)
    with (
        freshness.BuildInputGate(build) as gate,
        tempfile.TemporaryDirectory(
            prefix="aiperf-e2e-build-", dir=out.parent
        ) as directory,
    ):
        _require(
            gate.root == workspace, "Cargo workspace root differs from the checkout"
        )
        log = Path(directory) / "cargo-artifacts.jsonl"
        print("E2E_BUNDLE_BUILD " + json.dumps(build), file=sys.stderr, flush=True)
        before = snapshot.producer_provenance(build, cwd=gate.root)
        with log.open("wb") as output:
            status = snapshot.run_command(build, stdout=output)
        with log.open("rb") as raw:
            shutil.copyfileobj(raw, sys.stdout.buffer)
        sys.stdout.flush()
        if status:
            gate.abort()
            return status
        verdict = gate.producer_completed(log, status)
        producer = snapshot.producer_provenance(
            build, cwd=gate.root, artifact_log=log, freshness_gate=verdict
        )
        for field in ("cwd", "observed_head", "observed_worktree", "cargo_lock_sha256"):
            if producer[field] != before[field]:
                raise BundleError(f"producer input changed during build: {field}")
        _require(
            producer["observed_head"] == source["head"]
            and producer["observed_worktree"] == "clean"
            and producer["cargo_lock_sha256"] == source["cargo_lock_sha256"],
            "producer observed a different source than the clean checkout",
        )
        aiperf, harness = select_artifacts(log)
        _require(
            aiperf.path == snapshot.select_cargo_binary(log),
            "aiperf artifact selection disagrees with the snapshot owner",
        )
        _require(
            str(aiperf.path) == expected_cargo_bin_exe(workspace),
            f"aiperf was not built at {expected_cargo_bin_exe(workspace)}",
        )
        _require(
            aiperf.features is not None and harness.features is not None,
            "Cargo did not report resolved features; refusing an unknown feature set",
        )
        files: dict[str, dict[str, Any]] = {}
        for name, artifact in ((AIPERF_NAME, aiperf), (HARNESS_NAME, harness)):
            digest, size = _sha256_of(artifact.path)
            stage_file(artifact.path, out / name, sha256=digest, size=size, mode=0o555)
            files[name] = {"sha256": digest, "size": size}
        manifest = build_manifest(
            env=env,
            workspace=workspace,
            source=source,
            cargo_bin_exe=aiperf.path,
            features={AIPERF_NAME: aiperf.features, HARNESS_NAME: harness.features},
            files=files,
            toolchain={key: gate.context[key] for key in ("cargo", "rustc")},
            environment_hashes=gate.context["environment_hashes"],
            gate=producer["build_input_freshness"],
        )
        validate_manifest(manifest, workspace=workspace)
        with (out / MANIFEST_NAME).open("x", encoding="utf-8") as handle:
            json.dump(manifest, handle, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(out / MANIFEST_NAME, 0o444)
    print(
        "E2E_BUNDLE_WRITTEN "
        + json.dumps({"out": str(out), "files": files}, sort_keys=True),
        flush=True,
    )
    return 0


def _read_listing(path: Path) -> str:
    size = path.stat().st_size
    if size > MAX_LISTING_BYTES:
        raise BundleError("e2e test listing exceeds the byte bound")
    return path.read_text(encoding="utf-8", errors="replace") if size else ""


def cmd_run(
    bundle: Path,
    shard: int,
    shards: int,
    scratch: Path,
    env: Mapping[str, str],
    *,
    exact: str | None = None,
    ignored: bool = False,
    nocapture: bool = False,
) -> int:
    if sys.platform != "linux":
        raise BundleError("executable lifetime ownership currently requires Linux")
    workspace = Path.cwd().resolve()
    manifest, manifest_sha = load_bundle(bundle, workspace=workspace)
    verify_context(manifest, workspace=workspace, env=env)
    _require(
        scratch.is_absolute() and scratch.is_dir() and not scratch.is_symlink(),
        "scratch must be a real absolute directory (set --scratch or RUNNER_TEMP)",
    )
    _require(
        not scratch.resolve().is_relative_to(workspace),
        "scratch must be outside the checkout so it cannot dirty or alias the source",
    )
    cargo_bin_exe = Path(manifest["build"]["cargo_bin_exe"])
    manifest_dir = workspace / MANIFEST_DIR
    files = manifest["files"]
    producer = snapshot.producer_provenance(cwd=workspace)
    producer["ci_bundle"] = {
        "manifest_sha256": manifest_sha,
        "run": manifest["run"],
        "consumer_run_attempt": run_identity(env)["run_attempt"],
        "files": files,
        "build": {
            "argv": manifest["build"]["argv"],
            "toolchain_observed_by_producer": manifest["build"][
                "toolchain_observed_by_producer"
            ],
            "freshness_gate": manifest["build"]["freshness_gate"],
        },
        "verification": "same-run manifest from the gated producer; the build-input gate was not re-run here",
    }
    # Everything is validated and the checkout is clean: now create state. The
    # baked path lives under ignored target/, which the cleanliness check does
    # not count. Both directories are removed on every path except when the
    # snapshot owner could not prove its descendants gone (it retains the lease
    # and the bytes it pins; deleting them under a live child would be worse).
    proof_target = workspace / PROOF_TARGET
    private: Path | None = None
    created_target = False
    retain = False
    try:
        _fresh_private_dir(proof_target)
        created_target = True
        cargo_bin_exe.parent.mkdir(mode=0o700)
        private = Path(tempfile.mkdtemp(prefix="aiperf-e2e-run-", dir=scratch))
        stage_file(
            bundle / AIPERF_NAME,
            cargo_bin_exe,
            sha256=files[AIPERF_NAME]["sha256"],
            size=files[AIPERF_NAME]["size"],
            mode=0o555,
        )
        harness = private / HARNESS_NAME
        stage_file(
            bundle / HARNESS_NAME,
            harness,
            sha256=files[HARNESS_NAME]["sha256"],
            size=files[HARNESS_NAME]["size"],
            mode=0o500,
        )
        owner = snapshot.ExecutableSnapshot(
            cargo_bin_exe, root=private, producer=producer
        )
        try:
            lease = owner.__enter__()
        except ValueError as error:
            # The owner's own refusals (source/hash/identity checks); it has
            # already removed its partial directory. Programmer errors of other
            # types are deliberately not caught.
            raise BundleError(f"executable snapshot refused: {error}") from error
        try:
            return _run_shard(
                lease,
                harness,
                manifest_dir,
                private,
                shard,
                shards,
                exact=exact,
                ignored=ignored,
                nocapture=nocapture,
            )
        finally:
            # A failed owner exit means descendants or pinned bytes are
            # uncertain: it retains the lease, and so do we.
            retain = True
            owner.__exit__(*sys.exc_info())
            retain = False
    finally:
        if not retain:
            # The staged source pathname is only a lease key; the pinned copy
            # was what ran, so it is never needed after the owner exits.
            if created_target:
                shutil.rmtree(proof_target, ignore_errors=True)
            if private is not None:
                shutil.rmtree(private, ignore_errors=True)


def _run_shard(
    lease: snapshot.ExecutableSnapshot,
    harness: Path,
    manifest_dir: Path,
    private: Path,
    shard: int,
    shards: int,
    *,
    exact: str | None = None,
    ignored: bool = False,
    nocapture: bool = False,
) -> int:
    child_env = {**lease.environment(), "CARGO_MANIFEST_DIR": str(manifest_dir)}
    listing = private / "e2e-list.txt"
    with listing.open("xb") as output:
        status = snapshot.run_command(
            [str(harness), "--list"],
            env=child_env,
            stdout=output,
            stderr=subprocess.DEVNULL,
            cwd=manifest_dir,
        )
    if status:
        print(f"::error::e2e test discovery failed with exit {status}", file=sys.stderr)
        return status
    all_tests = list_tests(_read_listing(listing))
    if not all_tests:
        print(
            "::error::no e2e tests were discovered; refusing to run an unfiltered suite",
            file=sys.stderr,
        )
        return 1
    if exact is not None:
        _require(
            exact in all_tests, f"exact test is absent from e2e discovery: {exact}"
        )
        argv = [str(harness), "--exact", exact, "--test-threads=1"]
        if ignored:
            argv.append("--ignored")
        if nocapture:
            argv.append("--nocapture")
        return snapshot.run_command(argv, env=child_env, cwd=manifest_dir)
    selected = select_shard(all_tests, shard, shards)
    print(
        f"shard {shard}/{shards}: {len(selected)} of {len(all_tests)} tests", flush=True
    )
    if not selected:
        print("this shard has no tests", flush=True)
        return 0
    return snapshot.run_command(
        [str(harness), "--exact", *selected, "--test-threads=1"],
        env=child_env,
        cwd=manifest_dir,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="build the e2e bundle (producer job)")
    build.add_argument("--out", type=Path, required=True)
    run = sub.add_parser(
        "run", help="run one shard from a downloaded bundle (consumer job)"
    )
    run.add_argument("--bundle", type=Path, required=True)
    run.add_argument("--shard", type=int, required=True)
    run.add_argument("--shards", type=int, required=True)
    run.add_argument("--scratch", type=Path, default=None)
    exact_run = sub.add_parser(
        "run-exact", help="run one discovered exact test from a downloaded bundle"
    )
    exact_run.add_argument("--bundle", type=Path, required=True)
    exact_run.add_argument("--exact", required=True)
    exact_run.add_argument("--ignored", action="store_true")
    exact_run.add_argument("--nocapture", action="store_true")
    exact_run.add_argument("--scratch", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        # Bind this lease holder's lifetime to the step that owns it, so a
        # killed step cannot leave the harness group holding the lease.
        freshness.arm_lease_lifetime()
        if args.command == "build":
            return cmd_build(args.out.absolute(), os.environ)
        raw_scratch = args.scratch or os.environ.get("RUNNER_TEMP", "")
        _require(bool(str(raw_scratch)), "set --scratch or a nonempty RUNNER_TEMP")
        if args.command == "run":
            return cmd_run(
                args.bundle.absolute(),
                args.shard,
                args.shards,
                Path(raw_scratch),
                os.environ,
            )
        return cmd_run(
            args.bundle.absolute(),
            0,
            1,
            Path(raw_scratch),
            os.environ,
            exact=args.exact,
            ignored=args.ignored,
            nocapture=args.nocapture,
        )
    except BundleError as error:
        print(f"E2E_BUNDLE_REFUSED: {error}", file=sys.stderr, flush=True)
        print(
            f"::error::E2E bundle refused: {str(error).splitlines()[0]}",
            file=sys.stderr,
            flush=True,
        )
        return 2
    except OSError as error:
        # Boundary I/O failure: report errno and path, never file contents.
        print(
            f"E2E_BUNDLE_REFUSED: filesystem error {errno.errorcode.get(error.errno or 0, error.errno)}"
            f" ({error.strerror}) at {error.filename}",
            file=sys.stderr,
            flush=True,
        )
        print(
            "::error::E2E bundle refused: filesystem error", file=sys.stderr, flush=True
        )
        return 2
    except freshness.FreshnessError as error:
        print(f"BUILD_INPUT_REFUSED: {error}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
