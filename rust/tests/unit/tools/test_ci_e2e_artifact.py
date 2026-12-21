# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed verification of the same-run e2e bundle handoff and its workflow."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from tools import ci_e2e_artifact as ci
from tools.repo_layout import NATIVE_DIR, NATIVE_ROOT, REPO_ROOT

ROOT = NATIVE_ROOT
WORKFLOW = REPO_ROOT / ".github/workflows/rust-e2e-tests.yml"
RUSTUP_STEP = "Install the Rust toolchain pinned in rust-toolchain.toml"
MAKEFILE = ROOT / "Makefile"

# The harness is a Linux invocation owner (pidfd/flock/no-follow opens); the
# Linux required gate covers the workflow-shape and selection tests too.
pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="Linux invocation owner"
)

GIT = [
    "git",
    "-c",
    "user.name=test",
    "-c",
    "user.email=test@example.invalid",
    "-c",
    "commit.gpgsign=false",
]
FEATURES = ["default", "grpc", "streaming"]
FAKE_AIPERF = b"#!/bin/sh\nexit 0\n"
FAKE_HARNESS = b"""#!/bin/sh
if [ "$1" = "--list" ]; then
  printf 'e2e::a: test\\ne2e::b: test\\ne2e::c: test\\ne2e::d: bench\\ne2e::dock: test\\n\\n4 tests, 1 benchmark\\n'
  exit 0
fi
{
  printf 'cwd=%s\\n' "$(pwd)"
  printf 'manifest=%s\\n' "$CARGO_MANIFEST_DIR"
  printf 'args=%s\\n' "$*"
  printf 'self=%s\\n' "$0"
  cat "$AIPERF_TEST_EXECUTABLE_LEASE"
} > "$E2E_FAKE_OUT"
exit "${E2E_FAKE_STATUS:-0}"
"""


def job_env(**overrides: str) -> dict[str, str]:
    env = {
        **ci.BUILD_ENV,
        "GITHUB_REPOSITORY": "example/aiperf",
        "GITHUB_RUN_ID": "4242",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_SHA": "a" * 40,
        "ImageOS": "ubuntu24",
        "ImageVersion": "20260101.1",
    }
    env.update(overrides)
    return env


def make_workspace(tmp_path: Path) -> Path:
    workspace = tmp_path / "ws"
    (workspace / "crates/aiperf").mkdir(parents=True)
    (workspace / "crates/aiperf/Cargo.toml").write_text("[package]\n")
    (workspace / "Cargo.lock").write_text("# lock\n")
    (workspace / ".gitignore").write_text("target/\n")
    subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
    subprocess.run([*GIT, "add", "-A"], cwd=workspace, check=True)
    subprocess.run([*GIT, "commit", "-q", "-m", "init"], cwd=workspace, check=True)
    return workspace.resolve()


def make_bundle(
    tmp_path: Path,
    workspace: Path,
    env: dict[str, str] | None = None,
    *,
    aiperf: bytes = FAKE_AIPERF,
    harness: bytes = FAKE_HARNESS,
) -> Path:
    env = env or job_env()
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    files = {}
    for name, data in ((ci.AIPERF_NAME, aiperf), (ci.HARNESS_NAME, harness)):
        (bundle / name).write_bytes(data)
        files[name] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    manifest = ci.build_manifest(
        env=env,
        workspace=workspace,
        source=ci.source_identity(workspace),
        cargo_bin_exe=Path(ci.expected_cargo_bin_exe(workspace)),
        features={ci.AIPERF_NAME: list(FEATURES), ci.HARNESS_NAME: list(FEATURES)},
        files=files,
        toolchain={"cargo": "cargo 9.9.9\n", "rustc": "rustc 9.9.9\n"},
        environment_hashes={},
        gate=None,
    )
    (bundle / ci.MANIFEST_NAME).write_text(json.dumps(manifest, sort_keys=True))
    return bundle


def rewrite_manifest(bundle: Path, mutate: Any) -> None:
    path = bundle / ci.MANIFEST_NAME
    manifest = json.loads(path.read_text())
    mutate(manifest)
    path.write_text(json.dumps(manifest, sort_keys=True))


# ----------------------------------------------------------------- shard parity


AWK_NAMES = [
    f"{module}::{name}"
    for module in ("e2e::test_b", "e2e::test_a", "support::Zeta", "e2e::test_a::nested")
    for name in ("alpha", "Beta_2", "gamma_10", "gamma_9", "delta", "x")
]
LIBTEST_LISTING = (
    "".join(f"{name}: test\n" for name in AWK_NAMES)
    + "e2e::bench_one: benchmark\n"
    + "\n"
    + f"{len(AWK_NAMES)} tests, 1 benchmark\n"
)


@pytest.mark.skipif(shutil.which("awk") is None, reason="needs awk")
@pytest.mark.parametrize("shards", [1, 2, 5, 12])
def test_shard_selection_matches_the_awk_reference_pipeline(
    tmp_path: Path, shards: int
) -> None:
    listing = tmp_path / "listing.txt"
    listing.write_text(LIBTEST_LISTING)
    tests = ci.list_tests(LIBTEST_LISTING)
    for shard in range(shards):
        pipeline = (
            "awk -F': ' '/: test$/ {print $1}' \"$1\" | sort | "
            'awk -v shards="$2" -v shard="$3" \'NR % shards == shard\''
        )
        expected = subprocess.run(
            ["sh", "-c", pipeline, "sh", str(listing), str(shards), str(shard)],
            env={**os.environ, "LC_ALL": "C"},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        assert ci.select_shard(tests, shard, shards) == expected


def test_every_test_lands_in_exactly_one_shard_and_ignored_are_not_selected() -> None:
    tests = ci.list_tests(LIBTEST_LISTING)
    assert "e2e::bench_one" not in tests and len(tests) == len(AWK_NAMES)
    chosen = [name for shard in range(12) for name in ci.select_shard(tests, shard, 12)]
    assert sorted(chosen) == tests


@pytest.mark.parametrize("shard,shards", [(-1, 12), (12, 12), (0, 0)])
def test_shard_out_of_range_refused(shard: int, shards: int) -> None:
    with pytest.raises(ci.BundleError):
        ci.select_shard(["a"], shard, shards)


# ------------------------------------------------------------ manifest/contract


def test_valid_manifest_round_trips_and_binds_static_contract(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    bundle = make_bundle(tmp_path, workspace)
    manifest, digest = ci.load_bundle(bundle, workspace=workspace)
    assert (
        digest == hashlib.sha256((bundle / ci.MANIFEST_NAME).read_bytes()).hexdigest()
    )
    assert manifest["build"]["argv"][:2] == ["cargo", "test"]
    assert "--locked" in manifest["build"]["argv"]
    assert manifest["build"]["env"] == ci.BUILD_ENV
    ci.verify_context(manifest, workspace=workspace, env=job_env())


@pytest.mark.parametrize(
    "mutate,fragment",
    [
        (lambda m: m["build"].__setitem__("argv", ["cargo", "test"]), "build command"),
        (lambda m: m["build"]["argv"].remove("--locked"), "build command"),
        (
            lambda m: m["build"]["env"].__setitem__("CARGO_INCREMENTAL", "1"),
            "static contract",
        ),
        (lambda m: m["build"].__setitem__("profile", "release"), "profile/features"),
        (
            lambda m: m["build"].__setitem__("features", ["fake-container-runtime"]),
            "profile/features",
        ),
        (
            lambda m: m["build"].__setitem__("cargo_bin_exe", "/elsewhere/aiperf"),
            "CARGO_BIN_EXE",
        ),
        (
            lambda m: m["source"].__setitem__("workspace", "/other/ws"),
            "different workspace",
        ),
        (lambda m: m["source"].__setitem__("head", "zz"), "source identity"),
        (lambda m: m["files"].__setitem__("extra", m["files"]["aiperf"]), "exactly"),
        (lambda m: m["files"]["aiperf"].__setitem__("sha256", "G" * 64), "malformed"),
        (lambda m: m["files"]["aiperf"].__setitem__("size", 0), "malformed"),
        (lambda m: m["files"]["aiperf"].__setitem__("size", True), "malformed"),
        (lambda m: m["run"].__setitem__("run_attempt", 0), "run identity"),
        (lambda m: m["run"].__setitem__("run_id", "abc"), "run identity"),
        (lambda m: m.__setitem__("schema", 2), "schema"),
        (lambda m: m.__setitem__("surprise", 1), "top-level"),
        (lambda m: m["build"].__setitem__("surprise", 1), "unexpected fields"),
        (
            lambda m: m["build"]["artifact_features"].pop("e2e-harness"),
            "resolved features",
        ),
        (
            lambda m: m["build"]["artifact_features"].__setitem__("e2e-harness", None),
            "resolved features",
        ),
        (
            lambda m: m["build"]["artifact_features"].__setitem__(
                "e2e-harness", ["default"]
            ),
            "differ between",
        ),
        (
            lambda m: [
                m["build"]["artifact_features"].__setitem__(
                    k, ["default", "fake-container-runtime"]
                )
                for k in ("aiperf", "e2e-harness")
            ],
            "lane-specific",
        ),
        (
            lambda m: [
                m["build"]["artifact_features"].__setitem__(k, ["grpc"])
                for k in ("aiperf", "e2e-harness")
            ],
            "lane-specific|differ",
        ),
    ],
)
def test_manifest_contract_violations_are_refused(
    tmp_path: Path, mutate: Any, fragment: str
) -> None:
    workspace = make_workspace(tmp_path)
    bundle = make_bundle(tmp_path, workspace)
    rewrite_manifest(bundle, mutate)
    with pytest.raises(ci.BundleError, match=fragment):
        ci.load_bundle(bundle, workspace=workspace)


def test_toolchain_is_recorded_not_verified_by_the_consumer(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    bundle = make_bundle(tmp_path, workspace)
    manifest, _ = ci.load_bundle(bundle, workspace=workspace)
    assert manifest["build"]["toolchain_observed_by_producer"]["rustc"].startswith(
        "rustc "
    )
    # No toolchain probe exists in the consumer path: it must not invoke cargo/rustc.
    source = (ROOT / "tools/ci_e2e_artifact.py").read_text()
    consumer = source[source.index("def cmd_run") : source.index("def main")]
    assert '"cargo"' not in consumer and "rustc" not in consumer.replace(
        "toolchain_observed_by_producer", ""
    )


# Explicit ids: pytest derives a parametrization id from the value, and the
# oversize case is a megabyte of "x". That id lands in PYTEST_CURRENT_TEST, and a
# single environment string over MAX_ARG_STRLEN makes execve fail with E2BIG, so
# every subprocess this test spawns (`git init` in its workspace) dies with
# "Argument list too long" instead of exercising the size guard.
@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"[]",
        b"{",
        b'{"schema": 1, "schema": 1}',
        b'{"schema": NaN}',
        b"x" * (ci.MAX_MANIFEST_BYTES + 1),
    ],
    ids=["empty", "empty-array", "unterminated", "duplicate-key", "nan", "oversize"],
)
def test_malformed_or_oversize_manifest_refused(tmp_path: Path, raw: bytes) -> None:
    workspace = make_workspace(tmp_path)
    bundle = make_bundle(tmp_path, workspace)
    (bundle / ci.MANIFEST_NAME).write_bytes(raw)
    with pytest.raises(ci.BundleError):
        ci.load_bundle(bundle, workspace=workspace)


@pytest.mark.parametrize("kind", ["extra", "missing", "symlink", "directory", "fifo"])
def test_bundle_directory_shape_is_exact(tmp_path: Path, kind: str) -> None:
    workspace = make_workspace(tmp_path)
    bundle = make_bundle(tmp_path, workspace)
    if kind == "extra":
        (bundle / "payload.tar").write_bytes(b"x")
    elif kind == "missing":
        (bundle / ci.HARNESS_NAME).unlink()
    elif kind == "symlink":
        (bundle / ci.HARNESS_NAME).unlink()
        (bundle / ci.HARNESS_NAME).symlink_to(bundle / ci.AIPERF_NAME)
    elif kind == "directory":
        (bundle / ci.HARNESS_NAME).unlink()
        (bundle / ci.HARNESS_NAME).mkdir()
    else:
        (bundle / ci.HARNESS_NAME).unlink()
        os.mkfifo(bundle / ci.HARNESS_NAME)
    with pytest.raises(ci.BundleError):
        ci.load_bundle(bundle, workspace=workspace)


def test_bundle_directory_itself_must_not_be_a_symlink(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    bundle = make_bundle(tmp_path, workspace)
    link = tmp_path / "link"
    link.symlink_to(bundle)
    with pytest.raises(ci.BundleError, match="real directory"):
        ci.load_bundle(link, workspace=workspace)


# ---------------------------------------------------------- consumer context


@pytest.mark.parametrize(
    "mutate,fragment",
    [
        (lambda m: m["run"].__setitem__("run_id", "1"), "run_id"),
        (lambda m: m["run"].__setitem__("sha", "b" * 40), "sha"),
        (lambda m: m["run"].__setitem__("repository", "evil/fork"), "repository"),
        (lambda m: m["source"].__setitem__("head", "c" * 40), "head"),
        (
            lambda m: m["source"].__setitem__("cargo_lock_sha256", "d" * 64),
            "cargo_lock",
        ),
        (lambda m: m["platform"].__setitem__("machine", "riscv64"), "platform"),
        (lambda m: m["platform"].__setitem__("system", "Darwin"), "platform"),
        (lambda m: m["platform"].__setitem__("libc", "musl 1.2"), "platform"),
        (lambda m: m["platform"].__setitem__("ImageOS", "ubuntu22"), "platform"),
    ],
)
def test_bundle_from_another_run_revision_or_platform_is_refused(
    tmp_path: Path, mutate: Any, fragment: str
) -> None:
    workspace = make_workspace(tmp_path)
    bundle = make_bundle(tmp_path, workspace)
    manifest, _ = ci.load_bundle(bundle, workspace=workspace)
    mutate(manifest)
    with pytest.raises(ci.BundleError, match=fragment):
        ci.verify_context(manifest, workspace=workspace, env=job_env())


def test_image_version_only_mismatch_warns_without_refusing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    workspace = make_workspace(tmp_path)
    bundle = make_bundle(tmp_path, workspace)
    manifest, _ = ci.load_bundle(bundle, workspace=workspace)
    ci.verify_context(
        manifest, workspace=workspace, env=job_env(ImageVersion="20260301.9")
    )
    warning = capsys.readouterr().err
    assert "::warning::ImageVersion mismatch" in warning
    assert "no comparability claim" in warning
    # An unchanged version is silent.
    ci.verify_context(manifest, workspace=workspace, env=job_env())
    assert capsys.readouterr().err == ""


def test_rerun_of_failed_jobs_may_consume_an_earlier_producer_attempt(
    tmp_path: Path,
) -> None:
    workspace = make_workspace(tmp_path)
    bundle = make_bundle(tmp_path, workspace, job_env(GITHUB_RUN_ATTEMPT="1"))
    manifest, _ = ci.load_bundle(bundle, workspace=workspace)
    ci.verify_context(
        manifest, workspace=workspace, env=job_env(GITHUB_RUN_ATTEMPT="1")
    )
    ci.verify_context(
        manifest, workspace=workspace, env=job_env(GITHUB_RUN_ATTEMPT="2")
    )
    assert manifest["run"]["run_attempt"] == 1  # the producer attempt is recorded
    later = copy.deepcopy(manifest)
    later["run"]["run_attempt"] = 3
    with pytest.raises(ci.BundleError, match="later than"):
        ci.verify_context(
            later, workspace=workspace, env=job_env(GITHUB_RUN_ATTEMPT="2")
        )


@pytest.mark.parametrize(
    "attempt", ["", "0", "-1", "1.5", "x", str(ci.MAX_ATTEMPT + 1), "٣"]
)
def test_invalid_run_attempt_refused(attempt: str) -> None:
    with pytest.raises(ci.BundleError, match="GITHUB_RUN_ATTEMPT"):
        ci.run_identity(job_env(GITHUB_RUN_ATTEMPT=attempt))


@pytest.mark.parametrize("missing", ci.RUN_ENV_FIELDS)
def test_missing_run_identity_refused(missing: str) -> None:
    env = job_env()
    del env[missing]
    with pytest.raises(ci.BundleError, match="run identity"):
        ci.run_identity(env)


@pytest.mark.parametrize(
    "overrides",
    [
        {"RUSTFLAGS": "-C target-cpu=native"},
        {"CARGO_ENCODED_RUSTFLAGS": "x"},
        {"RUSTC_WRAPPER": "sccache"},
        {"CARGO_BUILD_TARGET": "x86_64-unknown-linux-musl"},
        {"CARGO_INCREMENTAL": "1"},
        {"CARGO_PROFILE_TEST_DEBUG": "2"},
    ],
)
def test_inherited_build_environment_must_equal_the_contract(
    tmp_path: Path, overrides: dict[str, str]
) -> None:
    workspace = make_workspace(tmp_path)
    bundle = make_bundle(tmp_path, workspace)
    manifest, _ = ci.load_bundle(bundle, workspace=workspace)
    with pytest.raises(ci.BundleError):
        ci.verify_context(manifest, workspace=workspace, env=job_env(**overrides))


def test_dirty_checkout_is_refused_but_ignored_target_is_not_dirt(
    tmp_path: Path,
) -> None:
    workspace = make_workspace(tmp_path)
    bundle = make_bundle(tmp_path, workspace)
    manifest, _ = ci.load_bundle(bundle, workspace=workspace)
    (workspace / "target/aiperf-proof/debug").mkdir(parents=True)
    (workspace / "target/aiperf-proof/debug/aiperf").write_bytes(b"ignored")
    ci.verify_context(manifest, workspace=workspace, env=job_env())
    (workspace / "crates/aiperf/Cargo.toml").write_text("[package]\nname='changed'\n")
    with pytest.raises(ci.BundleError, match="dirty"):
        ci.verify_context(manifest, workspace=workspace, env=job_env())


def test_untracked_source_file_is_dirty(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    (workspace / "stray.rs").write_text("fn main() {}\n")
    with pytest.raises(ci.BundleError, match="dirty"):
        ci.source_identity(workspace)


# ------------------------------------------------------------------- staging


def test_stage_file_verifies_hash_and_never_overwrites(tmp_path: Path) -> None:
    source = tmp_path / "src"
    source.write_bytes(b"payload")
    digest = hashlib.sha256(b"payload").hexdigest()
    destination = tmp_path / "dst"
    ci.stage_file(source, destination, sha256=digest, size=7, mode=0o555)
    assert destination.read_bytes() == b"payload"
    assert destination.stat().st_mode & 0o777 == 0o555
    with pytest.raises(ci.BundleError):
        ci.stage_file(source, destination, sha256=digest, size=7, mode=0o555)
    assert destination.read_bytes() == b"payload"


@pytest.mark.parametrize("fault", ["hash", "size", "symlink"])
def test_stage_file_refusal_leaves_no_partial_executable(
    tmp_path: Path, fault: str
) -> None:
    source = tmp_path / "src"
    source.write_bytes(b"payload")
    digest = hashlib.sha256(b"payload").hexdigest()
    destination = tmp_path / "dst"
    size = 7
    if fault == "hash":
        digest = "0" * 64
    elif fault == "size":
        size = 8
    else:
        link = tmp_path / "link"
        link.symlink_to(source)
        source = link
    with pytest.raises(ci.BundleError):
        ci.stage_file(source, destination, sha256=digest, size=size, mode=0o555)
    assert not destination.exists()


# --------------------------------------------------------- Cargo log selection


def artifact(name: str, kind: str, executable: str, **extra: Any) -> str:
    test = kind == "test"
    message = {
        "reason": "compiler-artifact",
        "package_id": "path+file:///ws/crates/aiperf#0.1.0",
        "target": {
            "name": name,
            "kind": [kind],
            "src_path": "/ws/crates/aiperf/tests/e2e.rs" if test else "/ws/main.rs",
        },
        "profile": {"test": test},
        "features": list(FEATURES),
        "executable": executable,
    }
    message.update(extra)
    return json.dumps(message)


def write_log(path: Path, *lines: str) -> Path:
    path.write_text(
        "\n".join([*lines, '{"reason":"build-finished","success":true}']) + "\n"
    )
    return path


def test_selects_exactly_one_binary_and_one_e2e_harness(tmp_path: Path) -> None:
    log = write_log(
        tmp_path / "log.jsonl",
        artifact("aiperf", "bin", "/ws/target/aiperf-proof/debug/aiperf"),
        artifact("e2e", "test", "/ws/target/aiperf-proof/debug/deps/e2e-1"),
        artifact("dry_run", "test", "/ws/target/aiperf-proof/debug/deps/dry_run-1"),
    )
    binary, harness = ci.select_artifacts(log)
    assert binary.path == Path("/ws/target/aiperf-proof/debug/aiperf")
    assert harness.path == Path("/ws/target/aiperf-proof/debug/deps/e2e-1")
    assert harness.features == FEATURES


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        "[]",
        "3",
        '{"reason": "compiler-artifact", "executable": "/t/x", "target": []}',
        '{"reason": "compiler-artifact", "executable": "/t/x", "target": {"kind": "bin"}}',
        '{"reason": "compiler-artifact", "executable": "/t/x", "target": {"kind": ["bin"]}}',
        '{"reason": "compiler-artifact", "executable": 5, "target": {"kind": ["bin"]}, "profile": {}}',
        '{"reason": "compiler-artifact", "executable": "/t/x", "target": {"kind": ["bin"]}, "profile": {}, "features": "default"}',
    ],
)
def test_malformed_cargo_messages_are_bundle_errors(tmp_path: Path, raw: str) -> None:
    with pytest.raises(ci.BundleError):
        ci.select_artifacts(write_log(tmp_path / "log.jsonl", raw))


def test_cargo_log_must_be_a_bounded_regular_file_not_a_link(tmp_path: Path) -> None:
    real = write_log(tmp_path / "real.jsonl", artifact("aiperf", "bin", "/t/aiperf"))
    link = tmp_path / "link.jsonl"
    link.symlink_to(real)
    with pytest.raises(ci.BundleError):
        ci.select_artifacts(link)
    oversized = tmp_path / "huge.jsonl"
    oversized.write_bytes(b"{" + b" " * (ci.snapshot.MAX_JSON_LINE + 1))
    with pytest.raises(ci.BundleError, match="exceeds bound"):
        ci.select_artifacts(oversized)


@pytest.mark.parametrize(
    "fault", ["no_harness", "two_harnesses", "wrong_src", "wrong_package", "no_bin"]
)
def test_ambiguous_or_foreign_artifacts_are_refused(tmp_path: Path, fault: str) -> None:
    lines = [
        artifact("aiperf", "bin", "/t/aiperf"),
        artifact("e2e", "test", "/t/deps/e2e-1"),
    ]
    if fault == "no_harness":
        lines.pop()
    elif fault == "two_harnesses":
        lines.append(artifact("e2e", "test", "/t/deps/e2e-2"))
    elif fault == "wrong_src":
        lines[1] = artifact(
            "e2e",
            "test",
            "/t/deps/e2e-1",
            target={
                "name": "e2e",
                "kind": ["test"],
                "src_path": "/ws/other/tests/e2e.rs",
            },
        )
    elif fault == "wrong_package":
        lines[1] = artifact(
            "e2e",
            "test",
            "/t/deps/e2e-1",
            package_id="path+file:///ws/crates/x#other@0.1.0",
        )
    else:
        lines.pop(0)
    with pytest.raises(ci.BundleError):
        ci.select_artifacts(write_log(tmp_path / "log.jsonl", *lines))


# ------------------------------------------------------------ producer command


def test_producer_writes_a_bundle_the_consumer_accepts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = make_workspace(tmp_path)
    monkeypatch.chdir(workspace)
    target = workspace / "target/aiperf-proof"
    aiperf = target / "debug/aiperf"
    harness = target / "debug/deps/e2e-abc123"
    env = job_env(CARGO_TARGET_DIR=str(target))
    calls: dict[str, Any] = {}

    class FakeGate:
        context = {
            "cargo": "cargo 9.9.9\n",
            "rustc": "rustc 9.9.9\n",
            "environment_hashes": {"CARGO_INCREMENTAL": "h"},
        }

        def __init__(self, command: list[str]) -> None:
            calls["gate_command"] = command
            self.root = workspace
            self.target = target

        def __enter__(self) -> FakeGate:
            return self

        def __exit__(self, *_args: object) -> None:
            calls["gate_exited"] = True

        def abort(self) -> None:
            calls["aborted"] = True

        def producer_completed(self, log: Path, status: int) -> str:
            calls["completed"] = (log, status)
            return "verdict"

    def fake_run(command: list[str], *, stdout: Any = None, **_kw: Any) -> int:
        calls["command"] = command
        aiperf.parent.mkdir(parents=True)
        harness.parent.mkdir(parents=True)
        aiperf.write_bytes(FAKE_AIPERF)
        harness.write_bytes(FAKE_HARNESS)
        stdout.write(
            (
                "\n".join(
                    [
                        artifact("aiperf", "bin", str(aiperf)),
                        artifact("e2e", "test", str(harness)),
                        '{"reason":"build-finished","success":true}',
                    ]
                )
                + "\n"
            ).encode()
        )
        return 0

    def fake_provenance(command: list[str] | None = None, **_kw: Any) -> dict[str, Any]:
        return {
            "cwd": str(workspace),
            "observed_head": ci.source_identity(workspace)["head"],
            "observed_worktree": "clean",
            "cargo_lock_sha256": ci.source_identity(workspace)["cargo_lock_sha256"],
            "build_input_freshness": {"decision": "fake"},
        }

    monkeypatch.setattr(ci.freshness, "BuildInputGate", FakeGate)
    monkeypatch.setattr(ci.snapshot, "run_command", fake_run)
    monkeypatch.setattr(ci.snapshot, "producer_provenance", fake_provenance)
    out = tmp_path / "out"
    assert ci.cmd_build(out, env) == 0
    assert calls["command"] == list(ci.BUILD_ARGV) == calls["gate_command"]
    assert calls["gate_exited"] and "aborted" not in calls
    assert {entry.name for entry in out.iterdir()} == ci.BUNDLE_FILES
    manifest, _ = ci.load_bundle(out, workspace=workspace)
    assert manifest["build"]["freshness_gate"] == {"decision": "fake"}
    assert (
        manifest["files"]["aiperf"]["sha256"] == hashlib.sha256(FAKE_AIPERF).hexdigest()
    )
    assert (out / ci.AIPERF_NAME).stat().st_mode & 0o777 == 0o555
    ci.verify_context(manifest, workspace=workspace, env=env)


def test_producer_refuses_wrong_target_dir_and_dirty_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = make_workspace(tmp_path)
    monkeypatch.chdir(workspace)
    with pytest.raises(ci.BundleError, match="CARGO_TARGET_DIR"):
        ci.cmd_build(
            tmp_path / "out", job_env(CARGO_TARGET_DIR=str(workspace / "target"))
        )
    (workspace / "stray").write_text("x")
    with pytest.raises(ci.BundleError, match="dirty"):
        ci.cmd_build(
            tmp_path / "out",
            job_env(CARGO_TARGET_DIR=str(workspace / "target/aiperf-proof")),
        )
    assert not (tmp_path / "out").exists()


def test_producer_failure_aborts_the_gate_and_writes_no_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = make_workspace(tmp_path)
    monkeypatch.chdir(workspace)
    aborted: list[bool] = []

    class FakeGate:
        context: dict[str, Any] = {}

        def __init__(self, _command: list[str]) -> None:
            self.root = workspace

        def __enter__(self) -> FakeGate:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def abort(self) -> None:
            aborted.append(True)

    monkeypatch.setattr(ci.freshness, "BuildInputGate", FakeGate)
    monkeypatch.setattr(ci.snapshot, "run_command", lambda *_a, **_k: 101)
    monkeypatch.setattr(ci.snapshot, "producer_provenance", lambda *_a, **_k: {})
    out = tmp_path / "out"
    status = ci.cmd_build(
        out, job_env(CARGO_TARGET_DIR=str(workspace / "target/aiperf-proof"))
    )
    assert status == 101 and aborted == [True]
    assert not (out / ci.MANIFEST_NAME).exists()


# ------------------------------------------------------------ consumer command


def test_consumer_runs_the_exact_shard_under_the_lease_without_cargo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = make_workspace(tmp_path)
    bundle = make_bundle(tmp_path, workspace)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    out = tmp_path / "child-out.txt"
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("E2E_FAKE_OUT", str(out))
    # Real git and cat (the source-identity gate and the fake harness need them)
    # in an isolated PATH where no Rust toolchain can be reached.
    tools = tmp_path / "isolated-bin"
    tools.mkdir()
    for name in ("git", "cat"):
        found = shutil.which(name)
        assert found is not None
        (tools / name).symlink_to(found)
    assert shutil.which("cargo", path=str(tools)) is None
    assert shutil.which("rustc", path=str(tools)) is None
    monkeypatch.setenv("PATH", str(tools))
    monkeypatch.delenv("CARGO_MANIFEST_DIR", raising=False)

    status = ci.cmd_run(bundle, 1, 2, scratch, job_env())

    assert status == 0
    recorded = out.read_text().splitlines()
    fields = dict(line.split("=", 1) for line in recorded[:4])
    assert fields["cwd"] == str(workspace / "crates/aiperf")
    assert fields["manifest"] == str(workspace / "crates/aiperf")
    # Sorted listing a, b, c, dock; NR % 2 == 1 selects a and c.
    assert fields["args"] == "--exact e2e::a e2e::c --test-threads=1"
    # The harness ran from the private scratch copy, never from the artifact directory.
    assert Path(fields["self"]).parent.parent == scratch
    assert not Path(fields["self"]).is_relative_to(bundle)
    lease = json.loads("".join(recorded[4:]))
    assert lease["producer"]["freshness_claim"].startswith("none")
    assert lease["producer"]["ci_bundle"]["run"]["run_attempt"] == 1
    assert (
        lease["producer"]["ci_bundle"]["manifest_sha256"]
        == hashlib.sha256((bundle / ci.MANIFEST_NAME).read_bytes()).hexdigest()
    )
    assert lease["source"] == ci.expected_cargo_bin_exe(workspace)
    # The lease pins the manifest-verified aiperf bytes in a private snapshot
    # that is not the staged source, and this process owns its lifetime.
    assert lease["sha256"] == hashlib.sha256(FAKE_AIPERF).hexdigest()
    assert lease["snapshot"] != lease["source"]
    # scratch / private / lease directory / aiperf
    assert Path(lease["snapshot"]).parent.parent == Path(fields["self"]).parent
    assert Path(fields["self"]).parent.parent == scratch
    assert lease["owner"]["pid"] == os.getpid()
    # Lease owner cleaned up, private scratch removed, staged source gone.
    assert list(scratch.iterdir()) == []
    assert not (workspace / "target/aiperf-proof/debug/aiperf").exists()
    # The staged binary lives under ignored target/, so the tree is still clean.
    ci.source_identity(workspace)


def test_consumer_runs_exact_ignored_test_from_staged_harness_under_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = make_workspace(tmp_path)
    bundle = make_bundle(tmp_path, workspace)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    out = tmp_path / "exact-out.txt"
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("E2E_FAKE_OUT", str(out))
    tools = tmp_path / "isolated-bin"
    tools.mkdir()
    for name in ("git", "cat"):
        found = shutil.which(name)
        assert found is not None
        (tools / name).symlink_to(found)
    assert shutil.which("cargo", path=str(tools)) is None
    monkeypatch.setenv("PATH", str(tools))
    monkeypatch.delenv("CARGO_MANIFEST_DIR", raising=False)

    status = ci.cmd_run(
        bundle,
        0,
        1,
        scratch,
        job_env(),
        exact="e2e::a",
        ignored=True,
        nocapture=True,
    )

    assert status == 0
    recorded = out.read_text().splitlines()
    fields = dict(line.split("=", 1) for line in recorded[:4])
    assert fields["cwd"] == str(workspace / "crates/aiperf")
    assert fields["args"] == "--exact e2e::a --test-threads=1 --ignored --nocapture"
    assert Path(fields["self"]).parent.parent == scratch
    assert not Path(fields["self"]).is_relative_to(bundle)
    lease = json.loads("".join(recorded[4:]))
    assert lease["source"] == ci.expected_cargo_bin_exe(workspace)
    assert lease["snapshot"] != lease["source"]
    assert list(scratch.iterdir()) == []
    assert not (workspace / "target/aiperf-proof/debug/aiperf").exists()


def test_consumer_refuses_an_exact_selector_absent_from_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = make_workspace(tmp_path)
    bundle = make_bundle(tmp_path, workspace)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    out = tmp_path / "missing-exact-out.txt"
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("E2E_FAKE_OUT", str(out))

    with pytest.raises(ci.BundleError, match="absent from e2e discovery"):
        ci.cmd_run(bundle, 0, 1, scratch, job_env(), exact="e2e::missing")

    assert not out.exists()
    assert list(scratch.iterdir()) == []
    assert not (workspace / "target/aiperf-proof/debug/aiperf").exists()


def test_snapshot_owner_refusal_is_a_labelled_bundle_error_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = make_workspace(tmp_path)
    bundle = make_bundle(tmp_path, workspace)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.chdir(workspace)

    def refuse(_self: object) -> None:
        raise ValueError("snapshot source changed during creation")

    monkeypatch.setattr(ci.snapshot.ExecutableSnapshot, "__enter__", refuse)
    with pytest.raises(ci.BundleError, match="executable snapshot refused"):
        ci.cmd_run(bundle, 1, 2, scratch, job_env())
    assert list(scratch.iterdir()) == []
    assert not (workspace / "target").exists() or not list(
        (workspace / "target").iterdir()
    )
    # A non-ValueError is a programmer error and must not be relabelled.
    monkeypatch.setattr(
        ci.snapshot.ExecutableSnapshot,
        "__enter__",
        lambda _self: (_ for _ in ()).throw(KeyError("bug")),
    )
    with pytest.raises(KeyError):
        ci.cmd_run(bundle, 1, 2, scratch, job_env())


def test_consumer_propagates_the_harness_exit_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = make_workspace(tmp_path)
    bundle = make_bundle(tmp_path, workspace)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("E2E_FAKE_OUT", str(tmp_path / "out.txt"))
    monkeypatch.setenv("E2E_FAKE_STATUS", "7")
    assert ci.cmd_run(bundle, 0, 2, scratch, job_env()) == 7


def test_empty_shard_succeeds_without_running_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = make_workspace(tmp_path)
    bundle = make_bundle(tmp_path, workspace)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    out = tmp_path / "out.txt"
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("E2E_FAKE_OUT", str(out))
    # Four tests, 12 shards: shard 7 receives none.
    assert ci.cmd_run(bundle, 7, 12, scratch, job_env()) == 0
    assert not out.exists()


def test_discovery_failure_returns_its_status_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = make_workspace(tmp_path)
    bundle = make_bundle(tmp_path, workspace, harness=b"#!/bin/sh\nexit 9\n")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.chdir(workspace)
    assert ci.cmd_run(bundle, 0, 2, scratch, job_env()) == 9
    assert list(scratch.iterdir()) == []
    assert not (workspace / "target").exists() or not list(
        (workspace / "target").iterdir()
    )


def test_listing_beyond_the_byte_bound_is_refused(tmp_path: Path) -> None:
    listing = tmp_path / "list.txt"
    with listing.open("wb") as handle:
        handle.truncate(ci.MAX_LISTING_BYTES + 1)
    with pytest.raises(ci.BundleError, match="bound"):
        ci._read_listing(listing)


def test_no_discovered_tests_refuses_an_unfiltered_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = make_workspace(tmp_path)
    bundle = make_bundle(
        tmp_path,
        workspace,
        harness=b'#!/bin/sh\n[ "$1" = --list ] && exit 0\ntouch "$E2E_FAKE_OUT"\n',
    )
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    out = tmp_path / "out.txt"
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("E2E_FAKE_OUT", str(out))
    assert ci.cmd_run(bundle, 0, 2, scratch, job_env()) == 1
    assert not out.exists()


@pytest.mark.parametrize("fault", ["aiperf", "harness"])
def test_tampered_executable_is_refused_before_anything_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    workspace = make_workspace(tmp_path)
    bundle = make_bundle(tmp_path, workspace)
    name = ci.AIPERF_NAME if fault == "aiperf" else ci.HARNESS_NAME
    original = (bundle / name).read_bytes()
    (bundle / name).write_bytes(original[:-1] + b"X")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    out = tmp_path / "out.txt"
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("E2E_FAKE_OUT", str(out))
    with pytest.raises(ci.BundleError, match="hash"):
        ci.cmd_run(bundle, 1, 2, scratch, job_env())
    assert not out.exists()
    assert not (workspace / "target/aiperf-proof/debug/aiperf").exists()


def test_wrong_revision_stages_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = make_workspace(tmp_path)
    bundle = make_bundle(tmp_path, workspace)
    subprocess.run(
        [*GIT, "commit", "-q", "--allow-empty", "-m", "advance"],
        cwd=workspace,
        check=True,
    )
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.chdir(workspace)
    with pytest.raises(ci.BundleError, match="head"):
        ci.cmd_run(bundle, 1, 2, scratch, job_env())
    assert not (workspace / "target").exists()
    assert list(scratch.iterdir()) == []


def test_preexisting_proof_target_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = make_workspace(tmp_path)
    bundle = make_bundle(tmp_path, workspace)
    existing = workspace / "target/aiperf-proof"
    existing.mkdir(parents=True)
    (existing / "keep").write_text("not ours")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.chdir(workspace)
    with pytest.raises(ci.BundleError, match="fresh directory"):
        ci.cmd_run(bundle, 1, 2, scratch, job_env())
    assert (existing / "keep").read_text() == "not ours"
    assert list(scratch.iterdir()) == []


@pytest.mark.parametrize(
    "kind", ["relative", "in_tree", "in_tree_symlinked", "missing"]
)
def test_scratch_must_be_absolute_real_and_outside_the_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    workspace = make_workspace(tmp_path)
    bundle = make_bundle(tmp_path, workspace)
    monkeypatch.chdir(workspace)
    if kind == "relative":
        (workspace / "rel").mkdir()
        scratch = Path("rel")
    elif kind == "in_tree":
        scratch = workspace / "scratch"
        scratch.mkdir()
    elif kind == "in_tree_symlinked":
        (workspace / "inside").mkdir()
        scratch = tmp_path / "alias"
        scratch.symlink_to(workspace / "inside")
    else:
        scratch = tmp_path / "missing"
    with pytest.raises(ci.BundleError, match="scratch"):
        ci.cmd_run(bundle, 1, 2, scratch, job_env())
    assert not (workspace / "target").exists()


@pytest.mark.parametrize("runner_temp", [None, ""])
def test_unset_or_empty_scratch_is_refused_before_anything_else(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    runner_temp: str | None,
) -> None:
    workspace = make_workspace(tmp_path)
    monkeypatch.chdir(workspace)
    monkeypatch.setattr(ci.freshness, "arm_lease_lifetime", lambda: None)
    if runner_temp is None:
        monkeypatch.delenv("RUNNER_TEMP", raising=False)
    else:
        monkeypatch.setenv("RUNNER_TEMP", runner_temp)
    status = ci.main(
        ["run", "--bundle", str(tmp_path / "b"), "--shard", "0", "--shards", "12"]
    )
    assert status == 2
    assert "RUNNER_TEMP" in capsys.readouterr().err


def test_producer_output_inside_the_checkout_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = make_workspace(tmp_path)
    monkeypatch.chdir(workspace)
    env = job_env(CARGO_TARGET_DIR=str(workspace / "target/aiperf-proof"))
    with pytest.raises(ci.BundleError, match="outside the checkout"):
        ci.cmd_build(workspace / "out", env)
    with pytest.raises(ci.BundleError, match="outside the checkout"):
        ci.cmd_build(Path("out"), env)
    assert not (workspace / "out").exists()


def test_filesystem_errors_at_the_boundary_are_reported_without_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(*_args: object, **_kwargs: object) -> int:
        raise PermissionError(13, "Permission denied", "/some/path")

    monkeypatch.setattr(ci.freshness, "arm_lease_lifetime", lambda: None)
    monkeypatch.setattr(ci, "cmd_run", failing)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    status = ci.main(
        ["run", "--bundle", str(tmp_path / "b"), "--shard", "0", "--shards", "12"]
    )
    err = capsys.readouterr().err
    assert status == 2 and "EACCES" in err and "/some/path" in err
    # Programmer errors are not swallowed by the boundary handler.
    monkeypatch.setattr(
        ci, "cmd_run", lambda *_a, **_k: (_ for _ in ()).throw(KeyError("bug"))
    )
    with pytest.raises(KeyError):
        ci.main(
            ["run", "--bundle", str(tmp_path / "b"), "--shard", "0", "--shards", "12"]
        )


def test_cli_reports_refusal_without_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = make_workspace(tmp_path)
    monkeypatch.chdir(workspace)
    monkeypatch.setattr(ci.freshness, "arm_lease_lifetime", lambda: None)
    status = ci.main(
        [
            "run",
            "--bundle",
            str(tmp_path / "missing"),
            "--shard",
            "0",
            "--shards",
            "12",
            "--scratch",
            str(tmp_path),
        ]
    )
    assert status == 2
    assert "E2E_BUNDLE_REFUSED" in capsys.readouterr().err


def test_script_runs_isolated_from_an_unrelated_directory(tmp_path: Path) -> None:
    """`python -I` direct invocation must resolve its sibling tools without cwd."""
    hostile = tmp_path / "hostile"
    hostile.mkdir()
    (hostile / "json.py").write_text("raise SystemExit('hijacked')\n")
    result = subprocess.run(
        [sys.executable, "-I", str(ROOT / "tools/ci_e2e_artifact.py"), "--help"],
        cwd=hostile,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "build" in result.stdout and "run" in result.stdout


# ------------------------------------------------------------------- workflow


def workflow() -> dict[str, Any]:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def run_text(job: dict[str, Any]) -> str:
    return "\n".join(step.get("run", "") for step in job["steps"])


def uses(job: dict[str, Any]) -> list[str]:
    return [step["uses"] for step in job["steps"] if "uses" in step]


def test_shards_consume_the_one_build_and_do_not_invoke_cargo() -> None:
    jobs = workflow()["jobs"]
    shards, build = jobs["e2e-shards"], jobs["e2e-build"]
    assert shards["needs"] == "e2e-build"
    assert len(shards["strategy"]["matrix"]["shard"]) == 12
    assert not any(
        u.startswith(("dtolnay/rust-toolchain", "swatinem/rust-cache"))
        for u in uses(shards)
    )
    assert not any(step.get("name") == RUSTUP_STEP for step in shards["steps"])
    text = run_text(shards)
    # The one `make` a shard may run warms the offline tokenizer cache; the
    # target is proven build-free below, so the single-compile contract holds.
    prefetch_step = "make prefetch-test-tokenizers"
    assert [
        step.get("run")
        for step in shards["steps"]
        if step.get("name") == "Pre-fetch tokenizers into the HF cache"
    ] == [prefetch_step]
    for forbidden in (
        "cargo ",
        "uv run",
        "native_executable_snapshot",
        "tar ",
    ):
        assert forbidden not in text
    assert "make " not in text.replace(prefetch_step, "")
    assert "exec python3 -I tools/ci_e2e_artifact.py run" in text
    assert "exec python3 -I tools/ci_e2e_artifact.py build" in run_text(build)
    # Exactly one compile for the twelve shards.
    assert any(step.get("name") == RUSTUP_STEP for step in build["steps"])


def test_shard_prefetch_target_cannot_compile_or_sync_the_project() -> None:
    """The shard's cache warm must not become a second build path."""
    lines = MAKEFILE.read_text(encoding="utf-8").splitlines()
    start = next(
        index
        for index, line in enumerate(lines)
        if line.startswith("prefetch-test-tokenizers:")
    )
    target = [lines[start]]
    for line in lines[start + 1 :]:
        if line and not line.startswith(("\t", " ")):
            break
        target.append(line)
    recipe = "\n".join(target)
    assert "cargo" not in recipe.lower()
    assert "native_executable_snapshot" not in recipe
    assert "--no-project" in recipe


def test_shard_env_preserves_deadlines_tokenizer_offline_and_build_contract() -> None:
    jobs = workflow()["jobs"]
    shards = jobs["e2e-shards"]
    run = next(
        step
        for step in shards["steps"]
        if "ci_e2e_artifact.py run" in step.get("run", "")
    )
    assert run["env"] == {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    assert shards["env"]["AIPERF_E2E_DEADLINE_SCALE"] == "4"
    assert shards["env"]["RUST_BACKTRACE"] == "1"
    # The shard cap is a ceiling, not a measured duration.
    assert shards["timeout-minutes"] == 240
    assert jobs["e2e-build"]["timeout-minutes"] == 240
    for name in ("e2e-build", "e2e-shards", "ipv6-wire-proof"):
        env = jobs[name]["env"]
        assert {key: env[key] for key in ci.BUILD_ENV} == ci.BUILD_ENV
        assert not set(env) & set(ci.FORBIDDEN_BUILD_ENV)
    build = next(
        step
        for step in jobs["e2e-build"]["steps"]
        if "ci_e2e_artifact.py build" in step.get("run", "")
    )
    assert (
        build["env"]["CARGO_TARGET_DIR"]
        == f"${{{{ github.workspace }}}}/{NATIVE_DIR}/target/aiperf-proof"
    )
    assert '--shards "${{ strategy.job-total }}"' in run["run"]
    assert '--shard "${{ matrix.shard }}"' in run["run"]


def test_bundle_is_same_run_downloaded_into_fresh_runner_temp_and_last_step_runs_nothing() -> (
    None
):
    jobs = workflow()["jobs"]
    upload = next(
        s
        for s in jobs["e2e-build"]["steps"]
        if str(s.get("uses", "")).startswith("actions/upload-artifact")
    )
    download = next(
        s
        for s in jobs["e2e-shards"]["steps"]
        if str(s.get("uses", "")).startswith("actions/download-artifact")
    )
    assert (
        upload["with"]["name"]
        == download["with"]["name"]
        == "e2e-bundle-${{ github.run_id }}"
    )
    assert upload["with"]["if-no-files-found"] == "error"
    assert download["with"]["path"].startswith("${{ runner.temp }}/")
    assert "matrix.shard" in download["with"]["path"]
    assert "run-id" not in download["with"] and "github-token" not in download["with"]
    steps = jobs["e2e-shards"]["steps"]
    index = next(
        i for i, s in enumerate(steps) if "ci_e2e_artifact.py run" in s.get("run", "")
    )
    assert all("run" not in step for step in steps[index + 1 :])
    assert steps[index + 1].get("if") == "failure()"
    assert index > next(
        i
        for i, s in enumerate(steps)
        if "uses" in s and "download-artifact" in s["uses"]
    )


def test_dispatch_only_ipv6_job_retains_attested_proof_and_failure_diagnostics() -> (
    None
):
    jobs = workflow()["jobs"]
    job = jobs["ipv6-wire-proof"]
    assert job["needs"] == "e2e-build"
    assert job["if"] == "github.event_name == 'workflow_dispatch'"
    assert job["timeout-minutes"] == 30
    assert jobs["e2e-shards"]["needs"] == "e2e-build"
    assert all(
        "IPv6" not in step.get("name", "") for step in jobs["e2e-build"]["steps"]
    )
    steps = job["steps"]
    run = next(
        step
        for step in steps
        if step.get("name") == "Run the exact bracketed IPv6 native CLI wire witness"
    )
    assert job["env"]["AIPERF_E2E_PROOF_SOURCE_REVISION"] == "${{ github.sha }}"
    assert run["env"]["AIPERF_E2E_PROOF_DIR"] == "${{ runner.temp }}/ipv6-wire-proof"
    assert job["env"]["AIPERF_E2E_DEADLINE_SCALE"] == "4"
    assert job["env"]["RUST_BACKTRACE"] == "1"
    assert 'install -d -m 700 "${AIPERF_E2E_PROOF_DIR:?}"' in run["run"]
    assert "exec python3 -I tools/ci_e2e_artifact.py run-exact" in run["run"]
    assert "--ignored --nocapture" in run["run"]
    assert (
        "--exact e2e::test_url_userinfo::bracketed_ipv6_userinfo_derives_basic_and_keeps_brackets_in_host"
        in run["run"]
    )
    assert '"${RUNNER_TEMP:?}/e2e-bundle"' in run["run"]
    run_index = steps.index(run)
    stage = steps[run_index + 1]
    assert stage["name"] == "Attest and stage the IPv6 proof executables"
    assert "if" not in stage
    embedded_python = stage["run"].split("<<'PY'\n", 1)[1].split("\nPY", 1)[0]
    ast.parse(embedded_python)
    assert (
        'proof["source_revision_from_runner"] != build["source"]["head"]'
        in stage["run"]
    )
    assert stage["run"].count('observed["sha256"] != expected["sha256"]') == 1
    assert stage["run"].count('observed["bytes"] != expected["size"]') == 1
    assert '"native_executable", "aiperf", "aiperf"' in stage["run"]
    assert '"libtest_executable", "e2e-harness", "e2e-harness"' in stage["run"]
    assert 'proof_root / "ci-build-manifest.json"' in stage["run"]
    assert 'proof_root / "attestation.json"' in stage["run"]
    assert '"run_attempt": int(os.environ["GITHUB_RUN_ATTEMPT"])' in stage["run"]
    assert '"executed_sha": os.environ["GITHUB_SHA"]' in stage["run"]
    assert 'b"user:pass"' in stage["run"]
    assert 'b"dXNlcjpwYXNz"' in stage["run"]
    upload = steps[run_index + 2]
    assert upload["if"] == "${{ !cancelled() }}"
    assert upload["uses"] == "actions/upload-artifact@v5"
    assert upload["with"] == {
        "name": "ipv6-wire-proof-${{ github.run_id }}-attempt-${{ github.run_attempt }}",
        "path": "${{ runner.temp }}/ipv6-wire-proof",
        "if-no-files-found": "error",
        "include-hidden-files": True,
        "retention-days": 90,
    }


def test_primary_and_timing_jobs_keep_their_own_builds() -> None:
    jobs = workflow()["jobs"]
    assert set(jobs) == {
        "rust-e2e",
        "e2e-build",
        "e2e-shards",
        "e2e-timing-serial",
        "ipv6-wire-proof",
        "e2e-native-playback",
    }
    assert "needs" not in jobs["rust-e2e"] and "needs" not in jobs["e2e-timing-serial"]
    # The playback job consumes the bundle's aiperf rather than rebuilding it.
    playback = jobs["e2e-native-playback"]
    assert playback["needs"] == "e2e-build"
    assert "artifact.verify_context(" in run_text(playback)
    assert "cargo build" not in run_text(playback)
    assert "make test-e2e-rust-timing-serial" in run_text(jobs["e2e-timing-serial"])
    assert "make test-rust-lib" in run_text(jobs["rust-e2e"])
