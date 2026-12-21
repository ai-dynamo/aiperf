# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Dockerfile compiles the wheel and the mock once and installs that wheel.

``wheel-builder`` runs the maturin build and the mock-server cargo build in one
``RUN`` step after a single ``find . -exec touch``: a second touch between them
would re-dirty every workspace crate the mock shares with the wheel, so Cargo
would recompile them. These source checks pin the single-touch, single-``RUN``
structure, the build inputs, and that every later stage consumes the
built wheel instead of compiling the project again. They parse the Dockerfile
only; they do not run Docker.

The execution checks at the end run the consumer's real ``Verify and load image
bundle`` shell step against synthetic bundles with a fake ``docker`` (no
daemon), proving that every refusal happens before any image is loaded.

The chaos workflow checks below pin the same-run producer/consumer split:
``build-images`` runs the three Docker builds once and hands a checksummed
bundle to the matrix legs, which verify it and never build.
"""

from __future__ import annotations

import gzip
import hashlib
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

from tools.repo_layout import NATIVE_DIR, NATIVE_ROOT, REPO_ROOT, to_repo_path

DOCKERFILE = NATIVE_ROOT / "Dockerfile"
CHAOS = REPO_ROOT / ".github/workflows/rust-kubernetes-chaos-tests.yml"
MAKEFILE = NATIVE_ROOT / "Makefile"

MOUNTS = (
    "--mount=type=cache,id=aiperf-cargo-registry-${TARGETARCH},"
    "target=/root/.cargo/registry,sharing=locked",
    "--mount=type=cache,id=aiperf-cargo-git-${TARGETARCH},"
    "target=/root/.cargo/git,sharing=locked",
    "--mount=type=cache,id=aiperf-cargo-target-${TARGETARCH},"
    "target=/workspace/target,sharing=locked",
)
MATURIN_BUILD = (
    "maturin build --out /dist --profile ${CARGO_BUILD_PROFILE} ${CLI_FEATURES}"
)
MOCK_BUILD = (
    'cargo build --locked --profile "${CARGO_BUILD_PROFILE}" -p aiperf-mock-server'
)
TOUCH = "find . -path ./target -prune -o -type f -exec touch {} +"
# Anything that would compile or install the project from source in a stage that
# must consume the prebuilt wheel.
SOURCE_BUILD = re.compile(
    r"\bmaturin\b|\bcargo\b|\buv\s+pip\s+install\s+(?:-e\b|--editable\b|\.)"
    r"|\buv\s+build\b|\bpip\s+install\s+(?:-e\b|\.)"
)


@dataclass(frozen=True)
class Instruction:
    stage: str
    keyword: str
    text: str


def _parse(path: Path) -> list[Instruction]:
    """Join backslash continuations and tag each instruction with its stage."""
    out: list[Instruction] = []
    stage = ""
    pending: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not pending and (not line or line.startswith("#")):
            continue
        continued = line.endswith("\\")
        pending.append(line[:-1].rstrip() if continued else line)
        if continued:
            continue
        text = " ".join(pending)
        pending = []
        keyword = text.split(None, 1)[0].upper()
        if keyword == "FROM":
            match = re.search(r"\bAS\s+(\S+)\s*$", text, re.IGNORECASE)
            assert match, f"FROM without a stage name: {text}"
            stage = match.group(1)
        out.append(Instruction(stage, keyword, text))
    assert not pending, "Dockerfile ends inside a continuation"
    return out


@pytest.fixture(scope="module")
def instructions() -> list[Instruction]:
    return _parse(DOCKERFILE)


def _stage(instructions: list[Instruction], name: str) -> list[Instruction]:
    found = [i for i in instructions if i.stage == name]
    assert found, f"stage {name!r} missing from the Dockerfile"
    return found


def _runs(instructions: list[Instruction], name: str) -> list[str]:
    return [i.text for i in _stage(instructions, name) if i.keyword == "RUN"]


@pytest.fixture(scope="module")
def build_run(instructions: list[Instruction]) -> str:
    """The one wheel-builder RUN that compiles the wheel and the mock."""
    runs = [r for r in _runs(instructions, "wheel-builder") if "maturin build" in r]
    assert len(runs) == 1, "wheel-builder must have exactly one maturin build RUN"
    return runs[0]


def test_wheel_and_mock_build_in_one_run(
    instructions: list[Instruction], build_run: str
) -> None:
    assert MATURIN_BUILD in build_run
    assert MOCK_BUILD in build_run
    # No other wheel-builder RUN may compile or touch sources: a second build
    # step would reintroduce the second touch and the duplicate compile.
    others = [r for r in _runs(instructions, "wheel-builder") if r != build_run]
    for run in others:
        assert not re.search(r"\bcargo build\b|\bmaturin build\b|\btouch\b", run), run


def test_inputs_are_touched_exactly_once_before_either_build(build_run: str) -> None:
    assert build_run.count("touch") == 1
    assert build_run.count(TOUCH) == 1
    touch_at = build_run.index(TOUCH)
    assert touch_at < build_run.index(MATURIN_BUILD)
    assert touch_at < build_run.index(MOCK_BUILD)


def test_wheel_is_built_before_the_mock_and_the_mock_is_published_last(
    build_run: str,
) -> None:
    maturin_at = build_run.index(MATURIN_BUILD)
    mock_at = build_run.index(MOCK_BUILD)
    mkdir_at = build_run.index("mkdir -p /mock-bin")
    copy_at = build_run.index('cp "target/${TARGET_DIR}/aiperf-mock-server" /mock-bin/')
    assert maturin_at < mock_at < mkdir_at < copy_at
    assert build_run.rstrip().endswith("/mock-bin/")


def test_run_keeps_the_same_three_cache_mounts(build_run: str) -> None:
    assert build_run.count("--mount=") == len(MOUNTS)
    for mount in MOUNTS:
        assert build_run.count(mount) == 1, mount


def test_steps_are_chained_so_either_build_failing_fails_the_layer(
    build_run: str,
) -> None:
    body = build_run.split(MOUNTS[-1], 1)[1]
    # Drop `$(...)` substitutions and `case ... esac` blocks: their `;`, `;;`
    # and `|` are shell syntax, not command separators between build steps.
    body = re.sub(r"\$\([^()]*(?:\([^()]*\)[^()]*)*\)", "", body)
    body = re.sub(r"\bcase\b.*?\besac\b", "case-block", body)
    assert not re.search(r";|\|\||\|", body), body
    assert "set +e" not in body
    for before, after in (
        ("cd /workspace", TOUCH),
        (TOUCH, "export CARGO_BUILD_JOBS="),
        ("case-block", MATURIN_BUILD),
        (MATURIN_BUILD, MOCK_BUILD),
        (MOCK_BUILD, "mkdir -p /mock-bin"),
        ("mkdir -p /mock-bin", 'cp "target/${TARGET_DIR}'),
    ):
        pattern = re.escape(before) + r"[^&]*?&&\s*" + re.escape(after)
        assert re.search(pattern, body), f"{before!r} is not && chained to {after!r}"


def test_build_inputs_are_unchanged(build_run: str) -> None:
    # Parallelism: one export, before either build.
    assert build_run.count("export CARGO_BUILD_JOBS=") == 1
    assert build_run.index("export CARGO_BUILD_JOBS=") < build_run.index(MATURIN_BUILD)
    assert 'if [ "$n" -gt 32 ]; then echo 32; else echo "$n"; fi' in build_run
    # Feature profiles.
    assert 'offline) CLI_FEATURES="--features full" ;;' in build_run
    assert (
        'online)  CLI_FEATURES="--no-default-features --features '
        "remote-datasets,grpc,distributed,eval,kube,eval-kubernetes,"
        'server-metrics-storage" ;;' in build_run
    )
    assert "unknown AIPERF_RUNNER_PROFILE=" in build_run
    # The mock keeps its own feature graph: no feature flags are shared.
    mock_step = build_run.split(MOCK_BUILD, 1)[1].split("&&", 1)[0]
    assert "--features" not in MOCK_BUILD + mock_step


def test_target_dir_is_computed_once_before_the_builds(build_run: str) -> None:
    assert build_run.count('case "${CARGO_BUILD_PROFILE}" in') == 1
    assert build_run.count("TARGET_DIR=debug") == 1
    assert build_run.count('TARGET_DIR="${CARGO_BUILD_PROFILE}"') == 1
    assert build_run.index('case "${CARGO_BUILD_PROFILE}" in') < build_run.index(
        MATURIN_BUILD
    )
    assert build_run.count("${TARGET_DIR}") == 1


def test_wheel_artifact_exports_only_the_wheel(instructions: list[Instruction]) -> None:
    stage = _stage(instructions, "wheel-artifact")
    assert [i.keyword for i in stage] == ["FROM", "COPY"]
    assert stage[0].text.split()[1] == "scratch"
    assert stage[1].text == "COPY --from=wheel-builder /dist/ /"


def test_runtime_image_installs_the_built_wheel_and_mock(
    instructions: list[Instruction],
) -> None:
    runs = _runs(instructions, "env-builder")
    copies = [
        i.text for i in _stage(instructions, "env-builder") if i.keyword == "COPY"
    ]
    assert "COPY --from=wheel-builder /dist /dist" in copies
    assert (
        "COPY --from=wheel-builder /mock-bin/aiperf-mock-server "
        "/opt/aiperf/venv/bin/aiperf-mock-server"
    ) in copies
    installs = [r for r in runs if "file://${WHEEL}" in r]
    assert len(installs) == 1
    assert (
        'uv pip install --no-deps "aiperf[botorch,accuracy] @ file://${WHEEL}"'
        in installs[0]
    )
    assert "WHEEL=$(ls /dist/aiperf-*.whl)" in installs[0]
    # The project is never built from source here: the locked sync must skip it.
    syncs = [r for r in runs if "uv sync" in r]
    assert len(syncs) == 1
    assert "--no-install-project" in syncs[0]
    for run in runs:
        assert not SOURCE_BUILD.search(run), run


def test_test_image_installs_the_built_wheel_not_the_project(
    instructions: list[Instruction],
) -> None:
    stage = _stage(instructions, "test")
    assert stage[0].text.split()[1] == "env-builder"
    copies = [i.text for i in stage if i.keyword == "COPY"]
    assert copies == ["COPY --from=wheel-builder /dist /tmp/dist"]
    runs = [i.text for i in stage if i.keyword == "RUN"]
    installs = [r for r in runs if "file://${WHEEL}" in r]
    assert len(installs) == 1
    assert 'uv pip install "aiperf[test] @ file://${WHEEL}"' in installs[0]
    assert "WHEEL=$(ls /tmp/dist/aiperf-*.whl)" in installs[0]
    for run in runs:
        assert not SOURCE_BUILD.search(run), run


def test_only_wheel_builder_compiles_rust(instructions: list[Instruction]) -> None:
    for item in instructions:
        if item.keyword != "RUN" or item.stage == "wheel-builder":
            continue
        assert not re.search(r"\bcargo\b|\bmaturin\b|\brustup\b", item.text), (
            f"{item.stage}: {item.text}"
        )


# --- Chaos workflow: one same-run producer, verifying consumers ---------------

BUILD_ACTION = "docker/build-push-action@v6"
BUNDLE_ARTIFACT = "${{ env.IMAGE_BUNDLE_ARTIFACT }}"


@pytest.fixture(scope="module")
def chaos() -> dict:
    return yaml.safe_load(CHAOS.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def producer(chaos: dict) -> dict:
    return chaos["jobs"]["build-images"]


@pytest.fixture(scope="module")
def consumer(chaos: dict) -> dict:
    return chaos["jobs"]["kubernetes-chaos-tests"]


def _step(job: dict, name: str) -> dict:
    found = [s for s in job["steps"] if s.get("name") == name]
    assert len(found) == 1, f"expected exactly one step named {name!r}"
    return found[0]


def _index(job: dict, name: str) -> int:
    return job["steps"].index(_step(job, name))


def test_chaos_workflow_has_exactly_one_producer_and_one_consumer_job(
    chaos: dict,
) -> None:
    assert set(chaos["jobs"]) == {"build-images", "kubernetes-chaos-tests"}
    assert (
        chaos["env"]["IMAGE_BUNDLE_ARTIFACT"]
        == "aiperf-chaos-images-${{ github.run_id }}"
    )


def test_producer_builds_wheel_runtime_and_mock_once(producer: dict) -> None:
    builds = [s for s in producer["steps"] if s.get("uses") == BUILD_ACTION]
    # Action inputs are repository-root relative; the build inputs live in the
    # native tree.
    assert [(b["with"]["file"], b["with"]["target"]) for b in builds] == [
        (to_repo_path("Dockerfile"), "wheel-artifact"),
        (to_repo_path("Dockerfile"), "runtime"),
        (to_repo_path("dev/deploy/Dockerfile.mock-server"), "runtime"),
    ]
    assert [b["timeout-minutes"] for b in builds] == [120, 120, 40]
    assert producer["timeout-minutes"] == 420
    wheel, runtime, mock = builds
    assert wheel["with"]["outputs"] == f"type=local,dest=./{NATIVE_DIR}/wheel-raw"
    assert runtime["with"]["build-args"] == "ENABLE_FFMPEG=0"
    assert runtime["with"]["tags"] == "aiperf:local"
    assert mock["with"]["tags"] == "aiperf-mock-server:latest"
    for build in builds:
        assert build["with"]["platforms"] == "linux/amd64"
        assert "cache-from" in build["with"]
        assert build["with"]["cache-to"].endswith("mode=max,ignore-error=true")
    setups = [
        s for s in producer["steps"] if "setup-buildx-action" in s.get("uses", "")
    ]
    assert len(setups) == 1


def test_consumer_never_builds_or_exports_a_cache(consumer: dict) -> None:
    text = yaml.safe_dump(consumer)
    assert BUILD_ACTION not in text
    assert "setup-buildx-action" not in text
    assert "cache-to" not in text and "cache-from" not in text
    assert not re.search(r"docker\s+(?:buildx\s+)?build\b|\bbuildx\b", text)
    assert not re.search(r"\bcargo\b|\bmaturin\b", text)
    assert consumer["needs"] == "build-images"
    assert consumer["timeout-minutes"] == 420


def test_bundle_is_uploaded_uncompressed_and_downloaded_same_run_only(
    producer: dict, consumer: dict
) -> None:
    upload = _step(producer, "Upload image bundle")
    assert upload["uses"].startswith("actions/upload-artifact@")
    assert upload["with"]["name"] == BUNDLE_ARTIFACT
    assert upload["with"]["compression-level"] == 0
    assert upload["with"]["if-no-files-found"] == "error"
    download = _step(consumer, "Download image bundle")
    assert download["uses"].startswith("actions/download-artifact@")
    assert download["with"]["name"] == BUNDLE_ARTIFACT
    # A same-run download takes no token, run id or repository: it cannot
    # reach another run's artifact.
    assert set(download["with"]) == {"name", "path"}
    assert "steps.bundle-dir.outputs.dir" in download["with"]["path"]
    assert "RUNNER_TEMP" in _step(consumer, "Create image bundle directory")["run"]
    assert "mktemp -d" in _step(consumer, "Create image bundle directory")["run"]
    assert "RUNNER_TEMP" in _step(producer, "Assemble image bundle")["run"]


def test_producer_bundle_carries_images_exact_wheel_receipt_and_checksums(
    producer: dict,
) -> None:
    run = _step(producer, "Assemble image bundle")["run"]
    assert "docker save aiperf:local | gzip" in run
    assert "docker save aiperf-mock-server:latest | gzip" in run
    assert "wheel_count" in run and "-ne 1" in run
    assert "git rev-parse HEAD" in run and "GITHUB_SHA" in run
    for key in ("schema=", "kind=", "source_sha=", "run_id=", "wheel=", "platform="):
        assert key in run
    assert "sha256sum --" in run and "> SHA256SUMS" in run
    assert run.lstrip().startswith("set -euo pipefail")


def test_consumer_verifies_the_bundle_before_loading_and_installing(
    consumer: dict,
) -> None:
    order = [
        "Download image bundle",
        "Verify and load image bundle",
        "Install dependencies",
        "Report pre-test disk and tool versions",
    ]
    indexes = [_index(consumer, n) for n in order]
    assert indexes == sorted(indexes)
    assert _index(consumer, "Run ${{ matrix.label }} tests") > indexes[-1]

    verify = _step(consumer, "Verify and load image bundle")
    run = verify["run"]
    assert verify["env"]["EXPECTED_SHA"] == "${{ github.sha }}"
    assert verify["env"]["EXPECTED_RUN_ID"] == "${{ github.run_id }}"
    assert run.lstrip().startswith("set -euo pipefail")
    # Validation precedes every load and the wheel hand-off.
    for needle in (
        "unexpected file set",
        "sha256sum --check --strict",
        'git -C "${GITHUB_WORKSPACE}" rev-parse HEAD',
        "receipt.txt",
    ):
        assert needle in run, needle
    first_load = run.index("docker load")
    assert run.index("sha256sum --check --strict") < first_load
    assert run.index("rev-parse HEAD") < first_load
    assert run.index("expected_fixed=") < first_load
    assert run.count("docker load") == 2
    assert run.index("docker load") < run.index("wheel-raw")


def test_consumer_never_executes_bundle_contents(consumer: dict) -> None:
    run = _step(consumer, "Verify and load image bundle")["run"]
    # The receipt is parsed key by key, never sourced; nothing from the bundle
    # is evaluated or run, and no archive is extracted to disk.
    # `source`/`.` only execute a file in command position (line start or after
    # a shell separator); the word also appears in plain text such as the
    # "receipt source sha" diagnostic and the `source_sha` receipt key.
    assert not re.search(r"\beval\b|\bbash\s+\"|\bsh\s+\"", run)
    assert not re.search(r"(?m:(?:^|[;&|({])\s*(?:source|\.)\s+\S)", run)
    assert not re.search(r"\btar\b\s+-?x", run)
    assert "unexpected receipt key" in run
    assert "duplicate receipt key" in run


def test_wheel_lands_in_the_makefile_wheel_dir_before_install(consumer: dict) -> None:
    default = re.search(
        r"^WHEEL_DIR \?= (\S+)$", MAKEFILE.read_text(encoding="utf-8"), re.M
    )
    assert default, "Makefile WHEEL_DIR default missing"
    wheel_dir = default.group(1)
    run = _step(consumer, "Verify and load image bundle")["run"]
    assert f"mkdir -- {wheel_dir}" in run
    assert f'"{wheel_dir}/${{wheel}}"' in run
    install = _step(consumer, "Install dependencies")
    assert install["run"] == "make ci-install-wheel PYTHON_VERSION=3.12"
    assert install["timeout-minutes"] == 75


def test_chaos_matrix_environment_tools_and_teardown_are_preserved(
    consumer: dict,
) -> None:
    matrix = consumer["strategy"]["matrix"]["include"]
    assert [(m["id"], m["make_target"]) for m in matrix] == [
        ("direct", "kubernetes-chaos-tests-ci"),
        ("unified", "kubernetes-chaos-aiperf-tests-ci"),
    ]
    assert consumer["strategy"]["fail-fast"] is False
    env = consumer["env"]
    assert env["K8S_TEST_KEEP_CLUSTER_ON_FAILURE"] == "true"
    assert env["AIPERF_K8S_SHARE_PROCESS_NAMESPACE"] == "true"
    assert env["K8S_TEST_DIAGNOSTICS_DIR"] == "k8s-chaos-logs/pytest-dump"
    tests = _step(consumer, "Run ${{ matrix.label }} tests")
    assert tests["timeout-minutes"] == 165
    assert 'args="--k8s-skip-build ${PYTEST_ARGS}"' in tests["run"]
    assert (
        _step(consumer, "Collect cluster diagnostics on failure")["if"] == "failure()"
    )
    assert _step(consumer, "Upload cluster diagnostics")["if"] == "failure()"
    assert _step(consumer, "Teardown Kind cluster")["if"] == "always()"


# --- Chaos consumer: execute the real verifier against synthetic bundles ------

_linux_bash = pytest.mark.skipif(
    sys.platform != "linux"
    or any(shutil.which(tool) is None for tool in ("bash", "git", "sha256sum", "gzip")),
    reason="the bundle verifier is a GNU/Linux bash step (find -printf, stat -c)",
)

WHEEL_NAME = "aiperf-0.14.0-py3-none-manylinux_2_28_x86_64.whl"
RUN_ID = "424242"
IMAGE_PAYLOADS = (b"aiperf-image-bytes", b"mock-image-bytes")
FAKE_DOCKER = """#!/bin/bash
set -eu
printf '%s\\n' "$*" >> "${FAKE_DOCKER_LOG}"
if [ "${1:-}" = "load" ]; then cat >> "${FAKE_DOCKER_STDIN}"; fi
"""
_GIT_ENV = {
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.invalid",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.invalid",
}


@dataclass
class BundleCase:
    root: Path
    workspace: Path
    bundle: Path
    script: Path
    log: Path
    stdin: Path
    sha: str
    env: dict[str, str]


def _git(workspace: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(workspace), *args],
        check=True,
        capture_output=True,
        text=True,
        env={**_GIT_ENV, "PATH": "/usr/local/bin:/usr/bin:/bin"},
    ).stdout.strip()


def _write_receipt(case: BundleCase, **overrides: str) -> None:
    fields = {
        "schema": "1",
        "kind": "aiperf-chaos-images",
        "source_sha": case.sha,
        "run_id": RUN_ID,
        "wheel": WHEEL_NAME,
        "platform": "linux/amd64",
    }
    fields.update(overrides)
    (case.bundle / "receipt.txt").write_text(
        "".join(f"{key}={value}\n" for key, value in fields.items())
    )


def _write_sums(case: BundleCase) -> None:
    names = sorted(
        p.name
        for p in case.bundle.iterdir()
        if p.is_file() and not p.is_symlink() and p.name != "SHA256SUMS"
    )
    (case.bundle / "SHA256SUMS").write_text(
        "".join(
            f"{hashlib.sha256((case.bundle / n).read_bytes()).hexdigest()}  {n}\n"
            for n in names
        )
    )


def _build_case(tmp_path: Path, consumer: dict) -> BundleCase:
    root = tmp_path
    workspace = root / "workspace"
    bundle = root / "bundle"
    bin_dir = root / "bin"
    script_dir = root / "script"
    for directory in (workspace, bundle, bin_dir, script_dir):
        directory.mkdir()
    # The checkout mirrors the repository: run steps default to its native tree.
    (workspace / NATIVE_DIR).mkdir()
    _git(workspace, "init", "-q")
    _git(workspace, "commit", "-q", "--allow-empty", "-m", "base")
    sha = _git(workspace, "rev-parse", "HEAD")
    # The fake docker and the verifier script live outside the bundle
    # directory: nothing from the bundle is ever on PATH or executed.
    docker = bin_dir / "docker"
    docker.write_text(FAKE_DOCKER)
    docker.chmod(0o755)
    script = script_dir / "verify.sh"
    script.write_text(_step(consumer, "Verify and load image bundle")["run"])
    log = root / "docker.log"
    stdin = root / "docker.stdin"
    env = {
        "PATH": f"{bin_dir}:/usr/local/bin:/usr/bin:/bin",
        "HOME": str(root),
        "BUNDLE_DIR": str(bundle),
        "EXPECTED_SHA": sha,
        "EXPECTED_RUN_ID": RUN_ID,
        "GITHUB_WORKSPACE": str(workspace),
        "FAKE_DOCKER_LOG": str(log),
        "FAKE_DOCKER_STDIN": str(stdin),
        **_GIT_ENV,
    }
    case = BundleCase(root, workspace, bundle, script, log, stdin, sha, env)
    (bundle / "aiperf-local.tar.gz").write_bytes(gzip.compress(IMAGE_PAYLOADS[0]))
    (bundle / "aiperf-mock-server.tar.gz").write_bytes(gzip.compress(IMAGE_PAYLOADS[1]))
    (bundle / WHEEL_NAME).write_bytes(b"wheel-bytes")
    _write_receipt(case)
    _write_sums(case)
    return case


def _run_verifier(case: BundleCase) -> subprocess.CompletedProcess[str]:
    # Same invocation GitHub uses for `shell: bash`, from the trusted checkout.
    return subprocess.run(
        [
            shutil.which("bash") or "bash",
            "--noprofile",
            "--norc",
            "-eo",
            "pipefail",
            str(case.script),
        ],
        cwd=case.workspace / NATIVE_DIR,
        env=case.env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _assert_refused_before_docker(
    case: BundleCase, result: subprocess.CompletedProcess[str], message: str
) -> None:
    assert result.returncode != 0
    assert message in result.stdout + result.stderr, result.stderr
    assert not case.log.exists(), "docker was invoked before the bundle was accepted"
    assert not case.stdin.exists()
    assert not (case.workspace / NATIVE_DIR / "wheel-raw").exists()


def _mutate_tarball(case: BundleCase) -> None:
    (case.bundle / "aiperf-local.tar.gz").write_bytes(gzip.compress(b"tampered"))


def _add_extra_file(case: BundleCase) -> None:
    (case.bundle / "extra.txt").write_text("surprise")
    _write_sums(case)


def _add_second_wheel(case: BundleCase) -> None:
    (case.bundle / "aiperf-0.14.1-py3-none-manylinux_2_28_x86_64.whl").write_bytes(
        b"w2"
    )
    _write_sums(case)


def _add_symlink(case: BundleCase) -> None:
    target = case.root / "outside.txt"
    target.write_text("outside")
    (case.bundle / "extra.txt").symlink_to(target)
    _write_sums(case)


def _add_subdirectory(case: BundleCase) -> None:
    (case.bundle / "nested").mkdir()
    (case.bundle / "nested" / "file").write_text("x")
    _write_sums(case)


def _duplicate_receipt_key(case: BundleCase) -> None:
    receipt = case.bundle / "receipt.txt"
    receipt.write_text(receipt.read_text() + "run_id=" + RUN_ID + "\n")
    _write_sums(case)


def _unknown_receipt_key(case: BundleCase) -> None:
    receipt = case.bundle / "receipt.txt"
    receipt.write_text(receipt.read_text() + "extra=1\n")
    _write_sums(case)


def _receipt_other_sha(case: BundleCase) -> None:
    _write_receipt(case, source_sha="a" * 40)
    _write_sums(case)


def _receipt_other_run(case: BundleCase) -> None:
    _write_receipt(case, run_id="999")
    _write_sums(case)


def _receipt_other_wheel(case: BundleCase) -> None:
    _write_receipt(case, wheel="aiperf-9.9.9-py3-none-manylinux_2_28_x86_64.whl")
    _write_sums(case)


def _drop_a_sums_line(case: BundleCase) -> None:
    sums = case.bundle / "SHA256SUMS"
    sums.write_text("".join(sums.read_text().splitlines(keepends=True)[:-1]))


def _wrong_expected_sha(case: BundleCase) -> None:
    case.env["EXPECTED_SHA"] = "f" * 40


def _wrong_expected_run(case: BundleCase) -> None:
    case.env["EXPECTED_RUN_ID"] = "999"


def _checkout_moved_on(case: BundleCase) -> None:
    # The bundle and EXPECTED_SHA still name the old commit; HEAD is a new one.
    _git(case.workspace, "commit", "-q", "--allow-empty", "-m", "moved")


REFUSALS: list[tuple[str, Callable[[BundleCase], None], str]] = [
    ("tampered-payload", _mutate_tarball, "FAILED"),
    ("extra-file", _add_extra_file, "unexpected file set"),
    ("second-wheel", _add_second_wheel, "expected exactly one wheel"),
    ("symlink", _add_symlink, "non-regular entry present"),
    ("subdirectory", _add_subdirectory, "non-regular entry present"),
    ("duplicate-receipt-key", _duplicate_receipt_key, "duplicate receipt key"),
    ("unknown-receipt-key", _unknown_receipt_key, "unexpected receipt key"),
    ("receipt-other-source", _receipt_other_sha, "was built from"),
    ("receipt-other-run", _receipt_other_run, "receipt run id is not this run"),
    ("receipt-other-wheel", _receipt_other_wheel, "receipt wheel does not match"),
    ("sums-missing-a-file", _drop_a_sums_line, "does not list exactly"),
    ("wrong-expected-sha", _wrong_expected_sha, "is not github.sha"),
    ("wrong-expected-run", _wrong_expected_run, "receipt run id is not this run"),
    ("checkout-moved-on", _checkout_moved_on, "is not github.sha"),
]


@_linux_bash
def test_valid_same_run_bundle_loads_both_images_and_copies_the_wheel(
    tmp_path: Path, consumer: dict
) -> None:
    case = _build_case(tmp_path, consumer)
    result = _run_verifier(case)
    assert result.returncode == 0, result.stderr
    calls = case.log.read_text().splitlines()
    assert calls == [
        "load",
        "load",
        "image inspect aiperf:local",
        "image inspect aiperf-mock-server:latest",
    ]
    # Each archive is decompressed and streamed to `docker load`, in order.
    assert case.stdin.read_bytes() == b"".join(IMAGE_PAYLOADS)
    copied = case.workspace / NATIVE_DIR / "wheel-raw"
    assert [p.name for p in copied.iterdir()] == [WHEEL_NAME]
    assert (copied / WHEEL_NAME).read_bytes() == b"wheel-bytes"
    assert (copied / WHEEL_NAME).stat().st_mode & 0o777 == 0o644
    # The loaded archives are deleted to free the runner; the wheel, receipt
    # and checksum list stay, and nothing new is written into the bundle.
    assert sorted(p.name for p in case.bundle.iterdir()) == sorted(
        ["SHA256SUMS", "receipt.txt", WHEEL_NAME]
    )


@_linux_bash
@pytest.mark.parametrize(
    ("mutate", "message"),
    [pytest.param(m, msg, id=name) for name, m, msg in REFUSALS],
)
def test_invalid_bundle_is_refused_before_any_docker_call(
    tmp_path: Path,
    consumer: dict,
    mutate: Callable[[BundleCase], None],
    message: str,
) -> None:
    case = _build_case(tmp_path, consumer)
    mutate(case)
    result = _run_verifier(case)
    _assert_refused_before_docker(case, result, message)
