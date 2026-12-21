# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact compiled-suite selection without invoking Cargo."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools import cargo_test_suites as suites
from tools.repo_layout import REPO_ROOT as REPOSITORY_ROOT


def test_built_libtest_uses_exact_manifest_and_test_profile(tmp_path: Path) -> None:
    executable = tmp_path / "engine-tests"
    executable.touch()
    manifest = tmp_path / "engine" / "Cargo.toml"
    artifact = {
        "reason": "compiler-artifact",
        "manifest_path": str(manifest),
        "target": {"kind": ["lib"]},
        "profile": {"test": True},
        "executable": str(executable),
    }
    messages = tmp_path / "build.jsonl"
    messages.write_text(
        "\n".join(
            json.dumps(item)
            for item in [
                dict(artifact, manifest_path=str(tmp_path / "other" / "Cargo.toml")),
                dict(artifact, profile={"test": False}),
                dict(artifact, target={"kind": ["example"]}),
                artifact,
                {"reason": "build-finished", "success": True},
            ]
        )
    )
    assert suites.built_libtest(messages, manifest) == str(executable)


@pytest.mark.parametrize(
    "case", ["empty", "ambiguous", "failed", "incomplete", "missing"]
)
def test_built_libtest_refuses_unusable_builds(tmp_path: Path, case: str) -> None:
    executable = tmp_path / "engine-tests"
    executable.touch()
    manifest = tmp_path / "Cargo.toml"
    artifact = {
        "reason": "compiler-artifact",
        "manifest_path": str(manifest),
        "target": {"kind": ["lib"]},
        "profile": {"test": True},
        "executable": str(executable),
    }
    records = [] if case == "empty" else [artifact]
    if case == "ambiguous":
        records.append(dict(artifact, executable=str(tmp_path / "other-tests")))
    if case == "missing":
        executable.unlink()
    if case != "incomplete":
        records.append({"reason": "build-finished", "success": case != "failed"})
    messages = tmp_path / "build.jsonl"
    messages.write_text("\n".join(json.dumps(item) for item in records))
    with pytest.raises(ValueError):
        suites.built_libtest(messages, manifest)


def test_direct_libtest_executes_nonempty_exact_selection(tmp_path: Path) -> None:
    """A real child rejects Cargo separators, omitted ignored flags and broad runs."""
    executable = tmp_path / "libtest.py"
    executable.write_text(
        "import sys\n"
        "args = sys.argv[1:]\n"
        "if args == ['--list', '--include-ignored']:\n"
        "    print('suite::one: test\\nsuite::ignored: test\\nforeign::case: test')\n"
        "else:\n"
        "    assert args == ['--exact', '--include-ignored', 'suite::one', "
        "'suite::ignored', '--test-threads=1'], args\n"
    )
    suites.run_suites(
        [sys.executable, str(executable)],
        ["suite"],
        harness_args=["--test-threads=1"],
        direct_libtest=True,
    )


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="The macOS recipe fixture requires POSIX executable scripts.",
)
@pytest.mark.parametrize("build_status", [0, 17])
def test_macos_step_reuses_built_tests_and_preserves_build_failure(
    tmp_path: Path,
    build_status: int,
) -> None:
    import yaml

    marker = tmp_path / "executed"
    binary = tmp_path / "engine-tests"
    binary.write_text(
        f"#!{sys.executable}\nimport sys\nfrom pathlib import Path\n"
        "if sys.argv[1:] == ['--list', '--include-ignored']:\n"
        "    print('content_server::server::tests::case: test')\n"
        "else:\n"
        "    assert sys.argv[1:] == ['--exact', '--include-ignored', "
        "'content_server::server::tests::case', '--test-threads=1']\n"
        f"    Path({str(marker)!r}).touch()\n"
    )
    binary.chmod(0o755)
    cargo = tmp_path / "cargo"
    artifact = {
        "reason": "compiler-artifact",
        "manifest_path": str(suites.REPO_ROOT / "crates/engine/Cargo.toml"),
        "target": {"kind": ["lib"]},
        "profile": {"test": True},
        "executable": str(binary),
    }
    cargo.write_text(
        f"#!{sys.executable}\nimport json, sys\n"
        "assert sys.argv[1:] == ['build', '--workspace', '--all-targets', "
        "'--all-features', '--locked', '--keep-going', "
        "'--message-format=json-render-diagnostics'], sys.argv\n"
        f"print(json.dumps({artifact!r}))\n"
        f"print(json.dumps({dict(reason='build-finished', success=build_status == 0)!r}))\n"
        f"raise SystemExit({build_status})\n"
    )
    cargo.chmod(0o755)
    workflow = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/rust-ci.yml").read_text()
    )
    step = next(
        step
        for step in workflow["jobs"]["build-macos"]["steps"]
        if step.get("id") == "build-workspace"
    )
    environment = os.environ.copy()
    environment.pop(suites.LEASE_OWNER_ENV, None)
    environment.update(
        PATH=os.pathsep.join(
            [str(tmp_path), str(Path(sys.executable).parent), environment["PATH"]]
        ),
        RUNNER_TEMP=str(tmp_path),
        RUSTFLAGS="-D warnings --cfg tokio_unstable",
    )
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", step["run"]],
        cwd=suites.REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode == build_status, result.stdout + result.stderr
    assert marker.exists() == (build_status == 0)


def test_selection_is_anchored_dynamic_and_deduplicated() -> None:
    listing = (
        "loader_parity::original: test\n"
        "agentx_loader_parity::foreign: test\n"
        "loader_parity::new_member: test\n"
        "loader_parity::nested::case: test\n"
        "loader_parity::benchmark: benchmark\n"
    )
    assert suites.select_tests(
        listing, ["loader_parity", "loader_parity::original"]
    ) == [
        "loader_parity::original",
        "loader_parity::new_member",
        "loader_parity::nested::case",
    ]


def test_runner_logs_each_selected_suite(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def run(command, **kwargs):
        return subprocess.CompletedProcess(
            command, 0, "first::one: test\nfirst::two: test\nsecond::one: test\n"
        )

    monkeypatch.setattr(suites.subprocess, "run", run)
    suites.run_suites(["cargo", "test"], ["first", "second"])
    assert capsys.readouterr().out.splitlines() == [
        "first: selected 2 exact tests",
        "second: selected 1 exact tests",
    ]


def test_each_selector_requires_a_compiled_member() -> None:
    with pytest.raises(ValueError, match="missing: no compiled tests"):
        suites.select_tests("valid::case: test\n", ["valid", "missing"])


def test_missing_compiled_suite_is_runtime_failure_not_usage_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        suites.sys, "argv", ["runner", "--suite", "missing", "--", "cargo", "test"]
    )

    calls: list[list[str]] = []

    def run(command: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "other::case: test\n")

    monkeypatch.setattr(suites.subprocess, "run", run)
    assert suites.main() == 1
    assert capsys.readouterr().err == "missing: no compiled tests in the test listing\n"
    assert calls == [["cargo", "test", "--", "--list", "--include-ignored"]]


def test_runner_lists_then_executes_exact_members_including_ignored(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[list[str]] = []
    environment = {"REGENERATE": "1"}

    def run(command: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        assert kwargs["env"] is environment
        assert kwargs["check"] is True
        return subprocess.CompletedProcess(command, 0, "suite::case: test\n")

    monkeypatch.setattr(suites.subprocess, "run", run)
    suites.run_suites(["cargo", "test"], ["suite"], environment, ["--test-threads=1"])
    assert capsys.readouterr().out == "suite: selected 1 exact tests\n"
    assert calls == [
        ["cargo", "test", "--", "--list", "--include-ignored"],
        [
            "cargo",
            "test",
            "--",
            "--exact",
            "--include-ignored",
            "suite::case",
            "--test-threads=1",
        ],
    ]


def test_skip_ignored_lists_both_sets_and_runs_only_runnable_members(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []
    listings = {
        "--list": "suite::case: test\nsuite::slow: test\nother::case: test\n",
        "--ignored": "suite::slow: test\n",
    }

    def run(command: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, listings.get(command[-1], ""))

    monkeypatch.setattr(suites.subprocess, "run", run)
    suites.run_suites(["cargo", "test"], ["suite"], include_ignored=False)
    assert calls == [
        ["cargo", "test", "--", "--list", "--ignored"],
        ["cargo", "test", "--", "--list"],
        ["cargo", "test", "--", "--exact", "suite::case"],
    ]


def test_skip_ignored_selector_with_only_ignored_members_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def run(command: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        listing = "slow::only: test\nfast::case: test\n"
        if command[-1] == "--ignored":
            listing = "slow::only: test\n"
        return subprocess.CompletedProcess(command, 0, listing)

    monkeypatch.setattr(suites.subprocess, "run", run)
    with pytest.raises(ValueError, match="slow: no compiled tests"):
        suites.run_suites(["cargo", "test"], ["fast", "slow"], include_ignored=False)


def test_main_passes_skip_ignored_to_the_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(suites, "arm_lease_lifetime", lambda *args, **kwargs: None)
    seen: list[bool] = []
    monkeypatch.setattr(
        suites,
        "run_suites",
        lambda *args, **kwargs: seen.append(kwargs["include_ignored"]),
    )
    for argv in (
        ["runner", "--suite", "s", "--", "cargo", "test"],
        ["runner", "--skip-ignored", "--suite", "s", "--", "cargo", "test"],
    ):
        monkeypatch.setattr(suites.sys, "argv", argv)
        assert suites.main() == 0
    assert seen == [True, False]


def test_main_declares_this_process_as_the_harness_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The spawned harness must bind its lease to this driver, not to a guess.

    This driver is the harness's parent, so it is the process whose exit the
    harness's parent-death signal must follow. Declaring its own pid is what
    lets the harness refuse when this driver died before the harness armed and
    a subreaper took its place.
    """
    monkeypatch.setattr(suites, "arm_lease_lifetime", lambda *args, **kwargs: None)
    environments: list[dict[str, str]] = []

    def run(command: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        environments.append(kwargs["env"])
        return subprocess.CompletedProcess(command, 0, "suite::case: test\n")

    monkeypatch.setattr(suites.subprocess, "run", run)
    monkeypatch.setattr(
        suites.sys, "argv", ["runner", "--suite", "suite", "--", "cargo", "test"]
    )
    assert suites.main() == 0
    assert len(environments) == 2, "both the listing and the run spawn the harness"
    assert all(
        environment[suites.LEASE_OWNER_ENV] == str(os.getpid())
        for environment in environments
    )
    assert suites.LEASE_OWNER_ENV not in os.environ, "never mutate this process's env"


def test_usage_errors_do_not_arm_the_lease_lifetime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--help` and usage errors must print before any signal is armed."""
    armed: list[int] = []
    monkeypatch.setattr(
        suites, "arm_lease_lifetime", lambda *args, **kwargs: armed.append(1)
    )
    for argv in (["runner", "--help"], ["runner", "--suite", "suite"]):
        monkeypatch.setattr(suites.sys, "argv", argv)
        with pytest.raises(SystemExit):
            suites.main()
    assert armed == []


def test_main_arms_the_lease_lifetime_before_spawning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The driver is armed before it spawns anything that takes a lease."""
    order: list[str] = []
    monkeypatch.setattr(
        suites, "arm_lease_lifetime", lambda *args, **kwargs: order.append("arm")
    )

    def run(command: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        order.append("run")
        return subprocess.CompletedProcess(command, 0, "suite::case: test\n")

    monkeypatch.setattr(suites.subprocess, "run", run)
    monkeypatch.setattr(
        suites.sys, "argv", ["runner", "--suite", "suite", "--", "cargo", "test"]
    )
    assert suites.main() == 0
    assert order[0] == "arm"
    assert set(order) == {"arm", "run"}
