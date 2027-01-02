# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Failure-time diagnostics capture for the Kubernetes CI workflows.

The chaos workflow's "Collect cluster diagnostics on failure" step runs after
the pytest session fixtures have already uninstalled the operator and deleted
the Kind cluster (``kind delete cluster --kubeconfig …`` prunes the context
from the workflow's isolated kubeconfig), so on its own that step captures
nothing but empty output or connection-refused to localhost:8080. The
fixtures therefore (a) dump diagnostics from within teardown, before the operator uninstall and cluster delete, when the session
saw failures, and (b) keep the cluster on failure only, so the workflow step
reads a live cluster and the always() teardown still protects shared runners
after green runs. These tests lock the settings resolution, the failure
tracker, and the capture's never-raise / kind-export behavior.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.kubernetes import conftest as k8s_conftest
from tests.kubernetes.conftest import K8sTestSettings, _resolve_settings
from tests.kubernetes.helpers import diagnostics as diag_mod


class _FakeConfig:
    """Pytest-config-shaped stub with no explicit CLI options set."""

    def __init__(self) -> None:
        self.option = SimpleNamespace()

    def getoption(self, name: str, default: object = None) -> object:
        return getattr(self.option, name, default)


@pytest.fixture(autouse=True)
def _clear_diag_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "K8S_TEST_KEEP_CLUSTER_ON_FAILURE",
        "K8S_TEST_DIAGNOSTICS_DIR",
        "K8S_TEST_SKIP_CLEANUP",
        "K8S_TEST_QUICK",
    ):
        monkeypatch.delenv(var, raising=False)


def test_settings_defaults_are_inert() -> None:
    settings = _resolve_settings(_FakeConfig())

    assert settings.keep_cluster_on_failure is False
    assert settings.diagnostics_dir is None


def test_settings_env_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("K8S_TEST_KEEP_CLUSTER_ON_FAILURE", "true")
    monkeypatch.setenv("K8S_TEST_DIAGNOSTICS_DIR", "out/diag")

    settings = _resolve_settings(_FakeConfig())

    assert settings.keep_cluster_on_failure is True
    assert settings.diagnostics_dir == "out/diag"


def test_failure_tracker_records_only_failures() -> None:
    tracker = k8s_conftest._FailureTracker()

    tracker.pytest_runtest_logreport(SimpleNamespace(failed=True, nodeid="t::a"))
    tracker.pytest_runtest_logreport(SimpleNamespace(failed=False, nodeid="t::b"))

    assert tracker.failed == ["t::a"]


def test_failure_tracker_records_only_failures_and_dedupes() -> None:
    tracker = k8s_conftest._FailureTracker()

    tracker.pytest_runtest_logreport(SimpleNamespace(failed=True, nodeid="t::a"))
    tracker.pytest_runtest_logreport(SimpleNamespace(failed=False, nodeid="t::b"))
    tracker.pytest_runtest_logreport(SimpleNamespace(failed=True, nodeid="t::a"))

    assert tracker.failed == ["t::a"]


def test_record_failure_helper_appends_to_stash() -> None:
    config = SimpleNamespace(stash={k8s_conftest._FAILED_TESTS_KEY: []})

    k8s_conftest._record_failure(config, "operator-uninstall")
    k8s_conftest._record_failure(config, "operator-uninstall")

    assert k8s_conftest._session_failures(config) == ["operator-uninstall"]


def test_finalizer_failure_is_recorded_before_later_finalizers_run(
    tmp_path: Path,
) -> None:
    """Real pytest lifecycle: an otherwise-passing final test, a failing
    earlier package finalizer (the operator-uninstall analog), and a later
    finalizer (the cluster-teardown analog) whose keep/dump decision must
    already see the failure. Finalizer failures produce no test report, so
    only boundary recording can close this blind spot."""
    testdir = tmp_path / "lifecycle"
    testdir.mkdir()
    sentinel = tmp_path / "evidence-kept"
    (testdir / "conftest.py").write_text(
        """import os

import pytest

from tests.kubernetes.conftest import (
    _FAILED_TESTS_KEY,
    _FailureTracker,
    _record_failure,
    _session_failures,
)


def pytest_configure(config):
    tracker = _FailureTracker()
    config.stash[_FAILED_TESTS_KEY] = tracker.failed
    config.pluginmanager.register(tracker, "failure-tracker")


@pytest.fixture(scope="package")
def cluster_sentinel(request):
    yield
    # Tears down SECOND (reverse setup order): the cluster-teardown analog —
    # must already see the earlier finalizer's failure.
    if _session_failures(request.config):
        with open(os.environ["SENTINEL_PATH"], "w") as f:
            f.write("kept")


@pytest.fixture(scope="package")
def failing_operator_finalizer(request, cluster_sentinel):
    yield
    # Tears down FIRST: the operator-uninstall analog.
    try:
        raise RuntimeError("uninstall exploded")
    except RuntimeError:
        _record_failure(request.config, "operator-uninstall")
        raise
"""
    )
    (testdir / "test_lifecycle.py").write_text(
        """def test_passes(failing_operator_finalizer):
    assert True
"""
    )

    import subprocess
    import sys

    repo_root = Path(k8s_conftest.__file__).resolve().parents[2]
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-q",
            str(testdir / "test_lifecycle.py"),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=120,
        env={
            **__import__("os").environ,
            "SENTINEL_PATH": str(sentinel),
            "PYTHONPATH": str(repo_root),
        },
    )
    assert proc.returncode != 0, (
        f"the failing finalizer must fail the run.\nstdout: {proc.stdout}\nstderr: {proc.stderr}"
    )
    assert sentinel.exists(), (
        "evidence sentinel missing: the later finalizer did not see the "
        f"recorded failure.\nstdout: {proc.stdout}\nstderr: {proc.stderr}"
    )


@pytest.mark.asyncio
async def test_dump_captures_previous_logs_for_restarted_containers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The failure dump must capture `--previous` logs for restarted
    containers — app containers AND init containers: `kubectl logs` shows only
    the live instance, but the crashed incarnation is usually the one that
    explains the failure (a worker that exits 1 mid-run keeps its first
    instance's log only there), and a crash-looping
    worker bootstrap init container restarts in place under the worker job's
    OnFailure restart policy (the kube crate's operator jobset object
    build_worker_replicated_job), so it gets no per-pod-log coverage either.
    Containers with restartCount == 0 must not get a `--previous` capture
    (kubectl errors on those), whether they are app or init containers."""
    captured: list[tuple[list[str], str]] = []

    async def fake_run_capture(cmd: list[str], out_path: Path, timeout: int) -> None:
        captured.append((cmd, out_path.name))
        # Seed the two index files the dump reads back.
        if out_path.name == "_pod-index.txt":
            out_path.write_text("jobs-ns aiperf-chaos-x-workers-0-0-abcde\n")
        elif out_path.name == "_restarted-index.txt":
            out_path.write_text(
                "jobs-ns aiperf-chaos-x-workers-0-0-abcde "
                "init/bootstrap-worker-group-copy:2,init/init-copy:0,worker-group:1,\n"
            )

    monkeypatch.setattr(diag_mod, "_run_capture", fake_run_capture)

    await diag_mod.dump_cluster_diagnostics(
        context="kind-test", out_dir=tmp_path, cluster_name=None
    )

    previous = [(cmd, name) for cmd, name in captured if "--previous" in cmd]
    by_out_name = {name: cmd for cmd, name in previous}
    app_name = "logs-jobs-ns-aiperf-chaos-x-workers-0-0-abcde-worker-group-previous.txt"
    init_name = (
        "logs-jobs-ns-aiperf-chaos-x-workers-0-0-abcde-"
        "bootstrap-worker-group-copy-previous-init.txt"
    )
    assert set(by_out_name) == {app_name, init_name}, captured
    assert "-c" in by_out_name[app_name] and "worker-group" in by_out_name[app_name]
    assert (
        "-c" in by_out_name[init_name]
        and "bootstrap-worker-group-copy" in by_out_name[init_name]
    )
    # restartCount == 0 containers get no --previous capture, init or app.
    assert all("init-copy" not in cmd for cmd, _ in previous)


@pytest.mark.asyncio
async def test_dump_previous_capture_never_raises_on_failed_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed restarted-container index query must never raise: even an
    unexpected exception inside the index capture is swallowed by
    `_capture_guarded` (and recorded as a warning) so the rest of the dump —
    and the fixture teardown driving it — still completes."""
    warnings: list[str] = []

    async def fake_run_capture(cmd: list[str], out_path: Path, timeout: int) -> None:
        if out_path.name == "_restarted-index.txt":
            raise RuntimeError("index capture exploded")
        out_path.write_text("")  # every other capture yields nothing

    monkeypatch.setattr(diag_mod, "_run_capture", fake_run_capture)
    monkeypatch.setattr(
        diag_mod,
        "logger",
        SimpleNamespace(
            info=lambda *_args, **_kwargs: None,
            warning=lambda msg, *_args, **_kwargs: warnings.append(str(msg)),
        ),
    )

    out = await diag_mod.dump_cluster_diagnostics(
        context=None, out_dir=tmp_path, cluster_name=None
    )

    assert out == tmp_path
    assert any(
        "_restarted-index.txt" in w and "index capture exploded" in w for w in warnings
    ), f"the swallowed index-capture failure must be logged, got: {warnings}"


@pytest.mark.asyncio
async def test_helm_deployer_finalizer_records_failure_before_propagating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drive the ACTUAL helm_deployer fixture (not an analog): a failing
    cleanup must be recorded in the session stash before the exception
    propagates to the remaining finalizer stack."""
    failures: list[str] = []
    config = SimpleNamespace(stash={k8s_conftest._FAILED_TESTS_KEY: failures})
    request = SimpleNamespace(config=config)

    helm_deployer_mod = __import__(
        "tests.kubernetes.helpers.helm", fromlist=["HelmDeployer"]
    )
    monkeypatch.setattr(
        helm_deployer_mod.HelmDeployer,
        "cleanup_all",
        AsyncMock(side_effect=RuntimeError("cleanup exploded")),
    )

    kubectl = SimpleNamespace(run=AsyncMock(return_value=SimpleNamespace(returncode=0)))
    operator_deployer = SimpleNamespace(
        is_operator_healthy=AsyncMock(return_value=True)
    )
    # Real settings type, not a SimpleNamespace fake: the helm_deployer fixture
    # reads fields off K8sTestSettings (a hand-built fake silently goes stale when
    # a new field is read), so only the real dataclass with its defaults cannot
    # drift out of sync.
    k8s_settings = K8sTestSettings()

    gen = k8s_conftest.helm_deployer.__wrapped__(
        kubectl=kubectl,
        helm_client=SimpleNamespace(),
        project_root=Path("/nonexistent"),
        loaded_images=None,
        jobset_controller=None,
        helm_values=SimpleNamespace(),
        operator_deployer=operator_deployer,
        worker_namespace_suffix="w0",
        k8s_settings=k8s_settings,
        request=request,
    )
    await gen.__anext__()  # fixture setup
    with pytest.raises(RuntimeError, match="cleanup exploded"):
        await gen.__anext__()  # finalizer raises

    assert failures == ["helm-deployer-teardown"], (
        "the destructive finalizer must record its failure before propagating"
    )


@pytest.mark.asyncio
async def test_chaos_injector_timeout_captures_stuck_job_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A phase-wait timeout must capture the stuck job's pod logs BEFORE the
    test's own teardown deletes the CR — the session dump runs after that
    teardown and always finds nothing (a job stuck in profiling would otherwise leave no
    job-pod logs at all)."""
    from tests.kubernetes.chaos import chaos_injector as injector_mod

    captured: list[tuple[str, str, Path]] = []

    async def fake_capture(
        namespace: str, job_id: str, *, out_dir: Path, **_: object
    ) -> Path:
        captured.append((namespace, job_id, out_dir))
        return out_dir

    monkeypatch.setattr(injector_mod, "capture_job_pod_logs", fake_capture)
    kubectl = SimpleNamespace(
        run=AsyncMock(
            return_value=SimpleNamespace(
                returncode=0, stdout="Running|profiling", stderr=""
            )
        )
    )
    injector = injector_mod.ChaosInjector(
        kubectl=kubectl, diagnostics_dir=str(tmp_path)
    )

    with pytest.raises(TimeoutError, match="did not reach phase"):
        await injector.wait_for_phase("ns", "chaos-x", ("Completed",), timeout=0.05)

    assert captured == [("ns", "chaos-x", tmp_path / "stuck-jobs" / "ns-chaos-x")], (
        f"the timeout path must capture before raising, got: {captured}"
    )


@pytest.mark.asyncio
async def test_chaos_injector_capture_never_masks_the_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A capture failure is logged and swallowed; the TimeoutError stands."""
    from tests.kubernetes.chaos import chaos_injector as injector_mod

    async def exploding_capture(*_: object, **__: object) -> Path:
        raise RuntimeError("capture exploded")

    monkeypatch.setattr(injector_mod, "capture_job_pod_logs", exploding_capture)
    kubectl = SimpleNamespace(
        run=AsyncMock(
            return_value=SimpleNamespace(
                returncode=0, stdout="Running|profiling", stderr=""
            )
        )
    )
    injector = injector_mod.ChaosInjector(
        kubectl=kubectl, diagnostics_dir=str(tmp_path)
    )

    with pytest.raises(TimeoutError, match="did not reach phase"):
        await injector.wait_for_phase("ns", "chaos-x", ("Completed",), timeout=0.05)


@pytest.mark.asyncio
async def test_chaos_injector_without_diagnostics_dir_captures_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No diagnostics dir means no capture call at all (local/dev default)."""
    from tests.kubernetes.chaos import chaos_injector as injector_mod

    capture = AsyncMock()
    monkeypatch.setattr(injector_mod, "capture_job_pod_logs", capture)
    kubectl = SimpleNamespace(
        run=AsyncMock(
            return_value=SimpleNamespace(
                returncode=0, stdout="Running|profiling", stderr=""
            )
        )
    )
    injector = injector_mod.ChaosInjector(kubectl=kubectl)

    with pytest.raises(TimeoutError, match="did not reach phase"):
        await injector.wait_for_phase("ns", "chaos-x", ("Completed",), timeout=0.05)

    capture.assert_not_called()


@pytest.mark.asyncio
async def test_chaos_injector_terminal_bail_also_captures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A job that reached a terminal phase the test did not wait for still
    loses its pods to the caller's finally — capture before that raise too."""
    from tests.kubernetes.chaos import chaos_injector as injector_mod

    capture = AsyncMock()
    monkeypatch.setattr(injector_mod, "capture_job_pod_logs", capture)
    kubectl = SimpleNamespace(
        run=AsyncMock(
            return_value=SimpleNamespace(
                returncode=0, stdout="Failed|profiling", stderr=""
            )
        )
    )
    injector = injector_mod.ChaosInjector(
        kubectl=kubectl, diagnostics_dir=str(tmp_path)
    )

    with pytest.raises(TimeoutError, match="reached terminal phase"):
        await injector.wait_for_phase("ns", "chaos-x", ("Completed",), timeout=30.0)

    capture.assert_awaited_once()


@pytest.mark.asyncio
async def test_unified_free_helper_timeout_captures_via_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The unified lane's free helper captures on timeout through
    K8S_TEST_DIAGNOSTICS_DIR, so CI needs no call-site threading."""
    from tests.kubernetes.chaos_aiperf import conftest as unified_conftest

    capture = AsyncMock()
    monkeypatch.setattr(unified_conftest, "capture_job_pod_logs", capture)
    monkeypatch.setenv("K8S_TEST_DIAGNOSTICS_DIR", str(tmp_path))
    kubectl = SimpleNamespace(
        run=AsyncMock(
            return_value=SimpleNamespace(
                returncode=0, stdout="Running|profiling", stderr=""
            )
        )
    )

    with pytest.raises(TimeoutError, match="did not reach phase"):
        await unified_conftest.wait_for_aiperfjob_phase(
            kubectl, "ns", "chaos-x", ("Completed",), timeout=0.05
        )

    capture.assert_awaited_once()
    _, kwargs = capture.await_args
    assert kwargs["out_dir"] == tmp_path / "stuck-jobs" / "ns-chaos-x"


@pytest.mark.asyncio
async def test_unified_free_helper_without_dir_captures_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No param and no env var means no capture call (local/dev default)."""
    from tests.kubernetes.chaos_aiperf import conftest as unified_conftest

    capture = AsyncMock()
    monkeypatch.setattr(unified_conftest, "capture_job_pod_logs", capture)
    monkeypatch.delenv("K8S_TEST_DIAGNOSTICS_DIR", raising=False)
    kubectl = SimpleNamespace(
        run=AsyncMock(
            return_value=SimpleNamespace(
                returncode=0, stdout="Running|profiling", stderr=""
            )
        )
    )

    with pytest.raises(TimeoutError, match="did not reach phase"):
        await unified_conftest.wait_for_aiperfjob_phase(
            kubectl, "ns", "chaos-x", ("Completed",), timeout=0.05
        )

    capture.assert_not_called()


@pytest.mark.asyncio
async def test_unified_free_helper_capture_never_masks_the_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A capture failure is logged and swallowed; the TimeoutError stands."""
    from tests.kubernetes.chaos_aiperf import conftest as unified_conftest

    async def exploding_capture(*_: object, **__: object) -> Path:
        raise RuntimeError("capture exploded")

    monkeypatch.setattr(unified_conftest, "capture_job_pod_logs", exploding_capture)
    kubectl = SimpleNamespace(
        run=AsyncMock(
            return_value=SimpleNamespace(
                returncode=0, stdout="Running|profiling", stderr=""
            )
        )
    )

    with pytest.raises(TimeoutError, match="did not reach phase"):
        await unified_conftest.wait_for_aiperfjob_phase(
            kubectl,
            "ns",
            "chaos-x",
            ("Completed",),
            timeout=0.05,
            diagnostics_dir=str(tmp_path),
        )
