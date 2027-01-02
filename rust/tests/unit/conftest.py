# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Shared fixtures for testing AIPerf services.

This file contains fixtures that are automatically discovered by pytest
and made available to test functions in the same directory and subdirectories.
"""

import asyncio
import os
import time
import uuid
from pathlib import Path

import pytest

from tests.harness.optional_deps import collect_ignore_for_unavailable_deps
from tests.harness.time_traveler import TimeTraveler
from tests.unit.runtime_views import (
    TestAccuracy as _TestAccuracy,
)
from tests.unit.runtime_views import (
    TestArtifacts as _TestArtifacts,
)
from tests.unit.runtime_views import (
    TestBenchmarkRun as _TestBenchmarkRun,
)
from tests.unit.runtime_views import (
    TestEndpoint as _TestEndpoint,
)
from tests.unit.runtime_views import (
    TestMLflow as _TestMLflow,
)
from tests.unit.runtime_views import (
    TestRuntimeConfig as _TestRuntimeConfig,
)

# Skip (at collection time) any unit-test module whose top-level imports need a
# native dependency with no Windows-on-ARM build (pyarrow, datasets,
# soundfile/libsndfile, trustme->cryptography). Without this, collection itself
# crashes on win-arm before any test runs. The set is discovered by statically
# scanning each module's top-level imports (see optional_deps.py) -- new tests
# self-gate with no edits here. Empty on every platform where the deps exist.
collect_ignore: list[str] = collect_ignore_for_unavailable_deps(Path(__file__).parent)

# Shared test constants for request/response records
DEFAULT_START_TIME_NS = 1_000_000
DEFAULT_FIRST_RESPONSE_NS = 1_050_000
DEFAULT_LAST_RESPONSE_NS = 1_100_000
DEFAULT_INPUT_TOKENS = 5
DEFAULT_OUTPUT_TOKENS = 2

_REAL_SLEEP = asyncio.sleep

# Pristine stdlib clock functions, captured at import time before any test can
# patch them. Used by the leaked-clock-patch guard below.
_PRISTINE_CLOCK: dict[str, object] = {
    name: getattr(time, name)
    for name in (
        "time",
        "time_ns",
        "monotonic",
        "monotonic_ns",
        "perf_counter",
        "perf_counter_ns",
    )
}


@pytest.hookimpl(wrapper=True, trylast=True)
def pytest_runtest_teardown(item, nextitem):
    """Fail the test that leaks a patch of a stdlib ``time.*`` clock function.

    A leaked global clock patch is close to undebuggable without this guard:
    ``asyncio.BaseEventLoop.time()`` calls ``time.monotonic()``, so once that
    slot is left pointing at a stale fake, every event loop created afterwards
    runs on a frozen clock, its timers never fire, and some unrelated test far
    down the run hangs in ``epoll.poll()`` with nothing naming the culprit.

    That is not hypothetical. ``TimeTraveler.start_traveling`` patches the
    stdlib slots globally, so a *fixture* that also patches the same slot --
    e.g. ``monkeypatch.setattr(some_module.time, "monotonic", ...)``, which
    reaches the stdlib module rather than a module-local binding -- unwinds
    against TimeTraveler's independent save/restore stack out of order:
    ``monkeypatch`` is created early (as a dependency of the autouse
    ``no_sleep``) so it undoes *after* TimeTraveler has already restored the
    real function, re-installing a dead TimeTraveler bound method for the rest
    of the process.

    Patch a module-local binding instead: have the source do
    ``from time import monotonic`` and patch ``some_module.monotonic``.

    This is a teardown hookwrapper rather than an autouse fixture on purpose --
    it must observe the slot after *all* fixture finalization, including
    ``monkeypatch``, and no fixture can reliably order itself outside a builtin
    that other autouse fixtures depend on.

    The guard restores the pristine functions as well as failing, so one
    offending test cannot cascade into the rest of the run.
    """
    result = yield
    leaked = {
        name: getattr(time, name)
        for name, real in _PRISTINE_CLOCK.items()
        if getattr(time, name) is not real
    }
    if leaked:
        for name, real in _PRISTINE_CLOCK.items():
            setattr(time, name, real)
        raise RuntimeError(
            f"{item.nodeid} leaked a patch of stdlib time functions: "
            + ", ".join(f"time.{n} is {v!r}" for n, v in leaked.items())
            + ". Patch a module-local binding (from time import monotonic ->"
            " patch <module>.monotonic) instead of the stdlib time module."
        )
    return result


@pytest.fixture(scope="session", autouse=True)
def _hf_offline_mode():
    """Prevent accidental Hugging Face downloads during unit tests."""
    keys = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    prev = {k: os.environ.get(k) for k in keys}
    for k in keys:
        os.environ[k] = "1"
    yield
    for k, v in prev.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch, request):
    """Patch asyncio.sleep to do nothing, unless test uses time_traveler fixture.

    Tests using time_traveler need looptime to handle asyncio.sleep for virtual
    time advancement, so we skip patching.
    """
    # Check if the test uses the time_traveler fixture (which needs looptime)
    uses_time_traveler = "time_traveler" in request.fixturenames
    if not uses_time_traveler:
        monkeypatch.setattr("asyncio.sleep", lambda delay: _REAL_SLEEP(0))
    yield


@pytest.fixture
async def enable_looptime(request):
    """Enable looptime (virtual time).

    This fixture enables looptime on the event loop, making asyncio.sleep/wait_for
    run instantly in virtual time.

    Note: When @pytest.mark.looptime is used, the looptime plugin already enables
    looptime via its context manager. This fixture detects that and becomes a no-op
    to avoid the "already enabled" error.
    """
    # Check if @pytest.mark.looptime is used - if so, looptime plugin handles enabling
    looptime_marker = request.node.get_closest_marker("looptime")
    if looptime_marker is not None:
        # Looptime is already enabled by the plugin's context manager
        yield
        return

    # No marker - try to enable programmatically (fallback for tests without marker)
    try:
        loop = asyncio.get_running_loop()
        # Check if loop is looptime-patched and enable it if not already enabled
        if hasattr(loop, "looptime_on") and not loop.looptime_on:
            # Use the name-mangled private attribute to enable looptime
            # This is the internal flag that looptime checks to decide if it's enabled
            loop._LoopTimeEventLoop__enabled = True
    except RuntimeError:
        # No running loop yet - that's okay, looptime will be enabled when loop starts
        pass

    yield


@pytest.fixture
async def time_traveler(enable_looptime):
    """
    TimeTraveler fixture for virtual time testing.

    Provides:
    - Virtual time tracking (time.time(), time.perf_counter(), etc. return virtual time)
    - Timing assertion utilities (sleeps_for, sleeps_at_least, etc.)
    - Works with looptime

    Usage:
        async def test_timing(time_traveler):
            start = time_traveler.time()
            await asyncio.sleep(10.0)  # Instant in real time!
            elapsed = time_traveler.time() - start
            assert elapsed >= 10.0

        async def test_with_assertion(time_traveler):
            async with time_traveler.sleeps_for(5.0):
                await asyncio.sleep(5.0)
    """
    traveler = TimeTraveler()
    traveler.start_traveling()
    yield traveler
    traveler.stop_traveling()


def make_benchmark_run(
    *,
    model_names: list[str] | None = None,
    endpoint_type: str = "completions",
    streaming: bool = False,
    accuracy: dict | None = None,
    extra: dict | None = None,
):
    """Build the narrow resolved-run view Python extensions consume.

    Rust owns Config-v2 parsing and validation. Tests exercise Python
    extensions with explicit runtime facts, not a second Config-v2 authoring
    path.
    """
    values = extra or {}
    artifact_dir = Path(values.get("artifact_dir", "/tmp/aiperf-test-artifacts"))
    return _TestBenchmarkRun(
        benchmark_id=uuid.uuid4().hex,
        cfg=_TestRuntimeConfig(
            model_names=list(model_names or ["test-model"]),
            endpoint=_TestEndpoint(
                type=str(endpoint_type),
                urls=["http://localhost:8000/v1"],
                streaming=streaming,
            ),
            accuracy=_TestAccuracy(**dict(accuracy or {})),
            artifacts=_TestArtifacts(dir=artifact_dir),
            mlflow=_TestMLflow(**dict(values.get("mlflow") or {})),
        ),
        artifact_dir=artifact_dir,
    )


@pytest.fixture
def benchmark_run():
    """Build a minimal native ``BenchmarkRun`` for Python tests."""
    return make_benchmark_run()
