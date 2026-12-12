# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dataset-manager loss must finish teardown before the event loop shuts down."""

import os
from pathlib import Path

import pytest

from aiperf.common.constants import IS_WINDOWS
from tests.harness.utils import AIPerfCLI

_FAIL_DATASET_CONFIGURE = """
import importlib.abc, importlib.util, sys


class _PatchAfterLoad(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != "aiperf.dataset.dataset_manager":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        original_exec = spec.loader.exec_module

        def exec_module(module):
            original_exec(module)

            async def fail(self):
                import asyncio, os, signal
                from aiperf.common.messages import BaseServiceErrorMessage
                from aiperf.common.models import ErrorDetails

                if os.environ["AIPERF_TEST_DATASET_FAILURE"] == "exit":
                    os._exit(71)
                if os.environ["AIPERF_TEST_DATASET_FAILURE"] == "signal":
                    os.kill(os.getppid(), signal.SIGINT)
                    await asyncio.Event().wait()
                await self.publish(BaseServiceErrorMessage(
                    service_id=self.service_id,
                    error=ErrorDetails(message="Injected dataset preflight failure"),
                ))
                await asyncio.Event().wait()

            module.DatasetManager._configure_dataset = fail

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _PatchAfterLoad())
"""


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        "exit",
        "report",
        pytest.param(
            "signal",
            marks=pytest.mark.skipif(IS_WINDOWS, reason="Requires POSIX SIGINT"),
        ),
    ],
)
async def test_dataset_configure_abort_exits_without_hanging(
    cli: AIPerfCLI,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    hook = tmp_path / "hook"
    hook.mkdir()
    (hook / "sitecustomize.py").write_text(_FAIL_DATASET_CONFIGURE)
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(filter(None, [str(hook), os.environ.get("PYTHONPATH")])),
    )
    monkeypatch.setenv("AIPERF_TEST_DATASET_FAILURE", failure)
    monkeypatch.setenv("AIPERF_DATASET_MMAP_CACHE_ENABLED", "false")
    if failure != "signal":
        monkeypatch.setenv("AIPERF_SERVICE_HEARTBEAT_INTERVAL", "1")
        monkeypatch.setenv("AIPERF_SERVICE_HEARTBEAT_MISSED_THRESHOLD", "1")
        monkeypatch.setenv("AIPERF_SERVICE_HEARTBEAT_STALE_CONFIRMATION_TICKS", "1")

    result = await cli.run(
        """
        aiperf profile
            --model test-model
            --tokenizer builtin
            --url http://127.0.0.1:1
            --wait-for-model-timeout 0
            --request-count 1
            --workers-max 1
            --no-server-metrics
            --no-gpu-telemetry
            --ui none
        """,
        timeout=60.0,
        assert_success=False,
    )
    output = result.stdout + result.stderr
    assert result.exit_code == (0 if failure == "signal" else 1), output[-3000:]
    assert "AIPerf System is CONFIGURING" in output
    assert "AIPerf System is CONFIGURED" not in output
    assert "AIPerf System is PROFILING" not in output
    assert "dataset_manager" in output
    if failure == "report":
        assert "Injected dataset preflight failure" in output
    if failure == "signal":
        assert "Graceful shutdown requested" in output
        assert "Service failed during start-up" not in output
        assert "SystemController (id=system_controller): CancelledError" not in output
