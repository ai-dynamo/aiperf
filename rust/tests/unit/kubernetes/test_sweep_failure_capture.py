# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sweep failure diagnostics preserve both parent incarnations before cleanup."""

import os
import stat
from types import SimpleNamespace

import pytest

from tests.kubernetes.test_sweeps import _capture_sweep_failure


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [False, True])
async def test_scoped_parent_capture_records_every_outcome(tmp_path, failed):
    calls = []

    async def run(*args, **kwargs):
        calls.append((args, kwargs))
        assert args[:3] == (
            "logs",
            "-l",
            "jobset.sigs.k8s.io/jobset-name=aiperf-owned-sweep",
        )
        assert kwargs == {"namespace": "owned-namespace", "check": False, "timeout": 20}
        assert "--tail=200" in args and "--max-log-requests=2" in args
        if failed:
            raise RuntimeError("do not echo private transport details")
        return SimpleNamespace(returncode=0, stdout="owned parent log", stderr="")

    destination = tmp_path / "private-diagnostics"
    await _capture_sweep_failure(
        SimpleNamespace(run=run), "owned-sweep", "owned-namespace", destination
    )
    assert len(calls) == 2
    assert sum("--previous" in args for args, _ in calls) == 1
    assert destination.is_dir()
    # Windows ignores mkdir's POSIX mode (directories report 0o777 and access
    # is governed by inherited ACLs), so only POSIX can prove owner-only access.
    if os.name == "posix":
        assert stat.S_IMODE(destination.stat().st_mode) == 0o700
    for name in ("current.log", "previous.log"):
        text = (destination / name).read_text()
        if failed:
            assert text == "capture_failed=RuntimeError\n"
        else:
            assert "exit=0" in text and "owned parent log" in text
        assert "private transport details" not in text
