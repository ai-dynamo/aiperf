# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Large dataset preparation must not leave the process's GC policy changed."""

import asyncio
import gc
from collections.abc import Iterator

import pytest

from aiperf.dataset.dataset_manager import DatasetManager


@pytest.fixture(params=[True, False], ids=["gc-enabled", "gc-disabled"])
def gc_policy(request: pytest.FixtureRequest) -> Iterator[bool]:
    enabled = gc.isenabled()
    (gc.enable if request.param else gc.disable)()
    try:
        yield request.param
    finally:
        (gc.enable if enabled else gc.disable)()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "failure", "cancellation"])
async def test_dataset_preparation_restores_gc_policy(
    empty_dataset_manager: DatasetManager,
    monkeypatch: pytest.MonkeyPatch,
    gc_policy: bool,
    outcome: str,
) -> None:
    entered = asyncio.Event()
    observed: list[bool] = []

    async def prepare() -> None:
        observed.append(gc.isenabled())
        entered.set()
        if outcome == "failure":
            raise RuntimeError("dataset preflight failed")
        if outcome == "cancellation":
            await asyncio.Event().wait()

    monkeypatch.setattr(empty_dataset_manager, "_prepare_dataset", prepare)
    task = asyncio.create_task(empty_dataset_manager._configure_dataset_locked())
    try:
        await asyncio.wait_for(entered.wait(), timeout=20)
        if outcome == "cancellation":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif outcome == "failure":
            with pytest.raises(RuntimeError, match="dataset preflight failed"):
                await task
        else:
            await task
        assert observed == [False]
        assert gc.isenabled() is gc_policy
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
