# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SWE-bench Verified loader, single-turn with oracle retrieval.

The prompt is the ``text`` column of ``princeton-nlp/SWE-bench_oracle``: the
issue, the full contents of the files the reference patch edits, and the
instruction to answer with one patch for ``git apply``. This is the "oracle"
retrieval setting of the SWE-bench paper (Jimenez et al. 2024,
arXiv:2310.06770), not an agent run, so scores are not comparable with agentic
SWE-bench leaderboards.

Each ``ground_truth`` packs the SWE-bench instance fields that
``swebench.harness.test_spec.make_test_spec`` reads, as JSON, for
``SWEbenchPatchGrader``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import orjson

from aiperf.accuracy.benchmarks._datasets_compat import load_dataset
from aiperf.accuracy.models import BenchmarkProblem
from aiperf.common.environment import Environment
from aiperf.common.exceptions import ConfigurationError
from aiperf.common.mixins import AIPerfLoggerMixin

if TYPE_CHECKING:
    from aiperf.config.resolution.plan import BenchmarkRun

DATASET_NAME = "princeton-nlp/SWE-bench_Verified"
ORACLE_DATASET_NAME = "princeton-nlp/SWE-bench_oracle"
# Fields make_test_spec reads; everything else (the reference patch included)
# stays out of the payload.
INSTANCE_FIELDS: tuple[str, ...] = (
    "instance_id",
    "repo",
    "version",
    "base_commit",
    "test_patch",
    "FAIL_TO_PASS",
    "PASS_TO_PASS",
    "environment_setup_commit",
)
# Room for reasoning before the patch; with the default prompt cap (150k
# characters, at most about 50k Qwen3 tokens) this fits a 68k context window.
GENERATION_SIZE = 16384


def load_oracle_prompts(ids: Iterable[str]) -> dict[str, str]:
    """Return the SWE-bench_oracle ``text`` of each instance id."""
    wanted = set(ids)
    rows = load_dataset(
        ORACLE_DATASET_NAME,
        split="test",
        revision=Environment.ACCURACY.SWEBENCH_ORACLE_REVISION,
    )
    return {
        row["instance_id"]: row["text"] for row in rows if row["instance_id"] in wanted
    }


def instance_ground_truth(row: dict[str, Any], **extra: Any) -> str:
    """Serialize the instance fields the grader needs."""
    return orjson.dumps({**{k: row[k] for k in INSTANCE_FIELDS}, **extra}).decode()


def make_problem(
    prompt: str, ground_truth: str, task: str, instance_id: str
) -> BenchmarkProblem:
    """One single-turn problem; the chat message is the prompt verbatim."""
    return BenchmarkProblem(
        prompt=prompt,
        ground_truth=ground_truth,
        task=task,
        metadata={"instance_id": instance_id, "generation_size": GENERATION_SIZE},
        raw_messages=[{"role": "user", "content": prompt}],
    )


class SWEbenchVerifiedBenchmark(AIPerfLoggerMixin):
    """Load SWE-bench Verified instances with their oracle prompts; tasks are repos."""

    def __init__(self, run: BenchmarkRun, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.run = run

    async def load_problems(
        self, tasks: list[str] | None, n_shots: int, enable_cot: bool
    ) -> list[BenchmarkProblem]:
        """Load the instances of ``tasks`` (repos such as ``django/django``; all when empty).

        ``n_shots``/``enable_cot`` are ignored.

        Raises:
            ConfigurationError: unknown repo, or an instance without an oracle prompt.
        """
        if n_shots or enable_cot:
            self.warning(
                "swebench_verified is zero-shot without CoT; ignoring n_shots/enable_cot"
            )
        settings = Environment.ACCURACY
        rows = await asyncio.to_thread(
            load_dataset,
            DATASET_NAME,
            split="test",
            revision=settings.SWEBENCH_VERIFIED_REVISION,
        )
        repos = sorted({row["repo"] for row in rows})
        if unknown := sorted(set(tasks or ()) - set(repos)):
            raise ConfigurationError(
                f"unknown swebench_verified task(s) {unknown}; valid tasks: {repos}"
            )
        exclude = {i for i in settings.SWEBENCH_EXCLUDE if i}
        rows = [
            row
            for row in rows
            if (not tasks or row["repo"] in tasks) and row["instance_id"] not in exclude
        ]
        prompts = await asyncio.to_thread(
            load_oracle_prompts, (row["instance_id"] for row in rows)
        )
        if missing := sorted({row["instance_id"] for row in rows} - prompts.keys()):
            raise ConfigurationError(
                f"{len(missing)} swebench_verified instance(s) have no oracle prompt, "
                f"e.g. {missing[:3]}"
            )
        limit = settings.SWEBENCH_MAX_PROMPT_CHARS
        problems = [
            make_problem(
                prompts[row["instance_id"]],
                instance_ground_truth(row),
                row["repo"],
                row["instance_id"],
            )
            for row in rows
            if not limit or len(prompts[row["instance_id"]]) <= limit
        ]
        self.info(
            f"swebench_verified: kept {len(problems)} instances; dropped "
            f"{len(rows) - len(problems)} with prompts over {limit} characters"
        )
        return problems
