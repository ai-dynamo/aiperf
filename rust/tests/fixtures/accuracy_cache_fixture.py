# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local-source accuracy worker for cross-process prepared-cache acceptance."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from aiperf.rust_shims import accuracy_worker as worker


class FixtureBenchmark:
    def __init__(self, run: Any) -> None:
        self.run = run

    async def load_problems(self, **_options: Any) -> list[Any]:
        source = Path(os.environ["AIPERF_ACCURACY_FIXTURE_PATH"])
        return [
            SimpleNamespace(
                task="fixture",
                prompt=row["prompt"],
                raw_messages=[{"role": "user", "content": row["prompt"]}],
                metadata={"generation_size": 2},
                ground_truth=row["answer"],
            )
            for row in json.loads(source.read_text())
        ]


class FixtureGrade:
    def __init__(self, response: str, expected: str) -> None:
        self.response = response
        self.expected = expected

    def model_dump(self) -> dict[str, Any]:
        correct = self.response.strip() == self.expected
        return {
            "correct": correct,
            "unparsed": False,
            "confidence": float(correct),
            "reasoning": "fixture grade",
            "extracted_answer": self.response.strip(),
        }


class FixtureGrader:
    def __init__(self, run: Any) -> None:
        self.run = run

    @staticmethod
    def check_available() -> None:
        pass

    async def grade(self, response: str, expected: str) -> FixtureGrade:
        return FixtureGrade(response, expected)


def load_dataset(*_args: Any, **_kwargs: Any) -> None:
    raise AssertionError("fixture benchmark must not use a separate dataset loader")


worker._REGISTRATIONS["fixture-cache"] = worker._Registration(
    benchmark_class="accuracy_cache_fixture:FixtureBenchmark",
    grader_class="accuracy_cache_fixture:FixtureGrader",
    dataset_repository="local/accuracy-cache-fixture",
    dataset_revision="a" * 64,
    evaluation_splits=("test",),
)
worker._verify_locked_environment = lambda: None
worker._dependency_lock_digest = lambda: "b" * 64

if __name__ == "__main__":
    raise SystemExit(worker.serve())
