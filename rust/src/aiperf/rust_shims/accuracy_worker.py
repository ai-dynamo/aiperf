# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Long-lived stdio accuracy evaluator for the native Rust AIPerf frontend.

Rust owns inference I/O and sends completed response text here only after the
normal transport reaches a terminal state. This process owns benchmark loading,
prompt construction, hidden test material, and canonical Python/Lighteval
grading. stdin/stdout are a versioned JSONL protocol; logs use stderr only.

The benchmark and grader implementations are intentionally reused in this
process. The fixed registration table below owns benchmark classes, graders,
dataset revisions, splits, and defaults. MMLU-Pro uses the retained TIGER-Lab
benchmark loader and MMLUProGrader.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import importlib.metadata
import json
import logging
import math
import os
import platform
import re
import stat
import sys
import traceback
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, TextIO

if TYPE_CHECKING:
    from aiperf.accuracy.graders._codegen_worker_client import CodegenGradingWorker

PROTOCOL_VERSION = 1
WORKER_VERSION = "1.9.1"
_LOG = logging.getLogger("aiperf.accuracy.worker")
_PRIVATE_GRADING_REASONING = "private evaluator grader reasoning omitted"
_PRIVATE_GRADING_FAILURE = "private evaluator grading failed; details omitted"
_LOCKED_PACKAGE_VERSIONS = {
    "datasets": "5.0.0",
    "deepeval": "4.0.9",
    "latex2sympy2-extended": "1.0.6",
    "lighteval": "0.13.0",
    "sympy": "1.14.0",
    "word2number": "1.1",
}
_LCB_MAX_RELEASE = 6


@dataclass(frozen=True)
class _Registration:
    benchmark_class: str
    grader_class: str
    dataset_repository: str
    dataset_revision: str
    evaluation_splits: tuple[str, ...]
    dataset_subset: str | None = None
    default_n_shots: int = 0
    default_enable_cot: bool = False
    default_system_prompt: str | None = None


_REGISTRATIONS: dict[str, _Registration] = {
    "mmlu": _Registration(
        "aiperf.accuracy.benchmarks.mmlu:MMLUBenchmark",
        "aiperf.accuracy.graders.multiple_choice:MultipleChoiceGrader",
        "lighteval/mmlu",
        "31d46ab06e6934bb0d95f6918668716d1db6f921",
        ("dev", "test"),
        default_n_shots=5,
    ),
    "mmlu-pro": _Registration(
        "aiperf.accuracy.benchmarks.mmlu_pro:MMLUProBenchmark",
        "aiperf.accuracy.graders.mmlu_pro:MMLUProGrader",
        "TIGER-Lab/MMLU-Pro",
        "b189ec765aa7ed75c8acfea42df31fdae71f97be",
        ("validation", "test"),
        default_n_shots=5,
        default_enable_cot=True,
    ),
    "aime": _Registration(
        "aiperf.accuracy.benchmarks.aime:AIMEBenchmark",
        "aiperf.accuracy.graders.math:MathGrader",
        "Maxwell-Jia/AIME_2024",
        "8d88b2876a82a080e2f172cc9b25d0d9d2cb4792",
        ("train",),
        default_n_shots=8,
        default_enable_cot=True,
        default_system_prompt=(
            "Please reason step by step, and put your final answer within \\boxed{}."
        ),
    ),
    "hellaswag": _Registration(
        "aiperf.accuracy.benchmarks.hellaswag:HellaSwagBenchmark",
        "aiperf.accuracy.graders.exact_match:ExactMatchGrader",
        "Rowan/hellaswag",
        "218ec52e09a7e7462a5400043bb9a69a41d06b76",
        ("train", "validation"),
        default_n_shots=10,
    ),
    "bigbench": _Registration(
        "aiperf.accuracy.benchmarks.bigbench:BigBenchBenchmark",
        "aiperf.accuracy.graders.exact_match:ExactMatchGrader",
        "lukaemon/bbh",
        "982bb89fd79532a8ac676a61fc42eb1aeec63f99",
        ("test",),
        default_n_shots=3,
        default_enable_cot=True,
    ),
    "aime24": _Registration(
        "aiperf.accuracy.benchmarks.aime24:AIME24Benchmark",
        "aiperf.accuracy.graders.lighteval_grader:LightevalExprGrader",
        "HuggingFaceH4/aime_2024",
        "2fe88a2f1091d5048c0f36abc874fb997b3dd99a",
        ("train",),
    ),
    "aime25": _Registration(
        "aiperf.accuracy.benchmarks.aime25:AIME25Benchmark",
        "aiperf.accuracy.graders.lighteval_grader:LightevalExprGrader",
        "yentinglin/aime_2025",
        "6f71d77b0b89b9dabe07ab466c51df33f514df7f",
        ("train",),
    ),
    "math-500": _Registration(
        "aiperf.accuracy.benchmarks.math_500:Math500Benchmark",
        "aiperf.accuracy.graders.lighteval_grader:LightevalLatexGrader",
        "HuggingFaceH4/MATH-500",
        "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        ("test",),
    ),
    "gsm8k": _Registration(
        "aiperf.accuracy.benchmarks.gsm8k:GSM8KBenchmark",
        "aiperf.accuracy.graders.gsm8k_grader:LightevalGSM8KGrader",
        "openai/gsm8k",
        "740312add88f781978c0658806c59bc2815b9866",
        ("test",),
        dataset_subset="main",
    ),
    "gpqa-diamond": _Registration(
        "aiperf.accuracy.benchmarks.gpqa_diamond:GPQADiamondBenchmark",
        "aiperf.accuracy.graders.lighteval_grader:LightevalGPQAGrader",
        "Idavidrein/gpqa",
        "633f5ee89ab8ad4522a9f850766b73f62147ffdd",
        ("train",),
        dataset_subset="gpqa_diamond",
    ),
    "lcb-codegeneration": _Registration(
        "aiperf.accuracy.benchmarks.lcb_codegeneration:LCBCodeGenerationBenchmark",
        "aiperf.accuracy.graders.code_execution:CodeExecutionGrader",
        "livecodebench/code_generation_lite",
        "0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
        ("test",),
    ),
}

_GRADER_CLASS_PATHS = {
    "exact_match": "aiperf.accuracy.graders.exact_match:ExactMatchGrader",
    "math": "aiperf.accuracy.graders.math:MathGrader",
    "multiple_choice": "aiperf.accuracy.graders.multiple_choice:MultipleChoiceGrader",
    "code_execution": "aiperf.accuracy.graders.code_execution:CodeExecutionGrader",
    "lighteval_expr": "aiperf.accuracy.graders.lighteval_grader:LightevalExprGrader",
    "lighteval_latex": "aiperf.accuracy.graders.lighteval_grader:LightevalLatexGrader",
    "lighteval_gpqa": "aiperf.accuracy.graders.lighteval_grader:LightevalGPQAGrader",
    "lighteval_gsm8k": "aiperf.accuracy.graders.gsm8k_grader:LightevalGSM8KGrader",
    "mmlu_pro": "aiperf.accuracy.graders.mmlu_pro:MMLUProGrader",
}


@dataclass
class _Problem:
    problem_id: str
    task: str
    prompt: str
    messages: list[dict[str, Any]]
    generation: dict[str, Any]
    ground_truth: str | None = None


class _ConfigFacade:
    def __init__(self, accuracy: Any, seed: int) -> None:
        self.accuracy = accuracy
        self._dataset = SimpleNamespace(random_seed=seed)

    def get_default_dataset(self) -> Any:
        return self._dataset


@contextmanager
def _private_grading_logs() -> Iterator[None]:
    """Suppress trusted graders' private logging in this serialized worker."""
    previous = logging.root.manager.disable
    logging.disable(max(previous, logging.CRITICAL))
    try:
        yield
    finally:
        logging.disable(previous)


class AccuracyWorker:
    """Stateful evaluator serving one loaded benchmark at a time."""

    def __init__(self) -> None:
        self._benchmark: str | None = None
        self._problems: list[_Problem] = []
        self._by_id: dict[str, _Problem] = {}
        self._grader: Any | None = None
        self._uses_lcb_batch_grader = False
        self._dataset_identity: dict[str, Any] = {}
        self._codegen_worker: CodegenGradingWorker | None = None
        self._import_expected_count: int | None = None

    def hello(self, protocol: int) -> dict[str, Any]:
        if protocol != PROTOCOL_VERSION:
            raise ValueError(
                f"unsupported protocol {protocol}; worker requires {PROTOCOL_VERSION}"
            )
        packages = {
            name: _package_version(name)
            for name in (
                "aiperf",
                "lighteval",
                "datasets",
                "deepeval",
                "sympy",
                "latex2sympy2-extended",
                "word2number",
            )
        }
        capabilities = [
            "load",
            "next_problems",
            "export_prepared",
            "import_prepared_begin",
            "import_prepared_page",
            "import_prepared_finish",
            "grade_batch",
            "grader_override",
            "shutdown",
        ]
        return {
            "protocol": PROTOCOL_VERSION,
            "worker_version": WORKER_VERSION,
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
            "packages": packages,
            "worker_source_sha256": _source_digest(),
            "dependency_lock_sha256": _dependency_lock_digest(),
            "container_digest": os.getenv("AIPERF_ACCURACY_WORKER_IMAGE_DIGEST"),
            "capabilities": capabilities,
        }

    async def load(self, request: dict[str, Any]) -> dict[str, Any]:
        await self.close()
        self._benchmark = None
        self._problems = []
        self._by_id = {}
        self._grader = None
        self._uses_lcb_batch_grader = False
        self._dataset_identity = {}
        self._import_expected_count = None
        benchmark = _canonical_benchmark(_required_string(request, "benchmark"))
        config = request.get("config") or {}
        if not isinstance(config, dict):
            raise TypeError("load.config must be an object")
        _verify_locked_environment()
        grader = request.get("grader")
        if grader is not None and (not isinstance(grader, str) or not grader.strip()):
            raise ValueError("load.grader must be a non-empty string or null")
        await self._load_inherited(benchmark, config, grader)
        if self._grader is None:
            raise RuntimeError("worker has no grader state for loaded benchmark")
        self._benchmark = benchmark
        self._by_id = {problem.problem_id: problem for problem in self._problems}
        if len(self._by_id) != len(self._problems):
            raise RuntimeError("benchmark produced duplicate opaque problem IDs")
        return {
            "benchmark": benchmark,
            "problem_count": len(self._problems),
            "dataset": self._dataset_identity,
            "grader": type(self._grader).__name__,
        }

    def next_problems(self, offset: int, limit: int) -> dict[str, Any]:
        self._require_loaded()
        if offset < 0 or limit <= 0:
            raise ValueError("next_problems requires offset >= 0 and limit > 0")
        page = self._problems[offset : offset + limit]
        return {
            "items": [
                {
                    "problem_id": problem.problem_id,
                    "task": problem.task,
                    "prompt": problem.prompt,
                    "messages": problem.messages,
                    "generation": problem.generation,
                }
                for problem in page
            ],
            "next_offset": offset + len(page),
            "done": offset + len(page) >= len(self._problems),
        }

    def export_prepared(self, offset: int, limit: int) -> dict[str, Any]:
        """Export private grading truth only on the explicit cache protocol path."""
        self._require_loaded()
        if offset < 0 or not 0 < limit <= 64:
            raise ValueError("export_prepared requires offset >= 0 and limit in 1..=64")
        page = self._problems[offset : offset + limit]
        if any(problem.ground_truth is None for problem in page):
            raise RuntimeError(
                "evaluator problem lacks source-independent grading truth"
            )
        return {
            "items": [
                {
                    "problem": {
                        "problem_id": problem.problem_id,
                        "task": problem.task,
                        "prompt": problem.prompt,
                        "messages": problem.messages,
                        "generation": problem.generation,
                    },
                    "ground_truth": problem.ground_truth,
                }
                for problem in page
            ],
            "next_offset": offset + len(page),
            "done": offset + len(page) >= len(self._problems),
        }

    async def import_prepared_begin(self, request: dict[str, Any]) -> dict[str, Any]:
        """Create a fresh grader without opening the benchmark dataset source."""
        await self.close()
        self._benchmark = None
        self._problems = []
        self._by_id = {}
        self._grader = None
        self._import_expected_count = None
        _verify_locked_environment()
        benchmark = _canonical_benchmark(_required_string(request, "benchmark"))
        registration = _REGISTRATIONS.get(benchmark)
        if registration is None:
            raise ValueError(f"unsupported benchmark {benchmark!r}")
        identity = request.get("dataset")
        if not isinstance(identity, dict) or identity.get("benchmark") != benchmark:
            raise ValueError("imported dataset identity does not match benchmark")
        count = request.get("problem_count")
        if type(count) is not int or not 0 < count <= 1_000_000:
            raise ValueError("imported problem_count must be in 1..=1000000")
        config = request.get("config")
        if not isinstance(config, dict):
            raise TypeError("imported evaluator config must be an object")
        seed = config.get("seed")
        if type(seed) is not int or seed < 0:
            raise ValueError("imported evaluator seed must be nonnegative")
        override = request.get("grader_override")
        if override is not None and (
            not isinstance(override, str) or not override.strip()
        ):
            raise ValueError("grader_override must be a non-empty string or null")
        grader_class = (
            _import_symbol(registration.grader_class)
            if override is None
            else _grader_class_for_override(override)
        )
        grader_class.check_available()
        accuracy = SimpleNamespace(
            benchmark=benchmark.replace("-", "_"),
            tasks=config.get("tasks"),
            n_shots=config.get("n_shots"),
            enable_cot=config.get("enable_cot"),
            system_prompt=config.get("system_prompt"),
            grader=override,
            enabled=True,
        )
        run = SimpleNamespace(cfg=_ConfigFacade(accuracy, seed), random_seed=seed)
        self._grader = grader_class(run=run)
        self._uses_lcb_batch_grader = (
            benchmark == "lcb-codegeneration"
            and grader_class.__name__ == "CodeExecutionGrader"
        )
        self._dataset_identity = dict(identity)
        self._import_expected_count = count
        return {"ready": True}

    def import_prepared_page(self, items: Any) -> dict[str, Any]:
        if self._import_expected_count is None:
            raise RuntimeError("import_prepared_begin must succeed first")
        if not isinstance(items, list) or not 0 < len(items) <= 64:
            raise ValueError("import_prepared_page requires 1..=64 items")
        if len(self._problems) + len(items) > self._import_expected_count:
            raise ValueError("imported problem count exceeds declared count")
        for item in items:
            if not isinstance(item, dict) or set(item) != {"problem", "ground_truth"}:
                raise ValueError(
                    "imported problem must contain only problem and ground_truth"
                )
            problem = item["problem"]
            if not isinstance(problem, dict) or set(problem) != {
                "problem_id",
                "task",
                "prompt",
                "messages",
                "generation",
            }:
                raise ValueError("imported problem has invalid fields")
            if not isinstance(item["ground_truth"], str):
                raise ValueError("imported grading truth must be a string")
            problem_id = _required_string(problem, "problem_id")
            if problem_id in self._by_id:
                raise ValueError(f"duplicate imported problem_id {problem_id!r}")
            if not isinstance(problem["messages"], list) or not isinstance(
                problem["generation"], dict
            ):
                raise ValueError("imported problem has invalid messages or generation")
            restored = _Problem(
                problem_id=problem_id,
                task=_required_string(problem, "task"),
                prompt=_required_string(problem, "prompt", strip=False),
                messages=problem["messages"],
                generation=problem["generation"],
                ground_truth=item["ground_truth"],
            )
            self._problems.append(restored)
            self._by_id[problem_id] = restored
        return {"imported": len(self._problems)}

    def import_prepared_finish(self) -> dict[str, Any]:
        if self._import_expected_count is None or self._grader is None:
            raise RuntimeError("import_prepared_begin must succeed first")
        if len(self._problems) != self._import_expected_count:
            raise ValueError("imported problem count does not match declared count")
        self._benchmark = _required_string(self._dataset_identity, "benchmark")
        self._import_expected_count = None
        return {
            "benchmark": self._benchmark,
            "problem_count": len(self._problems),
            "dataset": self._dataset_identity,
            "grader": type(self._grader).__name__,
        }

    async def grade_batch(self, items: Any) -> dict[str, Any]:
        self._require_loaded()
        if not isinstance(items, list) or not items:
            raise ValueError("grade_batch.items must be a non-empty array")
        submitted: list[tuple[_Problem, str]] = []
        submitted_ids: set[str] = set()
        for item in items:
            if not isinstance(item, dict):
                raise TypeError("grade_batch item must be an object")
            problem_id = _required_string(item, "problem_id")
            response = item.get("response")
            if not isinstance(response, str):
                raise TypeError(f"response for {problem_id!r} must be a string")
            problem = self._by_id.get(problem_id)
            if problem is None:
                raise KeyError(f"unknown problem_id {problem_id!r}")
            if problem_id in submitted_ids:
                raise ValueError(f"duplicate grade_batch problem_id {problem_id!r}")
            submitted_ids.add(problem_id)
            submitted.append((problem, response))
        # Grader explanations and their debug/exception logs can contain hidden
        # answers. Keep the private computation, but not those diagnostics.
        with _private_grading_logs():
            if self._benchmark == "lcb-codegeneration" and self._uses_lcb_batch_grader:
                grades = await self._grade_lcb_batch(submitted)
            else:
                grades = [
                    await self._grade_one(problem, response)
                    for problem, response in submitted
                ]
        results = []
        for (problem, _), grade in zip(submitted, grades, strict=True):
            result = {
                "problem_id": problem.problem_id,
                "task": problem.task,
                "correct": bool(grade["correct"]),
                "unparsed": bool(grade.get("unparsed", False)),
                "confidence": float(grade.get("confidence", 0.0)),
                "reasoning": _PRIVATE_GRADING_REASONING,
                "extracted_answer": grade.get("extracted_answer"),
            }
            results.append(result)
        return {"items": results}

    async def close(self) -> None:
        """Release worker resources before process shutdown."""
        if self._codegen_worker is None:
            return
        await self._codegen_worker.aclose()
        self._codegen_worker = None

    async def _grade_lcb_batch(
        self, submitted: list[tuple[_Problem, str]]
    ) -> list[dict[str, Any]]:
        """Grade one LCB evaluation batch through the out-of-process worker.

        Submits ONE request per problem. The pinned worker's ``_coerce_metrics``
        keeps only scalar/list numerics, so a nested ``detail`` map never
        crosses the wire — per-problem scores must come from per-problem
        requests, whose aggregate ``pass@1`` IS the single problem's score. The
        worker still drains concurrently-queued requests into ONE lighteval
        ``codegen_metrics`` call, preserving batch efficiency.
        """
        if self._grader is None:
            raise RuntimeError("worker has no LiveCodeBench grader state")
        import orjson

        from aiperf.accuracy.graders._codegen_worker_client import (
            CodegenGradingWorker,
            CodegenWorkerError,
        )
        from aiperf.accuracy.graders.code_execution import (
            _build_evaluation_sample,
            _derive_grade_timeout,
            _payload_to_test_cases,
        )

        grades: list[dict[str, Any] | None] = [None] * len(submitted)
        evaluated_positions: list[tuple[int, str]] = []
        # (evaluation_sample, generated_code, test_case_count) per evaluated problem
        requests: list[tuple[list[dict[str, str]], list[list[str]], int]] = []
        for position, (problem, response) in enumerate(submitted):
            if problem.ground_truth is None:
                raise RuntimeError(
                    f"LiveCodeBench problem {problem.problem_id!r} has no private tests"
                )
            try:
                payload = orjson.loads(problem.ground_truth)
                inputs, outputs, fn_name = _payload_to_test_cases(payload)
            except Exception as error:
                raise RuntimeError(
                    f"failed to decode canonical tests for {problem.problem_id!r}: {error}"
                ) from error
            snippet = self._grader.extract_answer(response)
            if not snippet:
                grades[position] = {
                    "correct": False,
                    "unparsed": True,
                    "confidence": 0.0,
                    "reasoning": "canonical Lighteval LCB: no code block extracted",
                    "extracted_answer": "",
                    "ground_truth": "<lcb test cases>",
                }
                continue
            requests.append(
                (
                    _build_evaluation_sample(inputs, outputs, fn_name),
                    [[snippet]],
                    len(inputs),
                )
            )
            evaluated_positions.append((position, snippet))

        if requests:
            if self._codegen_worker is None:
                # Spawn the unpinned supervisor entrypoint, which owns
                # the protocol/death descriptors with one-shot child-close state.
                # The pinned _codegen_worker module's repeatedly-firing at-fork
                # hooks (which close recycled descriptor numbers under nested
                # forks and false-zeroed correct programs) are never executed.
                from aiperf.rust_shims.codegen_worker_supervisor import (
                    worker_command,
                )

                self._codegen_worker = CodegenGradingWorker(worker_cmd=worker_command())
            # One SHARED deadline derived from the whole submission's case load:
            # the worker grades co-submitted requests in a single combined
            # codegen_metrics call, so no response exists until the longest
            # sibling finishes. Per-problem budgets would let a small problem's
            # early deadline fault the shared worker and fail every pending
            # grade.
            batch_timeout = _derive_grade_timeout(
                sum(num_cases for _, _, num_cases in requests)
            )
            try:
                batch_metrics = await asyncio.gather(
                    *(
                        self._codegen_worker.grade_codegen(
                            sample,
                            generation,
                            timeout=batch_timeout,
                        )
                        for sample, generation, _ in requests
                    )
                )
            except CodegenWorkerError as error:
                raise RuntimeError(
                    f"canonical LiveCodeBench grading worker failed: {error}"
                ) from error
            for (position, snippet), metrics in zip(
                evaluated_positions, batch_metrics, strict=True
            ):
                raw_score = metrics.get("pass@1")
                # lighteval returns pass@1 as a scalar on 0.13+ and a list on
                # older pins; both must survive so a real value reaches the
                # verdict rather than falling back to 0.0.
                if isinstance(raw_score, list):
                    raw_score = raw_score[0] if raw_score else None
                if isinstance(raw_score, bool) or not isinstance(
                    raw_score, int | float
                ):
                    raise RuntimeError(
                        "canonical Lighteval LCB returned non-numeric pass@1 "
                        f"for problem at position {position}: {raw_score!r}"
                    )
                score = float(raw_score)
                if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                    raise RuntimeError(
                        f"canonical Lighteval LCB returned invalid pass@1 {score!r}"
                    )
                grades[position] = {
                    "correct": score >= 1.0,
                    "unparsed": False,
                    "confidence": score,
                    "reasoning": (
                        f"canonical Lighteval LCB pass@1={score:.3f} "
                        f"(snippet length={len(snippet)})"
                    ),
                    "extracted_answer": snippet,
                    "ground_truth": "<lcb test cases>",
                }
        if any(grade is None for grade in grades):
            raise RuntimeError("canonical LiveCodeBench batch omitted a grade")
        return [grade for grade in grades if grade is not None]

    async def _load_inherited(
        self, benchmark: str, config: dict[str, Any], grader_override: str | None
    ) -> None:
        registration = _REGISTRATIONS.get(benchmark)
        if registration is None:
            raise ValueError(
                f"unsupported benchmark {benchmark!r}; available: "
                + ", ".join(sorted(_REGISTRATIONS))
            )
        n_shots = config.get("n_shots")
        if n_shots is None:
            n_shots = registration.default_n_shots
        if not isinstance(n_shots, int) or not 0 <= n_shots <= 32:
            raise ValueError("n_shots must be an integer in 0..=32")
        enable_cot = config.get("enable_cot")
        if enable_cot is None:
            enable_cot = registration.default_enable_cot
        system_prompt = config.get("system_prompt")
        if system_prompt is None:
            system_prompt = registration.default_system_prompt
        if system_prompt is not None and not isinstance(system_prompt, str):
            raise TypeError("system_prompt must be a string or null")
        tasks = config.get("tasks")
        if tasks is not None and not (
            isinstance(tasks, list) and all(isinstance(task, str) for task in tasks)
        ):
            raise TypeError("tasks must be an array of strings or null")
        accuracy = SimpleNamespace(
            benchmark=benchmark.replace("-", "_"),
            tasks=tasks,
            n_shots=n_shots,
            enable_cot=bool(enable_cot),
            system_prompt=system_prompt,
            grader=grader_override,
            enabled=True,
        )
        seed = int(config.get("seed", 0))
        run = SimpleNamespace(cfg=_ConfigFacade(accuracy, seed), random_seed=seed)
        benchmark_module_name, benchmark_symbol = registration.benchmark_class.split(
            ":", 1
        )
        benchmark_module = importlib.import_module(benchmark_module_name)
        benchmark_class = getattr(benchmark_module, benchmark_symbol)
        if grader_override is None:
            grader_class = _import_symbol(registration.grader_class)
        else:
            grader_class = _grader_class_for_override(grader_override)
        benchmark_instance = benchmark_class(run=run)
        grader_class.check_available()
        self._grader = grader_class(run=run)
        self._uses_lcb_batch_grader = (
            benchmark == "lcb-codegeneration"
            and grader_class.__name__ == "CodeExecutionGrader"
        )
        original_load_dataset = getattr(benchmark_module, "load_dataset", None)
        if original_load_dataset is None:
            raise RuntimeError(
                f"canonical benchmark module {benchmark_module_name} has no load_dataset"
            )
        benchmark_module.load_dataset = (
            _lcb_script_free_dataset_loader(original_load_dataset, registration)
            if benchmark == "lcb-codegeneration"
            else _pinned_dataset_loader(
                original_load_dataset, registration.dataset_revision
            )
        )
        try:
            authored = await benchmark_instance.load_problems(
                tasks=tasks,
                n_shots=n_shots,
                enable_cot=bool(enable_cot),
            )
        finally:
            benchmark_module.load_dataset = original_load_dataset
        max_problems = _optional_positive_int(config, "max_problems")
        if max_problems is not None:
            authored = authored[:max_problems]
        max_tokens_override = _optional_positive_int(config, "max_tokens")
        problems = []
        for index, problem in enumerate(authored):
            messages = list(
                problem.raw_messages or [{"role": "user", "content": problem.prompt}]
            )
            if system_prompt:
                messages.insert(0, {"role": "system", "content": system_prompt})
            generation_size = max_tokens_override or int(
                problem.metadata.get("generation_size", 100)
            )
            stop = problem.metadata.get("stop_sequence", [])
            if isinstance(stop, str):
                stop = [stop]
            problem_id = _problem_id(benchmark, index, problem.prompt)
            problems.append(
                _Problem(
                    problem_id=problem_id,
                    task=str(problem.task),
                    prompt=(
                        f"{system_prompt}\n\n{problem.prompt}"
                        if system_prompt
                        else problem.prompt
                    ),
                    messages=messages,
                    generation=_generation_params(generation_size, list(stop)),
                    ground_truth=problem.ground_truth,
                )
            )
        if not problems:
            raise ValueError(f"benchmark {benchmark!r} returned no problems")
        self._problems = problems
        self._dataset_identity = {
            "provider": "aiperf-python benchmark over pinned Hugging Face revision",
            "benchmark": benchmark,
            "repository": registration.dataset_repository,
            "subset": _resolved_subset(benchmark, registration, tasks),
            "revision": registration.dataset_revision,
            "evaluation_splits": list(registration.evaluation_splits),
        }

    async def _grade_one(self, problem: _Problem, response: str) -> dict[str, Any]:
        if self._grader is None or problem.ground_truth is None:
            raise RuntimeError("worker has no grader state for loaded problem")
        grade = await self._grader.grade(response, problem.ground_truth)
        return grade.model_dump()

    def _require_loaded(self) -> None:
        if self._benchmark is None:
            raise RuntimeError("load must succeed before this operation")


async def _dispatch(
    worker: AccuracyWorker, request: dict[str, Any]
) -> tuple[dict[str, Any], bool]:
    op = _required_string(request, "op")
    if op == "hello":
        return worker.hello(int(request.get("protocol", -1))), False
    if op == "load":
        return await worker.load(request), False
    if op == "next_problems":
        return worker.next_problems(
            int(request.get("offset", 0)), int(request.get("limit", 0))
        ), False
    if op == "export_prepared":
        return worker.export_prepared(
            int(request.get("offset", 0)), int(request.get("limit", 0))
        ), False
    if op == "import_prepared_begin":
        return await worker.import_prepared_begin(request), False
    if op == "import_prepared_page":
        return worker.import_prepared_page(request.get("items")), False
    if op == "import_prepared_finish":
        return worker.import_prepared_finish(), False
    if op == "grade_batch":
        return await worker.grade_batch(request.get("items")), False
    if op == "shutdown":
        await worker.close()
        return {"shutdown": True}, True
    raise ValueError(f"unknown operation {op!r}")


def serve() -> int:
    """Serve JSONL requests until an explicit shutdown or stdin EOF."""
    protocol_stdout = _reserve_protocol_stdout()
    logging.basicConfig(
        level=os.getenv("AIPERF_ACCURACY_WORKER_LOG_LEVEL", "INFO"),
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    worker = AccuracyWorker()
    loop = asyncio.new_event_loop()
    try:
        for line in sys.stdin:
            if not line.strip():
                continue
            request_id: Any = None
            operation: str | None = None
            try:
                request = json.loads(line)
                if not isinstance(request, dict):
                    raise TypeError("protocol request must be an object")
                request_id = request.get("id")
                if not isinstance(request_id, int) or request_id < 0:
                    raise ValueError(
                        "protocol request id must be a non-negative integer"
                    )
                operation = _required_string(request, "op")
                result, shutdown = loop.run_until_complete(_dispatch(worker, request))
                response = {"id": request_id, "ok": True, "result": result}
            except Exception as error:  # return structured operation failures
                if operation == "grade_batch":
                    message = _PRIVATE_GRADING_FAILURE
                    _LOG.error("%s (%s)", message, type(error).__name__)
                else:
                    message = str(error)
                    _LOG.error("accuracy worker operation failed: %s", error)
                    traceback.print_exc(file=sys.stderr)
                response = {
                    "id": request_id,
                    "ok": False,
                    "error": {
                        "kind": type(error).__name__,
                        "message": message,
                        "retryable": False,
                    },
                }
                shutdown = False
            protocol_stdout.write(json.dumps(response, separators=(",", ":")) + "\n")
            protocol_stdout.flush()
            if shutdown:
                return 0
        return 0
    finally:
        loop.run_until_complete(worker.close())
        loop.close()
        protocol_stdout.close()


def _reserve_protocol_stdout() -> TextIO:
    """Keep one private protocol stream and redirect all ambient stdout to logs."""
    protocol_fd = os.dup(sys.stdout.fileno())
    protocol_stdout = open(  # noqa: SIM115 - serve() owns this process-lifetime stream
        protocol_fd,
        mode="w",
        buffering=1,
        encoding=sys.stdout.encoding or "utf-8",
        errors="backslashreplace",
        closefd=True,
    )
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    return protocol_stdout


def _canonical_benchmark(authored: str) -> str:
    return authored.strip().lower().replace("_", "-")


def _required_string(value: dict[str, Any], field: str, *, strip: bool = True) -> str:
    result = value.get(field)
    if not isinstance(result, str) or not result.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return result.strip() if strip else result


def _optional_positive_int(config: dict[str, Any], field: str) -> int | None:
    value = config.get(field)
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return value


def _generation_params(max_tokens: int, stop: list[str]) -> dict[str, Any]:
    # Emit ``stop`` only when non-empty: OpenAI treats an empty ``stop`` array as
    # equivalent to no stop, but Dynamo's frontend rejects it with HTTP 400
    # ("Stop sequences array cannot be empty"). Benchmarks without a stop
    # sequence (math_500, aime, gpqa_diamond, mmlu_pro) must omit the field so
    # they reach a real inference server instead of failing pre-generation.
    #
    # No sampling pins: the oracle's accuracy wire omits temperature/top_p
    # entirely, and servers treat an absent field differently from an explicit
    # one (vLLM applies the model generation-config or schema default —
    # temperature 1.0 — when the key is absent), so pinning 0.0/1.0 here would
    # force greedy decoding the oracle never requests.
    generation: dict[str, Any] = {"max_tokens": max_tokens}
    if stop:
        generation["stop"] = list(stop)
    return generation


def _import_symbol(spec: str) -> Any:
    module_name, symbol_name = spec.split(":", 1)
    return getattr(importlib.import_module(module_name), symbol_name)


def _grader_class_for_override(name: str) -> type:
    """Return one of the worker's fixed built-in grader implementations."""
    normalized = name.lower().replace("-", "_")
    try:
        spec = _GRADER_CLASS_PATHS[normalized]
    except KeyError as error:
        available = ", ".join(sorted(_GRADER_CLASS_PATHS))
        raise ValueError(
            f"unsupported grader override {name!r}; available: {available}"
        ) from error
    return _import_symbol(spec)


def _pinned_dataset_loader(loader: Any, revision: str) -> Any:
    def load(*args: Any, **kwargs: Any) -> Any:
        authored = kwargs.get("revision")
        if authored is not None and authored != revision:
            raise ValueError(
                f"benchmark requested dataset revision {authored!r}; "
                f"canonical worker requires {revision!r}"
            )
        kwargs["revision"] = revision
        return loader(*args, **kwargs)

    return load


def _lcb_release_files(release: str) -> list[str]:
    """Resolve an LCB config into the JSONL files selected by its pinned script.

    This is the exact ``ALLOWED_FILES`` construction in
    ``livecodebench/code_generation_lite:code_generation_lite.py`` at commit
    ``0fe84c3912ea0c4d4a78037083943e8f0c4dd505``. Lighteval 0.13 requires
    ``datasets>=4``, whose removal of repository loading scripts makes that
    canonical script unexecutable. Selecting the same immutable raw files via
    datasets' built-in JSON loader preserves the script's row order and schema
    without downgrading Lighteval or executing a mutable remote loader.
    """
    if release == "release_latest":
        indices = range(1, _LCB_MAX_RELEASE + 1)
    else:
        cumulative = re.fullmatch(r"release_v([1-6])", release)
        interval = re.fullmatch(r"v([1-6])(?:_v([1-6]))?", release)
        if cumulative:
            indices = range(1, int(cumulative.group(1)) + 1)
        elif interval:
            start = int(interval.group(1))
            end = int(interval.group(2) or start)
            if end < start or (interval.group(2) is not None and end == start):
                raise ValueError(f"unsupported LiveCodeBench release {release!r}")
            indices = range(start, end + 1)
        else:
            raise ValueError(f"unsupported LiveCodeBench release {release!r}")
    return ["test.jsonl" if index == 1 else f"test{index}.jsonl" for index in indices]


def _lcb_script_free_dataset_loader(loader: Any, registration: _Registration) -> Any:
    """Load LCB's pinned raw files with datasets' built-in JSON reader."""

    def load(*args: Any, **kwargs: Any) -> Any:
        if not args or args[0] != registration.dataset_repository:
            raise ValueError(
                "canonical LiveCodeBench loader received an unexpected repository"
            )
        if len(args) != 2 or not isinstance(args[1], str):
            raise ValueError(
                "canonical LiveCodeBench loader requires one release subset"
            )
        if kwargs.get("split") != "test":
            raise ValueError("canonical LiveCodeBench loader requires split='test'")
        authored_revision = kwargs.get("revision")
        if (
            authored_revision is not None
            and authored_revision != registration.dataset_revision
        ):
            raise ValueError(
                f"benchmark requested dataset revision {authored_revision!r}; "
                f"canonical worker requires {registration.dataset_revision!r}"
            )
        release = args[1]
        base = (
            "https://huggingface.co/datasets/"
            f"{registration.dataset_repository}/resolve/{registration.dataset_revision}"
        )
        urls = [f"{base}/{name}" for name in _lcb_release_files(release)]
        return loader("json", data_files={"test": urls}, split="test")

    return load


def _resolved_subset(
    benchmark: str, registration: _Registration, tasks: list[str] | None
) -> str | None:
    if registration.dataset_subset is not None:
        return registration.dataset_subset
    if benchmark in {"mmlu", "bigbench"}:
        return ",".join(tasks) if tasks else "all canonical task subsets"
    if benchmark == "lcb-codegeneration":
        from aiperf.common.environment import Environment

        return Environment.ACCURACY.LCB_RELEASE_TAG
    return None


def _problem_id(benchmark: str, index: int, prompt: str) -> str:
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
    return f"{benchmark}:{index:08d}:{digest}"


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


_MAX_SOURCE_FILES = 4096
_MAX_SOURCE_FILE_BYTES = 16 * 1024 * 1024
_MAX_SOURCE_BYTES = 128 * 1024 * 1024
_MAX_SOURCE_DEPTH = 32
_SOURCE_DIRECTORY_FDS = os.name != "nt"


@contextmanager
def _windows_source_handle(path: Path, *, directory: bool) -> Iterator[None]:
    """Hold a non-reparse Win32 handle, denying writes/deletes during traversal.

    Windows cannot scandir a directory fd or open relative to one. Keeping every
    ancestor handle live without FILE_SHARE_WRITE/DELETE prevents replacement or
    conversion to a junction while its path is used by scandir and binary reads.
    """
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    )
    create.restype = wintypes.HANDLE
    information = kernel.GetFileInformationByHandleEx
    information.argtypes = (
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    )
    information.restype = wintypes.BOOL
    close = kernel.CloseHandle
    close.argtypes = (wintypes.HANDLE,)
    close.restype = wintypes.BOOL
    # FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES / GENERIC_READ,
    # FILE_SHARE_READ, OPEN_EXISTING,
    # FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS.
    # FILE_LIST_DIRECTORY participates in sharing checks; attributes alone do not.
    handle = create(
        str(path), 0x81 if directory else 0x80000000, 1, None, 3, 0x02200000, None
    )
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        # FILE_ATTRIBUTE_TAG_INFO contains two DWORDs; FileAttributeTagInfo = 9.
        attributes = (wintypes.DWORD * 2)()
        if not information(
            handle, 9, ctypes.byref(attributes), ctypes.sizeof(attributes)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        if attributes[0] & 0x400 or bool(attributes[0] & 0x10) != directory:
            raise ValueError(
                "accuracy evaluator source is a reparse point or wrong type"
            )
        yield
    finally:
        close(handle)


@contextmanager
def _source_entry(
    path: str | Path, *, parent: int | Path | None = None, directory: bool
) -> Iterator[int | Path]:
    """Open one source entry without following links; retain ancestor custody."""
    if not _SOURCE_DIRECTORY_FDS:
        absolute = (
            Path(parent, path)
            if isinstance(parent, Path)
            else Path(os.path.abspath(path))
        )
        with ExitStack() as handles:
            if parent is None:
                for ancestor in reversed(absolute.parents):
                    handles.enter_context(
                        _windows_source_handle(ancestor, directory=True)
                    )
            handles.enter_context(_windows_source_handle(absolute, directory=directory))
            if directory:
                yield absolute
            else:
                descriptor = os.open(absolute, os.O_RDONLY | getattr(os, "O_BINARY", 0))
                try:
                    yield descriptor
                finally:
                    os.close(descriptor)
    else:
        flags = os.O_RDONLY | os.O_NOFOLLOW
        flags |= os.O_DIRECTORY if directory else os.O_NONBLOCK
        descriptor = os.open(path, flags, dir_fd=parent)
        try:
            yield descriptor
        finally:
            os.close(descriptor)


def _source_digest(package_root: Path | None = None) -> str:
    """Bind the evaluator shim and its Python benchmark/grader implementations."""
    root = package_root or Path(__file__).resolve().parent.parent
    digest = hashlib.sha256()
    file_count = 0
    total_bytes = 0
    entry_count = 0

    def visit(directory_fd: int | Path, prefix: str, depth: int) -> None:
        nonlocal file_count, total_bytes, entry_count
        if depth > _MAX_SOURCE_DEPTH:
            raise ValueError("accuracy evaluator source tree exceeds depth limit")
        with os.scandir(directory_fd) as entries:
            children = sorted(entries, key=lambda entry: entry.name)
        for entry in children:
            entry_count += 1
            if entry_count > _MAX_SOURCE_FILES:
                raise ValueError("accuracy evaluator source tree exceeds entry limit")
            if entry.is_symlink() or (
                getattr(entry.stat(follow_symlinks=False), "st_file_attributes", 0)
                & 0x400
            ):
                raise ValueError("accuracy evaluator source tree contains a link")
            relative = f"{prefix}/{entry.name}"
            if entry.is_dir(follow_symlinks=False):
                with _source_entry(
                    entry.name, parent=directory_fd, directory=True
                ) as child_fd:
                    visit(child_fd, relative, depth + 1)
            elif entry.name.endswith(".py"):
                with _source_entry(
                    entry.name, parent=directory_fd, directory=False
                ) as source_fd:
                    size = os.fstat(source_fd)
                    if not stat.S_ISREG(size.st_mode):
                        raise ValueError(
                            "accuracy evaluator source is not a regular file"
                        )
                    file_count += 1
                    total_bytes += size.st_size
                    if (
                        file_count > _MAX_SOURCE_FILES
                        or size.st_size > _MAX_SOURCE_FILE_BYTES
                        or total_bytes > _MAX_SOURCE_BYTES
                    ):
                        raise ValueError("accuracy evaluator source exceeds size limit")
                    name = os.fsencode(relative)
                    digest.update(len(name).to_bytes(8, "big"))
                    digest.update(name)
                    digest.update(size.st_size.to_bytes(8, "big"))
                    remaining = size.st_size
                    while remaining:
                        chunk = os.read(source_fd, min(remaining, 64 * 1024))
                        if not chunk:
                            raise ValueError(
                                "accuracy evaluator source changed during read"
                            )
                        digest.update(chunk)
                        remaining -= len(chunk)
                    if os.read(source_fd, 1):
                        raise ValueError(
                            "accuracy evaluator source changed during read"
                        )

    try:
        with _source_entry(root, directory=True) as root_fd:
            for name in ("accuracy", "rust_shims"):
                with _source_entry(name, parent=root_fd, directory=True) as subtree_fd:
                    visit(subtree_fd, name, 0)
    except (OSError, ValueError):
        raise RuntimeError("accuracy evaluator source identity unavailable") from None
    return digest.hexdigest()


def _dependency_lock_digest() -> str | None:
    authored = os.getenv("AIPERF_ACCURACY_WORKER_LOCK_SHA256")
    if authored:
        return authored
    lock = Path(__file__).resolve().parents[3] / "requirements" / "accuracy-worker.txt"
    try:
        return hashlib.sha256(lock.read_bytes()).hexdigest()
    except OSError:
        return None


def _verify_locked_environment() -> None:
    mismatches = []
    for package, expected in _LOCKED_PACKAGE_VERSIONS.items():
        actual = _package_version(package)
        if actual != expected:
            mismatches.append(f"{package}={actual!r} (expected {expected!r})")
    if mismatches:
        raise RuntimeError(
            "accuracy evaluator environment does not match "
            "requirements/accuracy-worker.txt: "
            + ", ".join(mismatches)
            + ". Install the accuracy extra into the interpreter named by "
            "AIPERF_ACCURACY_PYTHON, or set AIPERF_ACCURACY_PYTHON to an "
            "interpreter that has it."
        )


def main() -> None:
    raise SystemExit(serve())


if __name__ == "__main__":
    main()
