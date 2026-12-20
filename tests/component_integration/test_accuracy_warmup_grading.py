# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Accuracy grading must follow the conversation that was sent, across phases.

The dataset sampler carries on from warmup into profiling, while the credit
number restarts at 0 in each phase. Grading by credit number therefore compared
every profiling response with another problem's answer.
"""

import pytest

from aiperf.accuracy.accuracy_record_processor import AccuracyRecordProcessor
from aiperf.accuracy.models import AccuracyRecordsData, BenchmarkProblem
from aiperf.common.enums import CreditPhase
from aiperf.common.models import MetricRecordMetadata, ParsedResponseRecord
from aiperf.common.models.dataset_models import DatasetMetadata
from aiperf.config import BenchmarkRun
from tests.component_integration.timing.conftest import defaults
from tests.harness.utils import AIPerfCLI


@pytest.mark.component_integration
@pytest.mark.parametrize(
    "warmup_flag", ["--warmup-request-count 3", "--num-warmup-sessions 3"]
)
def test_each_response_is_graded_against_its_own_problem(
    cli: AIPerfCLI, monkeypatch: pytest.MonkeyPatch, warmup_flag: str
) -> None:
    async def load_problems(run: BenchmarkRun) -> list[BenchmarkProblem]:
        return [
            BenchmarkProblem(
                prompt=f"question {i}", ground_truth=f"gold-{i}", task="task"
            )
            for i in range(12)
        ]

    monkeypatch.setattr(
        "aiperf.dataset.loader.accuracy_dataset_loader.load_benchmark_problems",
        load_problems,
    )

    own_answer: dict[str, str] = {}
    graded: list[AccuracyRecordsData] = []
    configure = AccuracyRecordProcessor.on_dataset_configured
    process = AccuracyRecordProcessor.process_record

    def spy_configure(self: AccuracyRecordProcessor, metadata: DatasetMetadata) -> None:
        own_answer.update(
            {c.conversation_id: c.accuracy_ground_truth for c in metadata.conversations}
        )
        configure(self, metadata)

    async def spy_process(
        self: AccuracyRecordProcessor,
        record: ParsedResponseRecord,
        metadata: MetricRecordMetadata,
    ) -> AccuracyRecordsData:
        result = await process(self, record, metadata)
        graded.append(result)
        return result

    monkeypatch.setattr(AccuracyRecordProcessor, "on_dataset_configured", spy_configure)
    monkeypatch.setattr(AccuracyRecordProcessor, "process_record", spy_process)

    cli.run_sync(
        f"aiperf profile --model {defaults.model} --endpoint-type chat --streaming "
        "--accuracy-benchmark mmlu --accuracy-grader exact_match "
        f"--num-requests 6 --concurrency 1 --ui {defaults.ui} {warmup_flag}",
        timeout=60.0,
    )

    profiling = [r for r in graded if r.benchmark_phase == CreditPhase.PROFILING]
    assert len(profiling) == 6
    mismatched = [
        (r.session_num, own_answer[r.conversation_id], r.expected)
        for r in graded
        if r.expected != own_answer[r.conversation_id]
    ]
    assert not mismatched, f"(session_num, sent, graded against): {mismatched}"
