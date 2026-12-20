# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for OutputsJsonRecordProcessor."""

from pathlib import Path
from unittest.mock import MagicMock, PropertyMock

import orjson
import pytest

from aiperf.common.exceptions import PostProcessorDisabled
from aiperf.common.models.record_models import (
    MetricRecordMetadata,
    ParsedResponseRecord,
    TextResponseData,
)
from aiperf.config import ArtifactsConfig, BenchmarkConfig, EndpointConfig
from aiperf.plugin.enums import EndpointType
from aiperf.post_processors.outputs_json_record_processor import (
    OutputsJsonRecordProcessor,
)
from aiperf.post_processors.record_observer_context import RecordObserverContext
from tests.unit.post_processors.conftest import aiperf_lifecycle


def _make_config(tmp_path: Path, *, export_outputs_json: bool) -> BenchmarkConfig:
    return BenchmarkConfig(
        model="test-model",
        endpoint=EndpointConfig(
            urls=["http://localhost:8000"],
            type=EndpointType.CHAT,
            streaming=False,
        ),
        dataset={"type": "synthetic"},
        profiling={"type": "concurrency", "requests": 1, "concurrency": 1},
        artifacts=ArtifactsConfig(
            dir=tmp_path,
            export_outputs_json=export_outputs_json,
            records=["jsonl"],
        ),
    )


class TestOutputsJsonRecordProcessorDisabled:
    """Tests for OutputsJsonRecordProcessor disabled state."""

    def test_disabled_when_flag_not_set(self, tmp_path: Path) -> None:
        """Raises PostProcessorDisabled when export_outputs_json is False."""
        config = _make_config(tmp_path, export_outputs_json=False)

        with pytest.raises(PostProcessorDisabled):
            OutputsJsonRecordProcessor(
                service_id="processor-1",
                run=MagicMock(cfg=config),
            )

    def test_disabled_accepts_plugin_loader_run_argument(self, tmp_path: Path) -> None:
        """Raises PostProcessorDisabled when instantiated through the plugin loader contract."""
        config = _make_config(tmp_path, export_outputs_json=False)
        run = MagicMock()
        run.cfg = config

        with pytest.raises(PostProcessorDisabled):
            OutputsJsonRecordProcessor(
                run=run,
                service_id="processor-1",
            )


class TestOutputsJsonRecordProcessorProcessRecord:
    """Tests for OutputsJsonRecordProcessor process_record method."""

    @pytest.mark.asyncio
    async def test_process_record_writes_fragment(self, tmp_path: Path) -> None:
        """Creates a mock ParsedResponseRecord with content_responses, calls process_record, verifies fragment is written."""
        config = _make_config(tmp_path, export_outputs_json=True)

        record = MagicMock(spec=ParsedResponseRecord)
        resp1 = MagicMock()
        resp1.data.get_text.return_value = "Hello "
        resp2 = MagicMock()
        resp2.data.get_text.return_value = "world!"
        type(record).content_responses = PropertyMock(return_value=[resp1, resp2])

        metadata = MetricRecordMetadata(
            session_num=0,
            request_start_ns=1000000000,
            request_end_ns=2000000000,
            worker_id="worker-1",
            record_processor_id="proc-1",
            benchmark_phase="profiling",
        )

        processor = OutputsJsonRecordProcessor(
            service_id="processor-1",
            run=MagicMock(cfg=config),
        )
        async with aiperf_lifecycle(processor) as proc:
            await proc.observe(
                RecordObserverContext(record=record, metadata=metadata, produced={})
            )

        assert proc.lines_written == 1

    @pytest.mark.asyncio
    async def test_process_record_extracts_response_text(self, tmp_path: Path) -> None:
        """Verifies response text is concatenated from content_responses."""
        config = _make_config(tmp_path, export_outputs_json=True)

        record = MagicMock(spec=ParsedResponseRecord)
        resp1 = MagicMock()
        resp1.data.get_text.return_value = "Hello "
        resp2 = MagicMock()
        resp2.data.get_text.return_value = "world!"
        type(record).content_responses = PropertyMock(return_value=[resp1, resp2])

        metadata = MetricRecordMetadata(
            session_num=0,
            request_start_ns=1000000000,
            request_end_ns=2000000000,
            worker_id="worker-1",
            record_processor_id="proc-1",
            benchmark_phase="profiling",
        )

        processor = OutputsJsonRecordProcessor(
            service_id="processor-1",
            run=MagicMock(cfg=config),
        )
        async with aiperf_lifecycle(processor) as proc:
            await proc.observe(
                RecordObserverContext(record=record, metadata=metadata, produced={})
            )

        # Read the written fragment file and verify response_text
        output_file = proc.output_file
        content = output_file.read_bytes()
        fragment = orjson.loads(content.strip())
        assert fragment["response_text"] == "Hello world!"

    @pytest.mark.asyncio
    async def test_process_record_preserves_empty_transcript(
        self, tmp_path: Path
    ) -> None:
        config = _make_config(tmp_path, export_outputs_json=True)

        record = MagicMock(spec=ParsedResponseRecord)
        resp = MagicMock()
        resp.data = TextResponseData(text="")
        type(record).content_responses = PropertyMock(return_value=[resp])
        metadata = MetricRecordMetadata(
            session_num=0,
            request_start_ns=1000000000,
            request_end_ns=2000000000,
            worker_id="worker-1",
            record_processor_id="proc-1",
            benchmark_phase="profiling",
        )

        processor = OutputsJsonRecordProcessor(
            service_id="processor-1",
            run=MagicMock(cfg=config),
        )
        async with aiperf_lifecycle(processor) as proc:
            await proc.observe(
                RecordObserverContext(record=record, metadata=metadata, produced={})
            )

        fragment = orjson.loads(proc.output_file.read_bytes().strip())
        assert fragment["response_text"] == ""

    @pytest.mark.asyncio
    async def test_process_record_captures_metrics_from_producer(
        self, tmp_path: Path
    ) -> None:
        """Allowlisted metrics are captured off ctx.metrics into the fragment, so
        outputs.json does not depend on the records JSONL export (F2)."""
        from aiperf.common.messages.inference_messages import MetricRecordsData

        config = _make_config(tmp_path, export_outputs_json=True)

        record = MagicMock(spec=ParsedResponseRecord)
        resp = MagicMock()
        resp.data.get_text.return_value = "hi"
        type(record).content_responses = PropertyMock(return_value=[resp])

        metadata = MetricRecordMetadata(
            session_num=0,
            request_start_ns=1000000000,
            request_end_ns=2000000000,
            worker_id="worker-1",
            record_processor_id="proc-1",
            benchmark_phase="profiling",
        )
        produced = {
            "metric_records": [
                MetricRecordsData(metadata=metadata, metrics={"output_token_count": 42})
            ]
        }

        processor = OutputsJsonRecordProcessor(
            service_id="processor-1",
            run=MagicMock(cfg=config),
        )
        async with aiperf_lifecycle(processor) as proc:
            await proc.observe(
                RecordObserverContext(
                    record=record, metadata=metadata, produced=produced
                )
            )

        fragment = orjson.loads(proc.output_file.read_bytes().strip())
        assert fragment["metrics"]["output_token_count"] == 42

    @pytest.mark.asyncio
    async def test_process_record_captures_warmup_phase(self, tmp_path: Path) -> None:
        """Warmup records are captured and tagged, so raw export's outputs.json
        covers the same requests as profile_export_raw.jsonl."""
        config = _make_config(tmp_path, export_outputs_json=True)

        record = MagicMock(spec=ParsedResponseRecord)
        resp = MagicMock()
        resp.data.get_text.return_value = "warmup text"
        type(record).content_responses = PropertyMock(return_value=[resp])

        metadata = MetricRecordMetadata(
            session_num=0,
            request_start_ns=1000000000,
            request_end_ns=2000000000,
            worker_id="worker-1",
            record_processor_id="proc-1",
            benchmark_phase="warmup",
        )

        processor = OutputsJsonRecordProcessor(
            service_id="processor-1",
            run=MagicMock(cfg=config),
        )
        async with aiperf_lifecycle(processor) as proc:
            await proc.observe(
                RecordObserverContext(record=record, metadata=metadata, produced={})
            )
            output_file = proc.output_file

        assert output_file.exists()
        fragment = orjson.loads(output_file.read_text().splitlines()[0])
        assert fragment["response_text"] == "warmup text"
        assert fragment["benchmark_phase"] == "warmup"

    @pytest.mark.asyncio
    async def test_process_record_tags_profiling_phase(self, tmp_path: Path) -> None:
        """Profiling records carry the phase too, so the exporter can partition."""
        config = _make_config(tmp_path, export_outputs_json=True)

        record = MagicMock(spec=ParsedResponseRecord)
        resp = MagicMock()
        resp.data.get_text.return_value = "profiling text"
        type(record).content_responses = PropertyMock(return_value=[resp])

        metadata = MetricRecordMetadata(
            session_num=0,
            request_start_ns=1000000000,
            request_end_ns=2000000000,
            worker_id="worker-1",
            record_processor_id="proc-1",
            benchmark_phase="profiling",
        )

        processor = OutputsJsonRecordProcessor(
            service_id="processor-1",
            run=MagicMock(cfg=config),
        )
        async with aiperf_lifecycle(processor) as proc:
            await proc.observe(
                RecordObserverContext(record=record, metadata=metadata, produced={})
            )
            output_file = proc.output_file

        fragment = orjson.loads(output_file.read_text().splitlines()[0])
        assert fragment["benchmark_phase"] == "profiling"

    @pytest.mark.asyncio
    async def test_process_record_null_response_text_when_no_content(
        self, tmp_path: Path
    ) -> None:
        """When content_responses is empty, response_text is None."""
        config = _make_config(tmp_path, export_outputs_json=True)

        record = MagicMock(spec=ParsedResponseRecord)
        type(record).content_responses = PropertyMock(return_value=[])

        metadata = MetricRecordMetadata(
            session_num=0,
            request_start_ns=1000000000,
            request_end_ns=2000000000,
            worker_id="worker-1",
            record_processor_id="proc-1",
            benchmark_phase="profiling",
        )

        processor = OutputsJsonRecordProcessor(
            service_id="processor-1",
            run=MagicMock(cfg=config),
        )
        async with aiperf_lifecycle(processor) as proc:
            await proc.observe(
                RecordObserverContext(record=record, metadata=metadata, produced={})
            )

        # Read the written fragment file and verify response_text is absent (exclude_none=True)
        output_file = proc.output_file
        content = output_file.read_bytes()
        fragment = orjson.loads(content.strip())
        assert "response_text" not in fragment


class TestArtifactsConfigExportOutputsJsonValidation:
    """Tests for ArtifactsConfig export_outputs_json wiring."""

    def test_export_outputs_json_can_be_enabled_with_records_export(self) -> None:
        """export_outputs_json=True is represented directly on ArtifactsConfig."""
        config = ArtifactsConfig(export_outputs_json=True, records=["jsonl"])
        assert config.export_outputs_json is True
