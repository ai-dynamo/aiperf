# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The planned agent-workload record columns are typed on the records reader.

The native records writer (the ``results`` crate's records module,
``AgentRecordColumns``) flattens nine optional agent columns into each row's
metadata and omits the unset ones. ``aiperf plot`` reads those rows through
``MetricRecordInfo``, so the columns must decode as typed fields rather than
as untyped extras.
"""

from pathlib import Path

import orjson
import pytest
from pydantic import ValidationError

from aiperf.common.models.record_models import MetricRecordInfo, MetricRecordMetadata
from aiperf.plot.core.data_loader import DataLoader

AGENT_COLUMNS = {
    "agent_request_class": "compaction",
    "compaction_operation_id": "tree-3/compaction-1",
    "compaction_attempt": 2,
    "compaction_expected_effect": "apply_once",
    "input_trigger": "tool_results",
    "tool_classes": ["read", "edit"],
    "planned_input_tokens": 4096,
    "predecessor_failed": False,
    "cancelled_by_plan": True,
}


def _metadata(**extra: object) -> dict:
    return {
        "session_num": 0,
        "conversation_id": "tree-3",
        "turn_index": 4,
        "request_start_ns": 1_000,
        "request_end_ns": 2_000,
        "worker_id": "worker-0",
        "record_processor_id": "records-0",
        "benchmark_phase": "profiling",
        **extra,
    }


def _row(**extra: object) -> bytes:
    return orjson.dumps(
        {
            "metadata": _metadata(**extra),
            "metrics": {"request_latency": {"value": 1.0, "unit": "ms"}},
        }
    )


def test_every_agent_column_is_a_declared_field() -> None:
    assert set(AGENT_COLUMNS) <= set(MetricRecordMetadata.model_fields)


def test_agent_columns_decode_typed_not_as_extras() -> None:
    record = MetricRecordInfo.model_validate_json(_row(**AGENT_COLUMNS))
    metadata = record.metadata
    for name, value in AGENT_COLUMNS.items():
        assert getattr(metadata, name) == value, name
    assert not set(AGENT_COLUMNS) & set(metadata.model_extra or {})


def test_absent_agent_columns_default_to_none() -> None:
    metadata = MetricRecordInfo.model_validate_json(_row()).metadata
    for name in AGENT_COLUMNS:
        assert getattr(metadata, name) is None, name


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("compaction_attempt", -1),
        ("planned_input_tokens", -1),
        ("tool_classes", "read"),
        ("cancelled_by_plan", "maybe"),
    ],
)
def test_malformed_agent_columns_are_refused(name: str, value: object) -> None:
    with pytest.raises(ValidationError, match=name):
        MetricRecordInfo.model_validate_json(_row(**{name: value}))


def test_plot_loader_carries_the_agent_columns(tmp_path: Path) -> None:
    path = tmp_path / "profile_export.jsonl"
    path.write_bytes(_row(**AGENT_COLUMNS) + b"\n" + _row() + b"\n")
    frame = DataLoader()._load_jsonl(path)
    assert frame.loc[0, "agent_request_class"] == "compaction"
    assert frame.loc[0, "tool_classes"] == ["read", "edit"]
    assert frame.loc[0, "planned_input_tokens"] == 4096
    assert bool(frame.loc[0, "cancelled_by_plan"]) is True
    assert frame.loc[1, "agent_request_class"] is None
