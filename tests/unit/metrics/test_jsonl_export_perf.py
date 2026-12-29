# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MetricFlags bitmasks, linear display plans, and orjson_scrub_default."""

import decimal
from enum import Flag, auto
from pathlib import Path
from typing import NamedTuple
from unittest.mock import MagicMock, create_autospec, patch

import aiofiles
import numpy as np
import orjson
import pytest
from pydantic import ValidationError
from pytest import param

from aiperf.common.enums import (
    BaseMetricUnit,
    BaseMetricUnitInfo,
    EnergyMetricUnit,
    MetricFlags,
    MetricSizeUnit,
    MetricTimeUnit,
    MetricUnitT,
)
from aiperf.common.exceptions import MetricUnitError
from aiperf.common.finite import orjson_scrub_default, scrub_non_finite
from aiperf.common.mixins.buffered_jsonl_writer_mixin import BufferedJSONLWriterMixin
from aiperf.common.models.record_models import (
    MetricRecordInfo,
    MetricRecordMetadata,
    MetricValue,
)
from aiperf.metrics.base_metric import BaseMetric
from aiperf.metrics.base_record_metric import BaseRecordMetric
from aiperf.metrics.metric_dicts import MetricRecordDict, _resolve_linear_scale
from aiperf.metrics.metric_registry import MetricRegistry
from aiperf.metrics.types.ttft_metric import TTFTMetric


class _SampleWriter(BufferedJSONLWriterMixin[MetricRecordInfo]):
    """Concrete BufferedJSONLWriterMixin subclass for testing."""


class _OtherFlag(Flag):
    """Unrelated Flag enum used to verify type checking on MetricFlags."""

    A = auto()


class _SampleNamedTuple(NamedTuple):
    """NamedTuple exercising tuple-subclass handling in orjson_scrub_default."""

    bad: float
    good: float


def _sample_metadata() -> MetricRecordMetadata:
    return MetricRecordMetadata(
        benchmark_phase="profiling",
        session_num=0,
        x_request_id="r1",
        x_correlation_id="c1",
        request_start_ns=10,
        request_end_ns=20,
        worker_id="w1",
        record_processor_id="rp1",
    )


def test_metric_flags_integer_bitmask_semantics_and_type_guard() -> None:
    """Bitmask operations match Flag semantics and reject unrelated Flag types."""
    combined = MetricFlags.STREAMING_ONLY | MetricFlags.INTERNAL
    assert combined.has_flags(MetricFlags.STREAMING_ONLY)
    assert combined.has_flags(combined)
    assert combined.has_flags(MetricFlags.NONE)
    assert not combined.has_flags(MetricFlags.EXPERIMENTAL)
    assert not combined.has_flags(combined | MetricFlags.EXPERIMENTAL)

    assert combined.has_any_flags(MetricFlags.INTERNAL | MetricFlags.EXPERIMENTAL)
    assert not combined.has_any_flags(MetricFlags.EXPERIMENTAL)
    assert not combined.has_any_flags(MetricFlags.NONE)

    assert combined.missing_flags(MetricFlags.NONE)
    assert combined.missing_flags(MetricFlags.EXPERIMENTAL)
    assert not combined.missing_flags(MetricFlags.INTERNAL)
    assert not combined.missing_flags(MetricFlags.INTERNAL | MetricFlags.EXPERIMENTAL)

    with pytest.raises(TypeError, match="MetricFlags"):
        combined.has_flags(_OtherFlag.A)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="MetricFlags"):
        combined.has_any_flags(_OtherFlag.A)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="MetricFlags"):
        combined.missing_flags(_OtherFlag.A)  # type: ignore[arg-type]


def test_metric_value_preserves_pydantic_extra_fields_and_validation() -> None:
    """MetricValue stays an AIPerfBaseModel, accepting extra JSONL fields and coercing numpy."""
    raw = orjson.dumps(
        {
            "metadata": _sample_metadata().model_dump(mode="json"),
            "metrics": {
                "time_to_first_token": {
                    "value": 12.5,
                    "unit": "ms",
                    "source": "plugin",
                }
            },
        }
    )
    restored = MetricRecordInfo.model_validate_json(raw)
    mv = restored.metrics["time_to_first_token"]
    assert isinstance(mv, MetricValue)
    assert mv.value == 12.5
    assert mv.model_extra == {"source": "plugin"}

    # Non-native numeric values still go through full Pydantic coercion/validation.
    record_dict = MetricRecordDict({"time_to_first_token": np.float32(2_000_000.0)})
    display = record_dict.to_display_dict(MetricRegistry)
    assert display["time_to_first_token"].value == pytest.approx(2.0)
    assert type(display["time_to_first_token"].value) is float

    with pytest.raises(ValidationError):
        MetricRecordDict({"output_sequence_length": "broken"}).to_display_dict(
            MetricRegistry
        )


@pytest.mark.parametrize(
    "payload",
    [
        param(
            {"a": float("nan"), "b": float("inf"), "c": float("-inf"), "d": 1.25},
            id="python-floats",
        ),
        param(
            {
                "f64_nan": np.float64("nan"),
                "f64_ok": np.float64(3.5),
                "f32_inf": np.float32("inf"),
                "i64": np.int64(7),
                "b": np.bool_(True),
            },
            id="numpy-scalars",
        ),
        param(
            {
                "dec_nan": decimal.Decimal("NaN"),
                "dec_ok": decimal.Decimal("2.5"),
                "nt": _SampleNamedTuple(bad=float("nan"), good=1.5),
                "nested": [1, float("nan"), np.float64("-inf"), "nan", True, None],
            },
            id="decimal-namedtuple-and-nested",
        ),
    ],
)  # fmt: skip
def test_orjson_scrub_default_matches_scrub_non_finite_byte_for_byte(
    payload: dict[str, object],
) -> None:
    """orjson.dumps(..., default=orjson_scrub_default) matches scrub_non_finite bytes."""
    expected = orjson.dumps(scrub_non_finite(payload))
    actual = orjson.dumps(payload, default=orjson_scrub_default)
    assert actual == expected


def test_orjson_scrub_default_raises_type_error_for_unserializable_objects() -> None:
    """Non-numeric unserializable objects still raise TypeError."""
    with pytest.raises(TypeError, match="not JSON serializable"):
        orjson_scrub_default(object())


@pytest.mark.parametrize(
    ("src", "dst"),
    [
        param(MetricTimeUnit.NANOSECONDS, MetricTimeUnit.MILLISECONDS, id="ns-to-ms"),
        param(
            MetricTimeUnit.NANOSECONDS, MetricTimeUnit.SECONDS.info, id="ns-to-sec-info"
        ),
        param(
            MetricTimeUnit.NANOSECONDS.info,
            MetricTimeUnit.MILLISECONDS,
            id="ns-info-raises-defers",
        ),
        param(MetricSizeUnit.BYTES, MetricSizeUnit.KILOBYTES, id="B-to-KB"),
        param(
            MetricSizeUnit.MEGABYTES.info,
            MetricSizeUnit.KILOBYTES,
            id="MB-info-to-KB",
        ),
        param(
            MetricTimeUnit.NANOSECONDS,
            MetricSizeUnit.BYTES,
            id="cross-family-defers",
        ),
    ],
)  # fmt: skip
def test_resolve_linear_scale_matches_convert_to_semantics(
    src: MetricUnitT, dst: MetricUnitT
) -> None:
    """_resolve_linear_scale matches convert_to exactly and returns None when convert_to raises."""
    factor = _resolve_linear_scale(src, dst)
    try:
        expected = src.convert_to(dst, 15_000_000)
    except MetricUnitError:
        assert factor is None
    else:
        assert factor is not None
        assert 15_000_000 * factor == expected


def test_to_display_dict_time_size_filtering_and_dynamic_attribute_mutation() -> None:
    """to_display_dict handles time/size conversions, visibility flags, and dynamic class updates."""
    record_dict = MetricRecordDict(
        {
            "time_to_first_token": 15_000_000,
            "inter_chunk_latency": [1_000_000, 2_500_000, 3_750_000],
            "http_req_data_sent": 2048,
        }
    )
    display = record_dict.to_display_dict(MetricRegistry, show_internal=True)
    assert display[
        "time_to_first_token"
    ].value == MetricTimeUnit.NANOSECONDS.convert_to(
        MetricTimeUnit.MILLISECONDS, 15_000_000
    )
    assert display["inter_chunk_latency"].value == [
        MetricTimeUnit.NANOSECONDS.convert_to(MetricTimeUnit.MILLISECONDS, v)
        for v in [1_000_000, 2_500_000, 3_750_000]
    ]
    assert display["http_req_data_sent"].value == MetricSizeUnit.BYTES.convert_to(
        MetricSizeUnit.KILOBYTES, 2048
    )

    class _DynamicMetric(BaseRecordMetric[float]):
        __is_abstract__ = True
        tag = "dynamic_test_metric"
        header = "Dynamic"
        unit = MetricTimeUnit.NANOSECONDS
        display_unit = MetricTimeUnit.MILLISECONDS
        flags = MetricFlags.INTERNAL

        def _parse_record(self, record: object, record_metrics: object) -> float:
            return 0.0

    fake_reg = MagicMock()
    fake_reg.get_class.return_value = _DynamicMetric

    # INTERNAL metric hidden by default, shown when show_internal=True.
    assert (
        MetricRecordDict({"dynamic_test_metric": 2_000_000}).to_display_dict(
            fake_reg, show_internal=False
        )
        == {}
    )
    shown = MetricRecordDict({"dynamic_test_metric": 2_000_000}).to_display_dict(
        fake_reg, show_internal=True
    )
    assert shown["dynamic_test_metric"].value == 2.0
    assert shown["dynamic_test_metric"].unit == "ms"

    # Mutating class attributes must not serve stale cached plans.
    _DynamicMetric.display_unit = MetricTimeUnit.MICROSECONDS
    updated = MetricRecordDict({"dynamic_test_metric": 2_000_000}).to_display_dict(
        fake_reg, show_internal=True
    )
    assert updated["dynamic_test_metric"].value == 2000.0
    assert updated["dynamic_test_metric"].unit == "us"

    _DynamicMetric.flags = MetricFlags.NO_INDIVIDUAL_RECORDS
    assert (
        MetricRecordDict({"dynamic_test_metric": 2_000_000}).to_display_dict(
            fake_reg, show_internal=True
        )
        == {}
    )


def test_to_display_dict_handles_mock_spec_type_and_unit_error_fallback() -> None:
    """Mock spoofing isinstance(..., type) and incompatible units fall back cleanly."""
    mock_cls = MagicMock()
    mock_cls.__class__ = type  # type: ignore[assignment]
    mock_cls.has_flags.return_value = False
    mock_cls.unit = MetricTimeUnit.NANOSECONDS.info
    mock_cls.display_unit = MetricTimeUnit.MILLISECONDS

    fake_reg = MagicMock()
    fake_reg.get_class.return_value = mock_cls

    # MetricTimeUnitInfo.convert_to raises MetricUnitError -> warns and keeps raw value.
    res = MetricRecordDict({"m": 15_000_000}).to_display_dict(fake_reg)
    assert res["m"].value == 15_000_000
    assert res["m"].unit == "ms"

    # Updating mock return value takes effect immediately (never cached).
    mock_cls.has_flags.return_value = True
    assert MetricRecordDict({"m": 15_000_000}).to_display_dict(fake_reg) == {}


def test_to_display_dict_handles_autospec_units_delegated_has_flags_and_str_subclass() -> (
    None
):
    """Autospecced units, delegated has_flags, and str-subclass units bypass fast caches safely."""

    class _UnitStrSubclass(str):
        pass

    class _CustomStrUnit(BaseMetricUnitInfo):
        def __str__(self) -> str:
            return _UnitStrSubclass(self.tag)

    class _HiddenMetric(BaseRecordMetric[float]):
        __is_abstract__ = True
        tag = "hidden_delegate_target"
        header = "Hidden"
        unit = MetricTimeUnit.MILLISECONDS
        flags = MetricFlags.INTERNAL

        def _parse_record(self, record: object, record_metrics: object) -> float:
            return 0.0

    class _DelegatedHasFlagsMetric(BaseRecordMetric[float]):
        __is_abstract__ = True
        tag = "delegated_flags_metric"
        header = "Delegated"
        unit = MetricTimeUnit.MILLISECONDS
        flags = MetricFlags.NONE
        has_flags = _HiddenMetric.has_flags

        def _parse_record(self, record: object, record_metrics: object) -> float:
            return 0.0

    class _StrSubclassUnitMetric(BaseRecordMetric[float]):
        __is_abstract__ = True
        tag = "str_subclass_unit"
        header = "StrSubclass"
        unit = _CustomStrUnit(tag="custom")
        display_unit = None
        flags = MetricFlags.NONE

        def _parse_record(self, record: object, record_metrics: object) -> float:
            return 0.0

    # 1. Autospecced TTFTMetric and spec-mocked BaseMetricUnit members must not crash.
    autospec_cls = create_autospec(TTFTMetric)
    autospec_cls.has_flags.return_value = False
    autospec_cls.unit.__str__.return_value = "ns"
    autospec_cls.display_unit.__str__.return_value = "ms"
    autospec_cls.display_unit.__len__.return_value = 2
    autospec_cls.unit.convert_to.return_value = 2.0

    spec_enum_cls = MagicMock()
    spec_enum_cls.has_flags.return_value = False
    spec_enum_cls.unit = MagicMock(spec=MetricTimeUnit)
    spec_enum_cls.unit.__str__.return_value = "ns"
    spec_enum_cls.display_unit = None

    spec_member_cls = MagicMock()
    spec_member_cls.has_flags.return_value = False
    spec_member_cls.unit = MagicMock(spec=MetricTimeUnit.NANOSECONDS)
    spec_member_cls.unit.__str__.return_value = "ns"
    spec_member_cls.display_unit = MagicMock(spec=MetricTimeUnit.MILLISECONDS)
    spec_member_cls.display_unit.__str__.return_value = "ms"
    spec_member_cls.display_unit.__len__.return_value = 2
    spec_member_cls.unit.convert_to.return_value = 3.0

    mapping = {
        "autospec_ttft": autospec_cls,
        "spec_enum": spec_enum_cls,
        "spec_member": spec_member_cls,
        "delegated": _DelegatedHasFlagsMetric,
        "str_sub": _StrSubclassUnitMetric,
    }
    reg = MagicMock()
    reg.get_class.side_effect = mapping.__getitem__

    out = MetricRecordDict(
        {
            "autospec_ttft": 2_000_000.0,
            "spec_enum": 4.0,
            "spec_member": 3_000_000.0,
            "delegated": 1.0,
            "str_sub": 5.0,
        }
    ).to_display_dict(reg)
    assert out["autospec_ttft"].value == 2.0
    assert out["autospec_ttft"].unit == "ms"
    assert out["spec_enum"].value == 4.0
    assert out["spec_enum"].unit == "ns"
    assert out["spec_member"].value == 3.0
    assert out["spec_member"].unit == "ms"
    # Delegated has_flags resolves against _HiddenMetric (INTERNAL) and filters out.
    assert "delegated" not in out
    # str subclass unit label is coerced to exact str via Pydantic fallback.
    assert out["str_sub"].unit == "custom"
    assert type(out["str_sub"].unit) is str


def test_to_display_dict_reflects_unit_info_mutation_and_metric_value_schema() -> None:
    """Direct unit plan resolution reflects unit metadata changes and matches MetricValue schema."""
    assert set(MetricValue.model_fields) == {"value", "unit"}

    orig = MetricSizeUnit.BYTES.info.num_bytes
    try:
        MetricSizeUnit.BYTES.info.num_bytes = 2
        mutated = MetricRecordDict({"http_req_data_sent": 2048}).to_display_dict(
            MetricRegistry, show_internal=True
        )
        assert mutated["http_req_data_sent"].value == 4.0
    finally:
        MetricSizeUnit.BYTES.info.num_bytes = orig

    restored = MetricRecordDict({"http_req_data_sent": 2048}).to_display_dict(
        MetricRegistry, show_internal=True
    )
    assert restored["http_req_data_sent"].value == 2.0


def test_display_plan_cache_distinguishes_case_insensitive_and_cross_enum_units() -> (
    None
):
    """mJ vs MJ and cross-enum colliding tags never poison each other's cached plan."""

    class _MilliToJoule(BaseRecordMetric[float]):
        __is_abstract__ = True
        tag = "m_mj"
        header = "mJ"
        unit = EnergyMetricUnit.MILLIJOULE
        display_unit = EnergyMetricUnit.JOULE
        flags = MetricFlags.NONE

        def _parse_record(self, record: object, record_metrics: object) -> float:
            return 0.0

    class _MegaToJoule(BaseRecordMetric[float]):
        __is_abstract__ = True
        tag = "m_MJ"
        header = "MJ"
        unit = EnergyMetricUnit.MEGAJOULE
        display_unit = EnergyMetricUnit.JOULE
        flags = MetricFlags.NONE

        def _parse_record(self, record: object, record_metrics: object) -> float:
            return 0.0

    class _MilliOnly(BaseRecordMetric[float]):
        __is_abstract__ = True
        tag = "only_mj"
        header = "mJ"
        unit = EnergyMetricUnit.MILLIJOULE
        display_unit = None
        flags = MetricFlags.NONE

        def _parse_record(self, record: object, record_metrics: object) -> float:
            return 0.0

    class _MegaOnly(BaseRecordMetric[float]):
        __is_abstract__ = True
        tag = "only_MJ"
        header = "MJ"
        unit = EnergyMetricUnit.MEGAJOULE
        display_unit = None
        flags = MetricFlags.NONE

        def _parse_record(self, record: object, record_metrics: object) -> float:
            return 0.0

    class _CustomBitUnit(BaseMetricUnit):
        BITS = BaseMetricUnitInfo(tag="b")

    class _CustomBitMetric(BaseRecordMetric[float]):
        __is_abstract__ = True
        tag = "custom_bits"
        header = "Bits"
        unit = _CustomBitUnit.BITS
        display_unit = MetricSizeUnit.KILOBYTES
        flags = MetricFlags.NONE

        def _parse_record(self, record: object, record_metrics: object) -> float:
            return 0.0

    class _BytesMetric(BaseRecordMetric[float]):
        __is_abstract__ = True
        tag = "real_bytes"
        header = "Bytes"
        unit = MetricSizeUnit.BYTES
        display_unit = MetricSizeUnit.KILOBYTES
        flags = MetricFlags.NONE

        def _parse_record(self, record: object, record_metrics: object) -> float:
            return 0.0

    mapping = {
        "m_mj": _MilliToJoule,
        "m_MJ": _MegaToJoule,
        "only_mj": _MilliOnly,
        "only_MJ": _MegaOnly,
        "real_bytes": _BytesMetric,
        "custom_bits": _CustomBitMetric,
    }
    reg = MagicMock()
    reg.get_class.side_effect = mapping.__getitem__

    # Both orders for mJ vs MJ conversion and display labels.
    fwd = MetricRecordDict(
        {"m_mj": 1.0, "m_MJ": 1.0, "only_mj": 7.0, "only_MJ": 7.0}
    ).to_display_dict(reg)
    rev = MetricRecordDict(
        {"m_MJ": 1.0, "m_mj": 1.0, "only_MJ": 7.0, "only_mj": 7.0}
    ).to_display_dict(reg)
    for out in (fwd, rev):
        assert out["m_mj"].value == pytest.approx(0.001)
        assert out["m_MJ"].value == pytest.approx(1_000_000.0)
        assert out["only_mj"].unit == "mJ"
        assert out["only_MJ"].unit == "MJ"

    # Cross-enum collision: BYTES ("B") -> KB must not apply to _CustomBitUnit.BITS ("b").
    cross = MetricRecordDict(
        {"real_bytes": 2048.0, "custom_bits": 2048.0}
    ).to_display_dict(reg)
    assert cross["real_bytes"].value == 2.0
    assert cross["custom_bits"].value == 2048.0


def test_to_display_dict_filters_before_unit_access_respects_patch_and_copies_lists() -> (
    None
):
    """Filtered metrics never read .unit, patched has_flags works, and lists stay isolated/coerced."""

    class _FilteredNoUnit(BaseRecordMetric[float]):
        __is_abstract__ = True
        tag = "filtered_no_unit"
        header = "Filtered"
        flags = MetricFlags.INTERNAL

        def _parse_record(self, record: object, record_metrics: object) -> float:
            return 0.0

    class _UnconvertedListMetric(BaseRecordMetric[list[float]]):
        __is_abstract__ = True
        tag = "raw_list"
        header = "Raw List"
        unit = MetricTimeUnit.MILLISECONDS
        display_unit = None
        flags = MetricFlags.NONE

        def _parse_record(self, record: object, record_metrics: object) -> list[float]:
            return []

    mapping = {"filtered_no_unit": _FilteredNoUnit, "raw_list": _UnconvertedListMetric}
    reg = MagicMock()
    reg.get_class.side_effect = mapping.__getitem__

    # Filtered metric without .unit must not raise AttributeError.
    assert MetricRecordDict({"filtered_no_unit": 1.0}).to_display_dict(reg) == {}

    # Patching BaseMetric.has_flags must take effect immediately.
    with patch.object(BaseMetric, "has_flags", return_value=True):
        assert MetricRecordDict({"raw_list": [1.0, 2.0]}).to_display_dict(reg) == {}

    # Unconverted list must be copied (not aliased) and mixed int/float list coerced to float.
    src_list = [1.0, 2.0]
    out = MetricRecordDict({"raw_list": src_list}).to_display_dict(reg)
    assert out["raw_list"].value == [1.0, 2.0]
    assert out["raw_list"].value is not src_list

    mixed_out = MetricRecordDict({"raw_list": [1, 2.5]}).to_display_dict(reg)
    assert mixed_out["raw_list"].value == [1.0, 2.5]
    assert all(type(v) is float for v in mixed_out["raw_list"].value)


@pytest.mark.asyncio
async def test_buffered_jsonl_writer_scrubs_non_finite_values(tmp_path: Path) -> None:
    """BufferedJSONLWriterMixin writes JSON null for NaN/Inf via orjson_scrub_default."""
    out = tmp_path / "records.jsonl"
    writer = _SampleWriter(output_file=out, batch_size=1)
    await writer.initialize()
    await writer.start()
    try:
        info = MetricRecordInfo(
            metadata=_sample_metadata(),
            metrics={
                "bad": MetricValue(value=float("nan"), unit="ms"),
                "inf": MetricValue(value=float("inf"), unit="ms"),
                "np_val": MetricValue(value=np.float32(1.25), unit="ms"),
                "ok": MetricValue(value=4.5, unit="ms"),
            },
        )
        await writer.buffered_write(info)
    finally:
        await writer.stop()

    async with aiofiles.open(out, "rb") as f:
        raw_bytes = await f.read()
    parsed = orjson.loads(raw_bytes.strip())
    assert parsed["metrics"]["bad"]["value"] is None
    assert parsed["metrics"]["inf"]["value"] is None
    assert parsed["metrics"]["np_val"]["value"] == 1.25
    assert parsed["metrics"]["ok"]["value"] == 4.5
