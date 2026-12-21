# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An adapter can declare that its engine streams running totals on every chunk.

The parser then reads the last payload instead of treating several payloads as
several sequences. llama.cpp opts in; the rule itself names no engine, so it is
also exercised with a stub adapter for an engine AIPerf does not know.
"""

from typing import Any, ClassVar

import pytest
from pytest import param

from aiperf.common.models import ParsedResponse, SpecDecodeAcceptanceRecord
from aiperf.plugin.enums import PluginType
from aiperf.records.inference_result_parser import InferenceResultParser
from aiperf.spec_decode._shared import find_spec_decode_payload
from tests.harness import mock_plugin
from tests.unit.spec_decode.test_llamacpp_adapter import TIMINGS_PAYLOAD
from tests.unit.spec_decode.test_vllm_adapter import SUMMARY_PAYLOAD as VLLM_PAYLOAD

TIMINGS_BEFORE_DRAFTING = {
    k: v for k, v in TIMINGS_PAYLOAD.items() if not k.startswith("draft_n")
}


def _timings(drafted: int, accepted: int) -> dict[str, Any]:
    return {**TIMINGS_PAYLOAD, "draft_n": drafted, "draft_n_accepted": accepted}


def _stream(*payloads: dict[str, Any]) -> list[ParsedResponse]:
    """One chunk per payload, then a usage-only chunk."""
    chunks = [
        ParsedResponse(perf_ns=i, spec_decode_stats=payload)
        for i, payload in enumerate(payloads, start=1)
    ]
    chunks.append(
        ParsedResponse(perf_ns=len(chunks) + 1, usage={"completion_tokens": 20})
    )
    return chunks


def _extract(
    responses: list[ParsedResponse], num_choices: int | None = 1
) -> SpecDecodeAcceptanceRecord | None:
    return InferenceResultParser._extract_spec_decode_acceptance(
        responses, num_choices=num_choices
    )


class TestLlamaCppStream:
    @pytest.mark.parametrize(
        "payloads",
        [
            param([_timings(2, 1), _timings(4, 3), _timings(8, 6)], id="every_chunk_drafted"),
            param([TIMINGS_BEFORE_DRAFTING, _timings(4, 3), _timings(8, 6)], id="first_chunk_before_drafting"),
        ],
    )  # fmt: skip
    def test_cumulative_timings_use_last_chunk(
        self, payloads: list[dict[str, Any]]
    ) -> None:
        record = _extract(_stream(*payloads))
        assert record is not None
        assert record.engine == "llamacpp"
        assert record.num_draft_tokens == 8
        assert record.num_accepted_draft_tokens == 6
        assert record.completion_tokens == 20

    def test_stream_that_never_drafted_yields_none(self) -> None:
        assert _extract(_stream(*[TIMINGS_BEFORE_DRAFTING] * 3)) is None

    @pytest.mark.parametrize(
        "num_choices",
        [param(2, id="two"), param(4, id="four"), param(None, id="unknown")],
    )  # fmt: skip
    def test_not_known_to_be_one_sequence_yields_none(
        self, num_choices: int | None
    ) -> None:
        responses = _stream(_timings(2, 1), _timings(8, 6))
        assert _extract(responses, num_choices) is None

    @pytest.mark.parametrize(
        "payloads",
        [
            param([TIMINGS_PAYLOAD, VLLM_PAYLOAD], id="foreign_last"),
            param([VLLM_PAYLOAD, TIMINGS_PAYLOAD], id="foreign_first"),
        ],
    )  # fmt: skip
    def test_payload_of_another_engine_in_stream_yields_none(
        self, payloads: list[dict[str, Any]]
    ) -> None:
        assert _extract(_stream(*payloads)) is None


class _RunningTotalsAdapter:
    """A third-party engine whose stream repeats running totals."""

    collapses_cumulative_stream: ClassVar[bool] = True

    @classmethod
    def can_adapt(cls, responses: list[ParsedResponse]) -> bool:
        return "running_total" in (find_spec_decode_payload(responses) or {})

    @classmethod
    def adapt(cls, responses: list[ParsedResponse]) -> SpecDecodeAcceptanceRecord:
        total = (find_spec_decode_payload(responses) or {})["running_total"]
        return SpecDecodeAcceptanceRecord(
            engine="running_totals",
            draft_acceptance_rate=1.0,
            num_accepted_draft_tokens=total,
            num_draft_tokens=total,
        )


class _OptedOutAdapter(_RunningTotalsAdapter):
    collapses_cumulative_stream: ClassVar[bool] = False


class _PredatesAttributeAdapter:
    """Written before ``collapses_cumulative_stream`` existed."""

    can_adapt = _RunningTotalsAdapter.can_adapt
    adapt = _RunningTotalsAdapter.adapt


class TestAdapterOptIn:
    STREAM = ({"running_total": 3}, {"running_total": 7})

    def test_opted_in_third_party_adapter_uses_last_payload(self) -> None:
        with mock_plugin(
            PluginType.SPEC_DECODE_ADAPTER, "running_totals", _RunningTotalsAdapter
        ):
            record = _extract(_stream(*self.STREAM))
        assert record is not None
        assert record.engine == "running_totals"
        assert record.num_draft_tokens == 7

    @pytest.mark.parametrize(
        "adapter",
        [
            param(_OptedOutAdapter, id="opted_out"),
            param(_PredatesAttributeAdapter, id="attribute_missing"),
        ],
    )  # fmt: skip
    def test_adapter_without_opt_in_reads_only_single_payloads(
        self, adapter: type, caplog: pytest.LogCaptureFixture
    ) -> None:
        with mock_plugin(PluginType.SPEC_DECODE_ADAPTER, "running_totals", adapter):
            assert _extract(_stream(*self.STREAM)) is None
            assert _extract(_stream(self.STREAM[0])) is not None
        # A missing attribute is a valid "no", not an adapter failure to report.
        assert "raised during detection" not in caplog.text
