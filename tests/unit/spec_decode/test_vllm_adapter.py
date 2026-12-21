# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the vLLM per-request spec-decode adapter.

Covers the engine-neutral ``SpecDecodeAcceptanceRecord`` filled from vLLM's
root ``metrics.speculative_decoding`` payload across the shapes the ticket calls
out: present, absent, zero-step, and fully-rejected, in both streaming and
non-streaming layouts, plus the detailed per-step arrays and malformed
degradation. The adapter adapts a zero-step payload faithfully; it is
``InferenceResultParser``, not the adapter, that drops the resulting record.

The sample payloads mirror the wire format from vLLM PR
https://github.com/vllm-project/vllm/pull/48915: ``acceptance_histogram`` is a
dense ``list[int]`` (index j -> step count, length num_spec_tokens + 1).
"""

from collections.abc import Callable
from typing import Any, ClassVar

import pytest
from pydantic import ValidationError
from pytest import param

from aiperf.common.models import ParsedResponse, SpecDecodeAcceptanceRecord
from aiperf.spec_decode.vllm_adapter import VLLMSpecDecodeAdapter

# A representative vLLM ``summary`` payload. The dense acceptance_histogram
# [39, 1, 0, 3] means 39 steps accepted 0 drafts, 1 accepted 1, 3 accepted 3:
#   num_spec_steps      = 39 + 1 + 0 + 3         = 43
#   num_accepted_draft  = 0*39 + 1*1 + 2*0 + 3*3 = 10
#   mean_acceptance_len = 1 + 10 / 43            = 1.2325...
#   draft_acceptance    = 10 / 129               = 0.0775...
SUMMARY_PAYLOAD: dict[str, Any] = {
    "mean_acceptance_length": 1.2325581395348837,
    "draft_acceptance_rate": 0.07751937984496124,
    "acceptance_histogram": [39, 1, 0, 3],
    "num_spec_steps": 43,
    "num_accepted_draft_tokens": 10,
    "num_draft_tokens": 129,
    "num_spec_tokens": 3,
}

# A self-consistent ``detailed`` payload: 4 steps, accepted [0,1,3,0] -> dense
# histogram [2, 1, 0, 1] and 4 accepted; drafted [3,3,3,3] -> 12 proposed.
DETAILED_PAYLOAD: dict[str, Any] = {
    "mean_acceptance_length": 2.0,
    "draft_acceptance_rate": 4 / 12,
    "acceptance_histogram": [2, 1, 0, 1],
    "num_spec_steps": 4,
    "num_accepted_draft_tokens": 4,
    "num_draft_tokens": 12,
    "num_spec_tokens": 3,
    "per_step_accepted": [0, 1, 3, 0],
    "per_step_drafted": [3, 3, 3, 3],
}


# What vLLM sends for a request that never ran a verify step, e.g. max_tokens: 1.
ZERO_STEP_PAYLOAD: dict[str, Any] = {
    "mean_acceptance_length": 1.0,
    "draft_acceptance_rate": 0.0,
    "acceptance_histogram": [0, 0, 0, 0],
    "num_spec_steps": 0,
    "num_accepted_draft_tokens": 0,
    "num_draft_tokens": 0,
    "num_spec_tokens": 3,
}


def _response(
    *,
    spec_decode_stats: dict[str, Any] | None = None,
    usage: dict[str, Any] | None = None,
) -> ParsedResponse:
    """Build a ParsedResponse carrying only the fields under test."""
    return ParsedResponse(
        perf_ns=123,
        usage=usage,
        spec_decode_stats=spec_decode_stats,
    )


def _non_streaming(payload: dict[str, Any]) -> list[ParsedResponse]:
    """Single response carrying both the stats and usage (non-streaming)."""
    return [_response(spec_decode_stats=payload, usage={"completion_tokens": 50})]


def _streaming(payload: dict[str, Any]) -> list[ParsedResponse]:
    """Streaming layout: content chunk, then the trailing usage chunk.

    Mirrors vLLM: the ``metrics.speculative_decoding`` payload and the usage both
    ride the trailing ``include_usage`` chunk (empty choices) at the response
    root.
    """
    return [
        _response(),
        _response(spec_decode_stats=payload, usage={"completion_tokens": 50}),
    ]


class TestVLLMSpecDecodeAdapter:
    @pytest.mark.parametrize(
        "payload, verified, per_step",
        [
            param(SUMMARY_PAYLOAD, 97, None, id="summary"),
            param(DETAILED_PAYLOAD, 7, [1, 2, 3, 1], id="detailed"),
        ],
    )  # fmt: skip
    def test_adapt_preserves_verified_counts(
        self, payload: dict[str, Any], verified: int, per_step: list[int] | None
    ) -> None:
        stats = {**payload, "num_verified_draft_tokens": verified}
        if per_step is not None:
            stats["per_step_verified"] = per_step
        record = VLLMSpecDecodeAdapter.adapt(_streaming(stats))
        assert record is not None
        assert record.num_verified_draft_tokens == verified
        assert record.per_step_verified == per_step
        assert record.num_draft_tokens == payload["num_draft_tokens"]
        assert record.draft_acceptance_rate == payload["draft_acceptance_rate"]

    @pytest.mark.parametrize(
        "make_responses",
        [
            param(_non_streaming, id="non_streaming"),
            param(_streaming, id="streaming"),
        ],
    )  # fmt: skip
    def test_adapt_summary_payload_fills_record(
        self, make_responses: Callable[[dict[str, Any]], list[ParsedResponse]]
    ) -> None:
        responses = make_responses(SUMMARY_PAYLOAD)

        assert VLLMSpecDecodeAdapter.can_adapt(responses) is True
        record = VLLMSpecDecodeAdapter.adapt(responses)

        assert record is not None
        assert record.engine == "vllm"
        assert record.mean_acceptance_length == pytest.approx(1.2325581395348837)
        assert record.draft_acceptance_rate == pytest.approx(0.07751937984496124)
        # Index 2 is absent because the neutral record stays sparse: engines
        # may report any bucket layout, so zero counts carry no information.
        assert record.acceptance_histogram == {0: 39, 1: 1, 3: 3}
        assert record.num_spec_steps == 43
        assert record.num_accepted_draft_tokens == 10
        assert record.num_draft_tokens == 129
        assert record.num_spec_tokens == 3
        # completion_tokens is copied from the response usage, not the payload.
        assert record.completion_tokens == 50
        # summary level carries no per-step arrays.
        assert record.per_step_accepted is None
        assert record.per_step_drafted is None

    @pytest.mark.parametrize(
        "responses",
        [
            param([], id="no_responses"),
            param([_response()], id="response_without_stats"),
            param(
                [_response(usage={"completion_tokens": 5})],
                id="usage_only_no_stats",
            ),
            param([_response(spec_decode_stats={})], id="empty_stats_dict"),
            param(
                # A payload present but NOT vLLM-shaped (e.g. another engine's
                # histogram key): the signature check must reject it so this
                # adapter defers rather than greedily claiming it.
                [
                    _response(
                        spec_decode_stats={
                            "spec_correct_drafts_histogram": {"0": 5},
                            "steps": 5,
                        }
                    )
                ],
                id="non_vllm_shaped_payload",
            ),
        ],
    )  # fmt: skip
    def test_adapt_absent_or_unrecognized_payload_yields_no_record(
        self, responses: list[ParsedResponse]
    ) -> None:
        """No field, or a non-vLLM payload: can_adapt False, adapt None."""
        assert VLLMSpecDecodeAdapter.can_adapt(responses) is False
        assert VLLMSpecDecodeAdapter.adapt(responses) is None

    def test_adapt_zero_step_payload_fills_record(self) -> None:
        """No verify steps: empty histogram, mean 1.0, rate 0.0 (server-computed).

        Adapter-level only: ``InferenceResultParser`` drops a zero-step record,
        so it never reaches the metrics.
        """
        record = VLLMSpecDecodeAdapter.adapt(_non_streaming(ZERO_STEP_PAYLOAD))

        assert record is not None
        assert record.mean_acceptance_length == 1.0
        assert record.draft_acceptance_rate == 0.0
        assert record.acceptance_histogram == {}
        assert record.num_spec_steps == 0
        assert record.num_accepted_draft_tokens == 0
        assert record.num_draft_tokens == 0

    def test_adapt_fully_rejected_payload_fills_record(self) -> None:
        """Every draft rejected: all steps land in the j=0 bucket, mean 1.0."""
        payload = {
            "mean_acceptance_length": 1.0,
            "draft_acceptance_rate": 0.0,
            "acceptance_histogram": [20, 0, 0, 0],
            "num_spec_steps": 20,
            "num_accepted_draft_tokens": 0,
            "num_draft_tokens": 60,
            "num_spec_tokens": 3,
        }
        record = VLLMSpecDecodeAdapter.adapt(_non_streaming(payload))

        assert record is not None
        assert record.acceptance_histogram == {0: 20}
        assert record.num_spec_steps == 20
        assert record.num_accepted_draft_tokens == 0
        assert record.num_draft_tokens == 60
        assert record.draft_acceptance_rate == 0.0

    def test_adapt_detailed_payload_carries_per_step_arrays(self) -> None:
        record = VLLMSpecDecodeAdapter.adapt(_non_streaming(DETAILED_PAYLOAD))

        assert record is not None
        assert record.per_step_accepted == [0, 1, 3, 0]
        assert record.per_step_drafted == [3, 3, 3, 3]

    @pytest.mark.parametrize(
        "bad_payload",
        [
            # Per-step arrays that don't reconcile with the aggregates.
            param(
                {**DETAILED_PAYLOAD, "per_step_accepted": [0, 1, 3]},
                id="per_step_accepted_wrong_length",
            ),
            param(
                {**DETAILED_PAYLOAD, "per_step_accepted": [0, 1, 3, 1]},
                id="per_step_accepted_wrong_sum",
            ),
            param(
                {**DETAILED_PAYLOAD, "per_step_drafted": [3, 3, 3, 4]},
                id="per_step_drafted_wrong_sum",
            ),
            param(
                # sums still reconcile (12), but step 2 accepted 3 > drafted 2
                {**DETAILED_PAYLOAD, "per_step_drafted": [3, 3, 2, 4]},
                id="step_accepted_exceeds_drafted",
            ),
        ],
    )  # fmt: skip
    def test_adapt_inconsistent_per_step_payload_degrades_to_none(
        self, bad_payload: dict[str, Any]
    ) -> None:
        """Detailed arrays that contradict the aggregates fail the record's
        per-step invariants; the adapter degrades to None."""
        responses = [_response(spec_decode_stats=bad_payload)]
        assert VLLMSpecDecodeAdapter.can_adapt(responses) is True
        assert VLLMSpecDecodeAdapter.adapt(responses) is None

    def test_adapt_missing_num_spec_tokens_is_optional(self) -> None:
        payload = {k: v for k, v in SUMMARY_PAYLOAD.items() if k != "num_spec_tokens"}
        record = VLLMSpecDecodeAdapter.adapt(_non_streaming(payload))

        assert record is not None
        assert record.num_spec_tokens is None

    def test_adapt_no_usage_leaves_completion_tokens_none(self) -> None:
        responses = [_response(spec_decode_stats=SUMMARY_PAYLOAD)]
        record = VLLMSpecDecodeAdapter.adapt(responses)

        assert record is not None
        assert record.completion_tokens is None

    @pytest.mark.parametrize(
        "bad_payload",
        [
            # Signature keys present (so can_adapt matches) but the rest of the
            # required body is missing.
            param(
                {
                    "acceptance_histogram": [0, 1],
                    "num_spec_steps": 1,
                    "mean_acceptance_length": 2.0,
                },
                id="signature_only_missing_rest",
            ),
            param(
                {**SUMMARY_PAYLOAD, "acceptance_histogram": [39, 1, "x", 3]},
                id="non_integer_histogram_element",
            ),
            param(
                # A dict is the pre-rework wire shape; the current list-based
                # parser must reject it rather than emit a garbled record.
                {**SUMMARY_PAYLOAD, "acceptance_histogram": {"0": 39, "1": 1, "3": 3}},
                id="histogram_dict_not_list",
            ),
            param(
                # A str is iterable, so without an explicit type check enumerate
                # would build a bucket per character.
                {**SUMMARY_PAYLOAD, "acceptance_histogram": "303"},
                id="histogram_str_not_list",
            ),
            param(
                {**SUMMARY_PAYLOAD, "acceptance_histogram": 5},
                id="histogram_int_not_list",
            ),
            param(
                {**SUMMARY_PAYLOAD, "acceptance_histogram": None},
                id="histogram_none_not_list",
            ),
            param(
                # Falsey malformed elements must not slip through the
                # zero-bucket filter and yield a valid-looking record.
                {**SUMMARY_PAYLOAD, "acceptance_histogram": [39, 1, None, 3]},
                id="histogram_falsey_none_element",
            ),
            param(
                {**SUMMARY_PAYLOAD, "acceptance_histogram": [39, 1, False, 3]},
                id="histogram_falsey_bool_element",
            ),
            param(
                {**SUMMARY_PAYLOAD, "acceptance_histogram": [39, 1, 0.0, 3]},
                id="histogram_falsey_float_element",
            ),
            param(
                # Truthy but coerces to zero -- would land a 0 bucket in a map
                # that promises zero buckets are omitted.
                {**SUMMARY_PAYLOAD, "acceptance_histogram": [39, 1, "0", 3]},
                id="histogram_str_zero_element",
            ),
            param(
                # Length must be num_spec_tokens + 1; a longer list puts a
                # bucket at j > k, which is impossible yet satisfies every
                # arithmetic invariant the record checks.
                {
                    **SUMMARY_PAYLOAD,
                    "acceptance_histogram": [0, 0, 0, 0, 1],
                    "num_spec_steps": 1,
                    "num_accepted_draft_tokens": 4,
                },
                id="histogram_longer_than_num_spec_tokens",
            ),
            param(
                {**SUMMARY_PAYLOAD, "mean_acceptance_length": None},
                id="null_mean_acceptance_length",
            ),
            param(
                {**SUMMARY_PAYLOAD, "num_spec_steps": None},
                id="null_num_spec_steps",
            ),
            param(
                {**SUMMARY_PAYLOAD, "acceptance_histogram": [39, 1, 3]},
                id="histogram_shorter_than_num_spec_tokens",
            ),
        ],
    )  # fmt: skip
    def test_adapt_malformed_payload_degrades_to_none(
        self, bad_payload: dict[str, Any]
    ) -> None:
        """A signature-matching but broken payload must not raise -- no record."""
        responses = [_response(spec_decode_stats=bad_payload)]
        # can_adapt matches the vLLM signature; adapt must swallow the bad shape.
        assert VLLMSpecDecodeAdapter.can_adapt(responses) is True
        assert VLLMSpecDecodeAdapter.adapt(responses) is None

    def test_adapt_last_payload_wins_across_chunks(self) -> None:
        """If more than one chunk carried stats, the last is authoritative."""
        first = {**SUMMARY_PAYLOAD, "num_spec_steps": 1}
        responses = [
            _response(spec_decode_stats=first),
            _response(spec_decode_stats=SUMMARY_PAYLOAD),
        ]
        record = VLLMSpecDecodeAdapter.adapt(responses)

        assert record is not None
        assert record.num_spec_steps == 43

    def test_adapt_negative_count_payload_degrades_to_none(self) -> None:
        """A signature-matching payload with a negative count is rejected by the
        record's ge=0 constraints, and the adapter degrades to None."""
        bad = {**SUMMARY_PAYLOAD, "acceptance_histogram": [-1, 1, 0, 3]}
        responses = [_response(spec_decode_stats=bad)]
        assert VLLMSpecDecodeAdapter.can_adapt(responses) is True
        assert VLLMSpecDecodeAdapter.adapt(responses) is None

    @pytest.mark.parametrize(
        "bad_payload",
        [
            # All keys present, valid types, non-negative -- but the aggregates
            # contradict each other, so the record's invariants reject them.
            param({**SUMMARY_PAYLOAD, "num_spec_steps": 99}, id="histogram_sum_mismatch"),
            param({**SUMMARY_PAYLOAD, "num_accepted_draft_tokens": 11}, id="weighted_sum_mismatch"),
            param({**SUMMARY_PAYLOAD, "num_draft_tokens": 5}, id="accepted_exceeds_drafted"),
            param({**SUMMARY_PAYLOAD, "num_verified_draft_tokens": 9}, id="accepted_exceeds_verified"),
            param({**SUMMARY_PAYLOAD, "num_verified_draft_tokens": 130}, id="verified_exceeds_drafted"),
        ],
    )  # fmt: skip
    def test_adapt_inconsistent_aggregate_payload_degrades_to_none(
        self, bad_payload: dict[str, Any]
    ) -> None:
        """Contradictory (but non-negative) aggregates fail the record's integer
        invariants; the adapter degrades to None rather than emit a bad record."""
        responses = [_response(spec_decode_stats=bad_payload)]
        assert VLLMSpecDecodeAdapter.can_adapt(responses) is True
        assert VLLMSpecDecodeAdapter.adapt(responses) is None


class TestRecordConstraints:
    """The record rejects negative counts (ge=0), including inside containers."""

    def _valid_kwargs(self) -> dict[str, Any]:
        return {
            "engine": "vllm",
            "mean_acceptance_length": 1.0,
            "draft_acceptance_rate": 0.0,
            "acceptance_histogram": {0: 1},
            "num_accepted_draft_tokens": 0,
            "num_draft_tokens": 1,
            "num_spec_steps": 1,
        }

    @pytest.mark.parametrize(
        "override",
        [
            param({"num_draft_tokens": -1}, id="negative_scalar_count"),
            param({"acceptance_histogram": {0: -1}}, id="negative_histogram_value"),
            param({"acceptance_histogram": {-1: 1}}, id="negative_histogram_key"),
            param({"per_step_accepted": [0, -1]}, id="negative_per_step_value"),
        ],
    )  # fmt: skip
    def test_record_rejects_negative_counts(self, override: dict[str, Any]) -> None:
        with pytest.raises(ValidationError):
            SpecDecodeAcceptanceRecord(**{**self._valid_kwargs(), **override})

    @pytest.mark.parametrize(
        "kwargs",
        [
            param(
                {"num_spec_steps": 2},  # histogram {0:1} sums to 1, not 2
                id="histogram_sum_mismatch",
            ),
            param(
                {"acceptance_histogram": {1: 1}},  # weighted 1 != accepted 0
                id="weighted_sum_mismatch",
            ),
            param(
                # weighted 2 == accepted 2, sum 1 == steps 1, but accepted > draft
                {
                    "acceptance_histogram": {2: 1},
                    "num_accepted_draft_tokens": 2,
                    "num_draft_tokens": 1,
                },
                id="accepted_exceeds_drafted",
            ),
            param(
                {"acceptance_histogram": {}, "num_spec_steps": 0},  # 1 draft, 0 steps
                id="drafts_without_steps",
            ),
        ],
    )  # fmt: skip
    def test_record_rejects_inconsistent_aggregates(
        self, kwargs: dict[str, Any]
    ) -> None:
        with pytest.raises(ValidationError):
            SpecDecodeAcceptanceRecord(**{**self._valid_kwargs(), **kwargs})

    @pytest.mark.parametrize(
        "missing",
        [
            param(("mean_acceptance_length",), id="no_length"),
            param(("acceptance_histogram",), id="no_histogram"),
            param(("num_spec_steps",), id="no_steps"),
            param(("mean_acceptance_length", "acceptance_histogram"), id="steps_only"),
            param(("mean_acceptance_length", "num_spec_steps"), id="histogram_only"),
            param(("acceptance_histogram", "num_spec_steps"), id="length_only"),
        ],
    )  # fmt: skip
    def test_record_rejects_partial_step_fields(self, missing: tuple[str, ...]) -> None:
        kwargs = self._valid_kwargs() | dict.fromkeys(missing)
        named = ", ".join(name for name in self._AGGREGATE_ONLY if name in missing)
        with pytest.raises(
            ValidationError, match=f"must be all set or all None; missing: {named}"
        ):
            SpecDecodeAcceptanceRecord(**kwargs)

    _AGGREGATE_ONLY: ClassVar[dict[str, None]] = dict.fromkeys(
        ("num_spec_steps", "mean_acceptance_length", "acceptance_histogram")
    )

    @pytest.mark.parametrize("verified", [None, 1])
    def test_record_accepts_aggregate_only(self, verified: int | None) -> None:
        record = SpecDecodeAcceptanceRecord(
            **{**self._valid_kwargs(), **self._AGGREGATE_ONLY},
            num_verified_draft_tokens=verified,
        )
        assert record.num_spec_steps is None
        assert record.num_verified_draft_tokens == verified

    @pytest.mark.parametrize(
        "field", ["per_step_accepted", "per_step_verified", "per_step_drafted"]
    )
    def test_record_rejects_per_step_array_without_steps(self, field: str) -> None:
        kwargs = {
            **self._valid_kwargs(),
            **self._AGGREGATE_ONLY,
            "num_verified_draft_tokens": 0,
            field: [0] if field != "per_step_drafted" else [1],
        }
        with pytest.raises(ValidationError, match="require num_spec_steps"):
            SpecDecodeAcceptanceRecord(**kwargs)

    def _valid_detailed_kwargs(self) -> dict[str, Any]:
        # 4 steps; accepted [0,1,3,0] -> histogram {0:2,1:1,3:1}, 4 accepted;
        # drafted [3,3,3,3] -> 12 proposed.
        return {
            "engine": "vllm",
            "mean_acceptance_length": 2.0,
            "draft_acceptance_rate": 4 / 12,
            "acceptance_histogram": {0: 2, 1: 1, 3: 1},
            "num_accepted_draft_tokens": 4,
            "num_draft_tokens": 12,
            "num_spec_steps": 4,
            "per_step_accepted": [0, 1, 3, 0],
            "per_step_drafted": [3, 3, 3, 3],
        }

    @pytest.mark.parametrize(
        "override",
        [
            param({"per_step_accepted": [0, 1, 3]}, id="per_step_accepted_wrong_length"),
            param({"per_step_drafted": [3, 3, 3, 4]}, id="per_step_drafted_wrong_sum"),
            param({"per_step_drafted": [3, 3, 2, 4]}, id="step_accepted_exceeds_drafted"),
            param({"per_step_verified": [1, 2, 3], "num_verified_draft_tokens": 6}, id="verified_wrong_length"),
            param({"per_step_verified": [1, 2, 3, 1], "num_verified_draft_tokens": 8}, id="verified_wrong_sum"),
            param({"per_step_verified": [1, 2, 2, 2], "num_verified_draft_tokens": 7}, id="step_accepted_exceeds_verified"),
            param({"per_step_verified": [0, 4, 3, 0], "num_verified_draft_tokens": 7}, id="step_verified_exceeds_drafted"),
        ],
    )  # fmt: skip
    def test_record_rejects_inconsistent_per_step_arrays(
        self, override: dict[str, Any]
    ) -> None:
        with pytest.raises(ValidationError):
            SpecDecodeAcceptanceRecord(**{**self._valid_detailed_kwargs(), **override})
