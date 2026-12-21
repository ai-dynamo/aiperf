# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from aiperf.common.aiperf_logger import AIPerfLogger
from aiperf.common.models import SpecDecodeAcceptanceRecord
from aiperf.common.models.record_models import find_last_non_empty_usage
from aiperf.spec_decode._shared import find_spec_decode_payload

if TYPE_CHECKING:
    from aiperf.common.models import ParsedResponse

_logger = AIPerfLogger(__name__)

ENGINE = "llamacpp"

# The token counts llama.cpp puts in every ``timings`` object. The draft counters
# are not part of the signature: llama.cpp adds them only once the request has
# drafted a token, so the first chunks of a cumulative stream arrive without them.
_LLAMACPP_SIGNATURE_KEYS = ("prompt_n", "predicted_n")


def _is_llamacpp_payload(payload: Any) -> bool:
    return isinstance(payload, dict) and all(
        key in payload for key in _LLAMACPP_SIGNATURE_KEYS
    )


class LlamaCppSpecDecodeAdapter:
    """Fills the aggregate-only acceptance record from llama.cpp's ``timings``.

    Reads the top-level ``timings`` object on a completion response. Only the
    draft counters ``draft_n`` and ``draft_n_accepted`` are used; a request that
    drafted nothing has neither and yields no record. llama.cpp does not
    publish a per-request verification-step count, so the step-derived fields
    (``num_spec_steps``, ``mean_acceptance_length``, ``acceptance_histogram``)
    stay None. Deriving steps from ``predicted_n`` would be wrong: accepted
    totals are updated before stop-string truncation, so the difference
    misstates the acceptance length.
    """

    # ``timings_per_token`` repeats the totals so far on every chunk.
    collapses_cumulative_stream: ClassVar[bool] = True

    @classmethod
    def can_adapt(cls, responses: list[ParsedResponse]) -> bool:
        return _is_llamacpp_payload(find_spec_decode_payload(responses))

    @classmethod
    def adapt(
        cls, responses: list[ParsedResponse]
    ) -> SpecDecodeAcceptanceRecord | None:
        payload = find_spec_decode_payload(responses)
        if payload is None or "draft_n" not in payload:
            return None

        try:
            drafted = payload["draft_n"]
            accepted = payload["draft_n_accepted"]
            if type(drafted) is not int or type(accepted) is not int:
                raise TypeError(
                    f"llama.cpp draft counters must be integers, got {drafted!r}, "
                    f"{accepted!r}"
                )
            if drafted < 0:
                raise ValueError(
                    f"llama.cpp draft_n must be non-negative, got {drafted}"
                )
            if drafted == 0:
                return None
            usage = find_last_non_empty_usage(responses)
            return SpecDecodeAcceptanceRecord(
                engine=ENGINE,
                draft_acceptance_rate=accepted / drafted,
                num_accepted_draft_tokens=accepted,
                num_draft_tokens=drafted,
                completion_tokens=usage.completion_tokens if usage else None,
            )
        except (TypeError, ValueError, KeyError) as e:
            error = e
            _logger.warning(
                lambda: (
                    f"Ignoring malformed llama.cpp spec-decode payload "
                    f"{payload!r}: {error!r}"
                )
            )
            return None
