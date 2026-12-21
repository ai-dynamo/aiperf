# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retained engine-neutral record invariants for zero-step observations."""

import pytest
from pydantic import ValidationError

from aiperf.common.models.spec_decode_models import SpecDecodeAcceptanceRecord


@pytest.mark.parametrize("drafts", [0, 3])
def test_zero_steps_require_zero_drafts(drafts: int) -> None:
    payload = {
        "engine": "vllm",
        "mean_acceptance_length": 1.0,
        "draft_acceptance_rate": 0.0,
        "acceptance_histogram": {},
        "num_accepted_draft_tokens": 0,
        "num_draft_tokens": drafts,
        "num_spec_steps": 0,
    }
    if drafts:
        with pytest.raises(ValidationError, match="every proposed draft is verified"):
            SpecDecodeAcceptanceRecord.model_validate(payload)
    else:
        assert SpecDecodeAcceptanceRecord.model_validate(payload).num_spec_steps == 0
