# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared artifact readers and operator wire models.

The documented profile-export and input-dataset readers are package-visible.
RecordData remains package-visible for the pinned accuracy source contract.
Other runtime consumers import the owning leaf, without eager dataset/runtime imports.
"""

from aiperf.common.models.base_models import AIPerfBaseModel
from aiperf.common.models.dataset_models import InputsFile, SessionPayloads
from aiperf.common.models.error_models import ErrorDetails
from aiperf.common.models.record_models import (
    MetricRecordInfo,
    MetricRecordMetadata,
    MetricResult,
    MetricValue,
    RecordData,
)

__all__ = [
    "AIPerfBaseModel",
    "ErrorDetails",
    "InputsFile",
    "MetricRecordInfo",
    "MetricRecordMetadata",
    "MetricResult",
    "MetricValue",
    "RecordData",
    "SessionPayloads",
]
