# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Type aliases shared by retained Python artifact readers and operator support."""

from typing import Literal, TypeAlias

MetricTagT: TypeAlias = str
PhaseKind: TypeAlias = Literal["warmup", "profiling"]
