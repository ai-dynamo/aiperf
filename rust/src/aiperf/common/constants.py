# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import platform as _platform

# Platform detection — evaluated once at import time.
IS_LINUX: bool = _platform.system() == "Linux"
IS_WINDOWS: bool = _platform.system() == "Windows"
# Windows-on-ARM: several native stacks (pyarrow/datasets wheels, libsndfile,
# kaleido's browser engine) have no working ARM64 build, so features relying on
# them must gate on this rather than crash.
IS_WINDOWS_ARM: bool = IS_WINDOWS and _platform.machine() == "ARM64"
IS_LINUX_ARM64: bool = IS_LINUX and _platform.machine().lower() in {"aarch64", "arm64"}

NANOS_PER_SECOND = 1_000_000_000
NANOS_PER_MILLIS = 1_000_000

# Shared artifact metadata default; collection is native, display metadata is plot-owned.
UNKNOWN_GPU_TELEMETRY_PLATFORM = "unknown"

STAT_KEYS = [
    "avg",
    "min",
    "max",
    "sum",
    "p1",
    "p5",
    "p10",
    "p25",
    "p50",
    "p75",
    "p90",
    "p95",
    "p99",
    "std",
]
