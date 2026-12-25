# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test-only runtime views for Python extension boundaries."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TestEndpoint:
    type: str
    urls: list[str]
    streaming: bool
    use_server_token_count: bool = False


@dataclass
class TestAccuracy:
    benchmark: Any = None
    enable_cot: bool | None = None
    n_shots: int | None = None
    tasks: list[str] | None = None
    system_prompt: str | None = None


@dataclass
class TestArtifacts:
    dir: Path


@dataclass
class TestMLflow:
    tracking_uri: str | None = None
    experiment: str = "aiperf"
    run_name: str | None = None
    tags: dict[str, str] | None = None
    parent_run_id: str | None = None
    artifact_globs: list[str] | None = None


@dataclass
class TestDataset:
    random_seed: int | None = None


@dataclass
class TestRuntimeConfig:
    model_names: list[str]
    endpoint: TestEndpoint
    accuracy: TestAccuracy
    artifacts: TestArtifacts
    mlflow: TestMLflow
    otel: Any = None
    slos: Any = None
    dataset: TestDataset = field(default_factory=TestDataset)


@dataclass
class TestBenchmarkRun:
    benchmark_id: str
    cfg: TestRuntimeConfig
    artifact_dir: Path
    random_seed: int | None = None
    variables: dict[str, Any] = field(default_factory=dict)
