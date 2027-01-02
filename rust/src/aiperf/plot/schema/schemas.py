# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plot-owned models for the accepted external plugins.yaml format."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class PlotMetadata(BaseModel):
    """Display metadata consumed by the plotting dashboard."""

    display_name: str = Field(description="Human-readable name for UI display.")
    category: str = Field(
        description="Plot group: per_request, aggregated, combined, or comparison."
    )


class PluginSpec(BaseModel):
    """One lazily imported plot handler in an external manifest."""

    model_config = ConfigDict(populate_by_name=True)

    class_: str = Field(
        alias="class", description="Python handler class in module.path:ClassName form."
    )
    description: str = ""
    priority: int = 0
    # External metadata is an open bag. Display fields are validated when used by
    # a presentation consumer, without dropping extension-owned metadata.
    metadata: dict[str, Any] | None = None


class PluginsManifest(BaseModel):
    """Only presentation handlers may be registered by Python distributions."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    plugin: dict[str, Any] | None = None
    plot: dict[str, PluginSpec] = Field(default_factory=dict)
