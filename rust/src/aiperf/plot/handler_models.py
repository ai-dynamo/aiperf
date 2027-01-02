# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lazy plot registration and installed-extension display metadata."""

from __future__ import annotations

import importlib
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field
from pydantic.json_schema import SkipJsonSchema

from aiperf.plot.schema.schemas import PluginSpec


class PackageInfo(BaseModel):
    name: str
    version: str = "unknown"
    description: str = "unknown"
    author: str = "unknown"
    license: str = "unknown"
    homepage: str = "unknown"


class TypeNotFoundError(LookupError):
    """Unknown external plot name, with the available names for diagnostics."""

    def __init__(self, name: str, available: list[str]) -> None:
        self.category = "plot"
        self.name = name
        self.available = available
        choices = "\n".join(f"  - {choice}" for choice in sorted(available))
        super().__init__(
            f"Type '{name}' not found for category 'plot'.\nAvailable types:\n{choices}"
        )


class PlotHandlerEntry(BaseModel):
    """A plot registration; metadata inspection does not import its implementation."""

    model_config = ConfigDict(frozen=True)

    category: Literal["plot"] = "plot"
    name: str
    package: str
    class_path: str
    priority: int = 0
    description: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    loaded_class: SkipJsonSchema[type | None] = None

    @property
    def is_builtin(self) -> bool:
        # Keep the external priority/override contract's package classification.
        return self.package.startswith("aiperf")

    @classmethod
    def from_spec(cls, spec: PluginSpec, package: str, name: str) -> Self:
        return cls(
            name=name,
            package=package,
            class_path=spec.class_,
            priority=spec.priority,
            description=spec.description,
            metadata=spec.metadata or {},
        )

    def load(self) -> type:
        if self.loaded_class is not None:
            return self.loaded_class
        module, separator, name = self.class_path.rpartition(":")
        if not separator or not module or not name:
            raise ValueError(
                f"Invalid class_path format: {self.class_path}; expected module.path:ClassName"
            )
        try:
            implementation = getattr(importlib.import_module(module), name)
        except ImportError as error:
            raise ImportError(
                f"Failed to import plot:{self.name} from '{self.class_path}': {error}"
            ) from error
        except AttributeError as error:
            raise AttributeError(
                f"Class '{name}' not found for plot:{self.name} from '{self.class_path}'"
            ) from error
        if not isinstance(implementation, type):
            raise TypeError(f"Plot handler '{self.class_path}' is not a class")
        object.__setattr__(self, "loaded_class", implementation)
        return implementation
