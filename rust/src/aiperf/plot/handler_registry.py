# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plot-owned handler discovery. Reading manifests never imports handler modules."""

from __future__ import annotations

import importlib.resources
import importlib.util
from collections.abc import Iterator
from importlib.metadata import (
    Distribution,
    PackageNotFoundError,
    entry_points,
    metadata,
)
from pathlib import Path
from typing import TYPE_CHECKING, cast

from ruamel.yaml import YAML

from aiperf.common.aiperf_logger import AIPerfLogger
from aiperf.plot.handler_models import PackageInfo, PlotHandlerEntry, TypeNotFoundError
from aiperf.plot.schema.schemas import PlotMetadata, PluginsManifest

if TYPE_CHECKING:
    from importlib.resources.abc import Traversable

    from aiperf.plot.core.plot_type_handlers import PlotTypeHandlerProtocol

_logger = AIPerfLogger(__name__)


def normalize_name(name: str) -> str:
    """Preserve external manifest matching: case insensitive, dash equals underscore."""
    return name.lower().replace("-", "_")


class PlotHandlerRegistry:
    """Lazy plot handlers, indexed by normalized name and registered class path."""

    def __init__(self) -> None:
        self._entries: dict[str, PlotHandlerEntry] = {}
        self._class_paths: dict[str, PlotHandlerEntry] = {}
        self._packages: dict[str, PackageInfo] = {}
        self.discover()

    def discover(self) -> None:
        """Discover installed manifests through the accepted external entry-point group."""
        for ep in entry_points(group="aiperf.plugins"):
            if ep.name in self._packages:
                continue
            try:
                module, separator, filename = ep.value.rpartition(":")
                if not separator or not filename:
                    raise ValueError(f"Invalid plot manifest entry point: {ep.value}")
                spec = importlib.util.find_spec(module)
                if spec is None or not spec.submodule_search_locations:
                    raise ValueError(f"Could not locate package: {module}")
                self.load_manifest(
                    Path(spec.submodule_search_locations[0]) / filename,
                    plugin_name=ep.name,
                    dist=ep.dist,
                )
            except Exception as error:
                # One broken installed extension must not hide the remaining plots.
                _logger.warning(f"Plot plugin {ep.name} could not be loaded: {error}")

    def load_manifest(
        self,
        path: Path | str | Traversable,
        *,
        plugin_name: str | None = None,
        dist: Distribution | None = None,
    ) -> None:
        """Load the plot-only external manifest without importing any handlers."""
        if isinstance(path, str):
            if ":" in path:
                package, _, filename = path.rpartition(":")
                path = importlib.resources.files(package) / filename
            else:
                path = Path(path)
        raw = YAML(typ="safe").load(path.read_text(encoding="utf-8"))
        if not raw:
            return
        # Normalize the sole category just as names are normalized. Reject retired
        # execution categories rather than treating them as inert extension bags.
        if isinstance(raw, dict):
            normalized = {}
            for key, value in raw.items():
                key = (
                    key
                    if key in {"schema_version", "plugin"}
                    else normalize_name(str(key))
                )
                if key not in {"schema_version", "plugin", "plot"}:
                    raise ValueError(
                        f"Unsupported plugin category: {key}. Supported category: plot."
                    )
                if key in normalized:
                    raise ValueError(f"Duplicate plot manifest field: {key}")
                normalized[key] = value
            raw = normalized
        manifest = PluginsManifest.model_validate(raw)
        if manifest.schema_version != "1.0":
            _logger.warning(
                f"Unknown plot manifest schema version {manifest.schema_version}"
            )
        package_name = plugin_name or str(
            (manifest.plugin or {}).get("name", "unknown")
        )
        for name, spec in manifest.plot.items():
            self.register_entry(PlotHandlerEntry.from_spec(spec, package_name, name))
        self._packages[package_name] = self._package_info(package_name, dist)

    def register_entry(self, entry: PlotHandlerEntry) -> None:
        """Higher priority wins; equal priority favors external over builtin, then first."""
        key = normalize_name(entry.name)
        previous = self._entries.get(key)
        self._class_paths[entry.class_path] = entry
        if (
            previous is None
            or entry.priority > previous.priority
            or (
                entry.priority == previous.priority
                and previous.is_builtin
                and not entry.is_builtin
            )
        ):
            self._entries[key] = entry

    def get_entry(self, name: str) -> PlotHandlerEntry:
        try:
            return self._entries[normalize_name(name)]
        except KeyError:
            raise TypeNotFoundError(
                name, [entry.name for entry in self._entries.values()]
            ) from None

    def get_class(self, name_or_class_path: str) -> type[PlotTypeHandlerProtocol]:
        if ":" in name_or_class_path:
            try:
                entry = self._class_paths[name_or_class_path]
            except KeyError:
                raise KeyError(
                    f"Class path not registered: '{name_or_class_path}'"
                ) from None
        else:
            entry = self.get_entry(name_or_class_path)
        return cast("type[PlotTypeHandlerProtocol]", entry.load())

    def iter_entries(self) -> Iterator[PlotHandlerEntry]:
        """Inspect registered plot metadata without loading classes."""
        return iter(self._entries.values())

    def get_plot_metadata(self, name: str) -> PlotMetadata:
        return PlotMetadata.model_validate(self.get_entry(name).metadata)

    def get_package_metadata(self, name: str) -> PackageInfo:
        return self._packages[name]

    @staticmethod
    def _package_info(name: str, dist: Distribution | None) -> PackageInfo:
        try:
            info = dist.metadata if dist is not None else metadata(name)
        except PackageNotFoundError:
            return PackageInfo(name=name)
        author = info.get("Author", "")
        if not author:
            author = info.get("Author-email", "").split("<", 1)[0].strip().strip('"')
        return PackageInfo(
            name=name,
            version=info.get("Version", "unknown"),
            description=info.get("Summary", ""),
            author=author,
            license=info.get("License", ""),
            homepage=info.get("Home-page", ""),
        )


_registry = PlotHandlerRegistry()
get_class = _registry.get_class
get_entry = _registry.get_entry
get_plot_metadata = _registry.get_plot_metadata
iter_entries = _registry.iter_entries
get_package_metadata = _registry.get_package_metadata
