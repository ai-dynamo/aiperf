# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plot discovery contracts without generic category machinery."""

from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from aiperf.plot.handler_models import PlotHandlerEntry, TypeNotFoundError
from aiperf.plot.handler_registry import PlotHandlerRegistry


@pytest.fixture
def registry() -> PlotHandlerRegistry:
    with patch.object(PlotHandlerRegistry, "discover"):
        return PlotHandlerRegistry()


def entry(package: str, priority: int = 0, name: str = "my-plot") -> PlotHandlerEntry:
    return PlotHandlerEntry(
        name=name, package=package, priority=priority, class_path=f"{package}:Handler"
    )


@pytest.mark.parametrize(
    ("first", "second", "winner"),
    [
        ("aiperf", "external", "external"),
        ("external", "aiperf", "external"),
        ("external", "other", "external"),
    ],
)
def test_equal_priority_resolution(registry, first, second, winner):
    registry.register_entry(entry(first))
    registry.register_entry(entry(second))
    assert registry.get_entry("MY_PLOT").package == winner
    assert len(registry._class_paths) == 2


def test_priority_and_original_name(registry):
    registry.register_entry(entry("external", priority=1))
    registry.register_entry(entry("aiperf", priority=2, name="MY_PLOT"))
    registry.register_entry(entry("lower", priority=-1))
    assert registry.get_entry("my-plot").name == "MY_PLOT"
    assert registry.get_entry("my-plot").package == "aiperf"


@pytest.mark.parametrize(
    "category", ["endpoint", "transport", "dataset", "accuracy", "exporter"]
)
def test_execution_categories_are_rejected(registry, tmp_path, category):
    path = tmp_path / "plugins.yaml"
    path.write_text(f"schema_version: '1.0'\n{category}: {{}}\n")
    with pytest.raises(ValueError, match="Unsupported plugin category"):
        registry.load_manifest(path)
    assert list(registry.iter_entries()) == []


def test_manifest_metadata_and_lazy_error(registry, tmp_path):
    path = tmp_path / "plots.yaml"
    path.write_text("""schema_version: '1.0'
plugin:
  name: custom-plots
PLOT:
  My-Plot:
    class: missing_plot_handler:Handler
    priority: 7
    description: Custom renderer
    metadata:
      display_name: My chart
      category: comparison
      custom: preserved
""")
    registry.load_manifest(path)
    found = registry.get_entry("MY_PLOT")
    assert found.name == "My-Plot"
    assert found.category == "plot"
    assert found.priority == 7
    assert found.metadata["custom"] == "preserved"
    assert registry.get_plot_metadata("my-plot").display_name == "My chart"
    assert found.loaded_class is None
    with pytest.raises(ImportError, match="plot:My-Plot"):
        registry.get_class("my-plot")
    with pytest.raises(TypeNotFoundError, match="My-Plot"):
        registry.get_entry("unknown")
    with pytest.raises(KeyError, match="not registered"):
        registry.get_class("missing:Handler")


def test_invalid_manifest_is_not_registered(registry, tmp_path):
    path = tmp_path / "plots.yaml"
    path.write_text("plot:\n  custom: {}\n")
    with pytest.raises(ValidationError):
        registry.load_manifest(path)
    assert list(registry.iter_entries()) == []


def test_classpath_lookup_keeps_losing_override(registry):
    original = entry("aiperf")
    replacement = entry("external")
    registry.register_entry(original)
    registry.register_entry(replacement)
    with patch.object(PlotHandlerEntry, "load", return_value=dict) as load:
        assert registry.get_class(original.class_path) is dict
        assert registry.get_class("my_plot") is dict
    assert load.call_count == 2


def test_builtin_manifest_matches_canonical_plot_types():
    from aiperf.plot.core.plot_specs import PlotType

    with patch.object(PlotHandlerRegistry, "discover"):
        registry = PlotHandlerRegistry()
    registry.load_manifest(
        Path(__file__).resolve().parents[3] / "src/aiperf/plot/plugins.yaml",
        plugin_name="aiperf",
    )
    assert {found.name for found in registry.iter_entries()} == {
        member.value for member in PlotType
    }
    assert all(found.loaded_class is None for found in registry.iter_entries())
