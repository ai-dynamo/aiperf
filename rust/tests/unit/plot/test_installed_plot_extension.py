# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Installed external wheel exercises exactly the documented Python extension API."""

import os
import subprocess
import sys
import tomllib
from pathlib import Path


def test_installed_extension_discovery_and_dashboard(
    installed_plot_extension, tmp_path
):
    root = Path(__file__).resolve().parents[3]
    # Source-only builtin metadata, not a claim of building the native wheel.
    metadata_root = tmp_path / "metadata"
    distribution = metadata_root / "aiperf-0.0.0.dist-info"
    distribution.mkdir(parents=True)
    distribution.joinpath("METADATA").write_text(
        "Metadata-Version: 2.1\nName: aiperf\nVersion: 0.0.0\n"
    )
    project = tomllib.loads((root / "pyproject.toml").read_text())
    target = project["project"]["entry-points"]["aiperf.plugins"]["aiperf"]
    distribution.joinpath("entry_points.txt").write_text(
        f"[aiperf.plugins]\naiperf = {target}\n"
    )
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(root / "src"), str(metadata_root), str(installed_plot_extension)]
    )
    program = r'''
import sys
from pathlib import Path
from aiperf.plot import handler_registry
from aiperf.plot.core.plot_specs import PlotType
entry = handler_registry.get_entry("MY_CUSTOM_PLOT")
assert entry.name == "My-Custom-Plot"
assert entry.category == "plot"
assert entry.package == "demo-plots"
assert entry.description == "Installed custom plot"
assert entry.priority == 7
assert entry.metadata["extension_field"] == "preserved"
assert handler_registry.get_plot_metadata("my-custom-plot").display_name == "External custom chart"
package = handler_registry.get_package_metadata("demo-plots")
assert package.version == "1.2.3"
assert package.author == "Fixture Author"
assert package.description == "Installed external plot discovery fixture"
assert handler_registry.get_entry(PlotType.SCATTER).package == "demo-plots"
assert "demo_plots.handlers" not in sys.modules
assert all(name not in sys.modules for name in ("pandas", "dash", "matplotlib", "plotly.graph_objects"))
assert all(found.loaded_class is None for found in handler_registry.iter_entries())
handler = handler_registry.get_class("my_custom_plot")
assert handler is handler_registry.get_class("demo_plots.handlers:CustomHandler")
assert handler_registry.get_class(PlotType.SCATTER).__name__ == "OverrideHandler"
assert handler_registry.get_class("demo_plots.handlers:LosingHandler").__name__ == "LosingHandler"
assert handler_registry.get_class("aiperf.plot.handlers.single_run_handlers:ScatterHandler").__name__ == "ScatterHandler"
try:
    handler_registry.get_entry("endpoint")
except LookupError:
    pass
else:
    raise AssertionError("execution extensions are not supported")

from aiperf.plot.config import PlotConfig
from aiperf.plot.constants import PlotTheme
from aiperf.plot.core.data_loader import DataLoader
from aiperf.plot.core.mode_detector import VisualizationMode
from aiperf.plot.dashboard.builder import DashboardBuilder, _build_plot_type_options_with_headers
from aiperf.plot.dashboard.callbacks import _generate_singlerun_figure
root = Path(sys.argv[1])
config_path = Path(sys.argv[2]) / "custom-plot.yaml"
config_path.write_text("""visualization:
  single_run_defaults: [custom]
  single_run_plots:
    custom:
      type: MY_CUSTOM_PLOT
      x: request_number
      y: time_to_first_token
      title: External chart
""")
config = PlotConfig(config_path)
specs = config.get_single_run_plot_specs()
assert specs[0].plot_type == "My-Custom-Plot"
run = DataLoader().load_run(root / "tests/unit/plot/fixtures/qwen_concurrency1")
figure = _generate_singlerun_figure("custom", {"is_default": True}, run, specs, PlotTheme.LIGHT)
assert figure is not None
assert figure.data[0].name == "installed-external-handler"
assert list(figure.data[0].y) == [7, 11]
options = _build_plot_type_options_with_headers(["My-Custom-Plot"])
assert any(option.get("value") == "My-Custom-Plot" for option in options)
builder = DashboardBuilder([run], VisualizationMode.SINGLE_RUN, PlotTheme.LIGHT, config)
assert builder.build() is not None
assert builder.build_single_run_plot_state()["plot_configs"]["custom"]["plot_type"] == "My-Custom-Plot"
print("installed external discovery, lazy imports, overrides, classpaths, metadata, dashboard passed")
'''
    result = subprocess.run(
        [sys.executable, "-c", program, str(root), str(tmp_path)],
        cwd=tmp_path,
        env=environment,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "dashboard passed" in result.stdout
