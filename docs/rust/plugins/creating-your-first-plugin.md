---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Creating a Plot Plugin
---

# Creating a Plot Plugin

Python plugins can add chart renderers to `aiperf plot`. They cannot add or
change benchmark execution capabilities: endpoint, dataset, transport,
accuracy, metrics, exporter, and Kubernetes behavior are native-owned.

## Package

Expose a manifest from the `aiperf.plugins` entry-point group:

```toml
[project.entry-points."aiperf.plugins"]
my-plots = "my_plots:plugins.yaml"
```

Put the manifest beside the package module:

```text
my-plots/
  pyproject.toml
  src/my_plots/
    __init__.py
    plugins.yaml
    response_size.py
```

## Handler

Implement the plot handler protocol. The example delegates most rendering to
the supplied `PlotGenerator`; real handlers should validate the data they need
in `can_handle`.

```python
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


class ResponseSizeScatterHandler:
    def __init__(self, plot_generator, **kwargs) -> None:
        self.plot_generator = plot_generator

    def can_handle(self, spec, data) -> bool:
        return isinstance(data, pd.DataFrame) and {
            "response_size",
            "request_latency",
        }.issubset(data.columns)

    def create_plot(self, spec, data, available_metrics) -> go.Figure:
        return go.Figure(
            go.Scatter(
                x=data["response_size"],
                y=data["request_latency"],
                mode="markers",
            )
        )
```

The protocol accepts either a pandas `DataFrame` or
`aiperf.plot.core.data_loader.RunData`, and `create_plot` must return a Plotly
`Figure`.

## Manifest

Register the handler under the only allowed category, `plot`:

```yaml
schema_version: "1.0"

plot:
  response_size_scatter:
    class: my_plots.response_size:ResponseSizeScatterHandler
    description: Compare response size with request latency.
    metadata:
      display_name: Response Size Comparison
      category: comparison
```

The `metadata` object must provide `display_name` and `category`. Use a stable,
lowercase identifier for the entry name so plot specifications can reference
it consistently.

## Test

Install the package into the same environment as AIPerf, then exercise the
registry directly:

```python
from aiperf.plot import handler_registry


def test_handler_is_registered() -> None:
    entry = handler_registry.get_entry("response_size_scatter")
    assert entry.metadata["display_name"] == "Response Size Comparison"
    assert handler_registry.get_class("response_size_scatter").__name__ == (
        "ResponseSizeScatterHandler"
    )
```

An external manifest that declares a category other than `plot` fails to load,
and discovery skips that package with a warning.
