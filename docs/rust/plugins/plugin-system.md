---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Plot Plugin System
---

# AIPerf Plot Plugin System

The native `aiperf` binary owns benchmark execution, endpoint behavior,
datasets, transport, metrics, and exporters. Python extensions are limited to
presentation-only plot handlers used by the standalone plotting utility.

`plot` is the only supported Python plugin category. A manifest that declares
any other category is rejected while loading.

To see the components compiled into the binary (endpoints, dataset loaders,
transports, exporters, planners, and so on), run `aiperf plugins list`. They are
not extensible from Python.

## Registry

Plot-owned discovery in `aiperf.plot.handler_registry` reads installed
entry-point manifests, registers handlers by priority, and imports a handler
only when requested. Manifest/schema ownership is under `aiperf.plot`.
The documented external lookups are the module-level functions of
`aiperf.plot.handler_registry` (`get_class`, `get_entry`, `get_plot_metadata`,
`iter_entries`, `get_package_metadata`). There is no category argument: the
registry only holds plot handlers.

```python
from aiperf.plot import handler_registry
from aiperf.plot.core.plot_specs import PlotType

handler_class = handler_registry.get_class(PlotType.SCATTER)
metadata = handler_registry.get_plot_metadata("scatter")
```

`PlotType` is the canonical enum from `aiperf.plot.core.plot_specs`, shared by
plot specifications and the registry. Python AIPerf's `aiperf.plugin` registry
(`plugins.get_class(PluginType.PLOT, ...)`, `PluginType`) is not available; drop
the category argument and import from the modules above.

The built-in manifest registers these handler names:

`area`, `dual_axis`, `histogram`, `latency_throughput_uncertainty`, `pareto`,
`percentile_bands`, `request_timeline`, `scatter`, `scatter_line`,
`scatter_with_percentiles`, and `timeslice`.

## Manifest Format

An external package can expose a `plugins.yaml` file through the
`aiperf.plugins` entry-point group. The manifest may contain only `plot`.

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

Each entry requires a `class` path in `module.path:ClassName` form. Names match
case-insensitively with dashes and underscores treated alike; the original name
is retained in metadata and custom plot specifications. Higher `priority` wins
(default `0`); at equal priority an external package overrides a built-in, then
the first registration wins. Losing registrations remain accessible through
their registered class paths. Package names beginning with `aiperf` retain the
built-in classification used by this conflict rule.

`metadata` is an open extension bag. Display consumers validate it as
`PlotMetadata`, requiring `display_name` and `category`; inspection does not
import the handler. Package display metadata comes from the installed entry
point's distribution.

## Handler Contract

A handler implements `PlotTypeHandlerProtocol`:

```python
class ResponseSizeScatterHandler:
    def __init__(self, plot_generator, **kwargs) -> None: ...

    def can_handle(self, spec, data) -> bool: ...

    def create_plot(self, spec, data, available_metrics): ...
```

`data` is either a pandas `DataFrame` for a multi-run plot or `RunData` for a
single-run plot. `create_plot` returns a Plotly `Figure`.

## Manifest Schema

The plot package's `plugins.yaml` declares the built-in handlers. The manifest
model and JSON schema live in `aiperf.plot.schema`. There is no category
catalog, runtime-extensible enum, or generated enum/overload layer.
`PlotType` stays canonical in `aiperf.plot.core.plot_specs`; external names
remain strings rather than mutating the built-in enum.

## Errors

A manifest that declares a category other than `plot` fails to load; during
entry-point discovery that package is skipped with a warning and the remaining
plots stay available. Unknown plot names raise `TypeNotFoundError` and list the
registered plot names. Invalid class paths fail when the handler is loaded, and
handler import failures name the plot entry and its class path.
