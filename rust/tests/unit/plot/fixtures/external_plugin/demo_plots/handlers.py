# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source-defined external renderers for installed-wheel contract tests."""

import os
from pathlib import Path

import plotly.graph_objects as go


class CustomHandler:
    def __init__(self, plot_generator, **kwargs):
        self.plot_generator = plot_generator

    def can_handle(self, spec, data):
        return True

    def create_plot(self, spec, data, available_metrics):
        if trace := os.environ.get("DEMO_PLOT_TRACE"):
            Path(trace).write_text(type(self).__name__, encoding="utf-8")
        return go.Figure(
            go.Scatter(x=[1, 2], y=[7, 11], name="installed-external-handler")
        )


class OverrideHandler(CustomHandler):
    pass


class LosingHandler(CustomHandler):
    pass
