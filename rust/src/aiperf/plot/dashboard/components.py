# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Reusable UI components for the AIPerf dashboard.

This module provides factory functions for creating common dashboard elements
like dropdowns, buttons, labels, and sections with consistent styling.
"""

from dash import dcc, html

from aiperf.plot.constants import (
    NVIDIA_GRAY,
    NVIDIA_GREEN,
    PLOT_FONT_FAMILY,
    PlotTheme,
)
from aiperf.plot.dashboard.styling import (
    get_button_style,
    get_label_style,
)


def create_label(text: str, theme: PlotTheme, id: str | None = None) -> html.Label:
    """
    Create a form label with consistent styling.

    Args:
        text: Label text
        theme: Plot theme
        id: Optional component ID

    Returns:
        Dash HTML Label component
    """
    kwargs = {"style": get_label_style(theme)}
    if id is not None:
        kwargs["id"] = id
    return html.Label(text, **kwargs)


def create_collapsible_section(
    section_id: str,
    title: str,
    children: list,
    theme: PlotTheme,
    *,
    initially_open: bool = False,
) -> html.Div:
    """
    Create a collapsible section with header and content.

    Args:
        section_id: Unique ID for the section
        title: Section title
        children: Content to show when expanded
        theme: Plot theme
        initially_open: Whether section is open by default

    Returns:
        Dash HTML Div containing header and collapsible content
    """
    return html.Div(
        [
            html.Div(
                [
                    html.Span(
                        title,
                        style={
                            "flex": "1",
                            "font-size": "11px",
                            "font-weight": "600",
                            "text-transform": "uppercase",
                            "letter-spacing": "0.8px",
                            "color": NVIDIA_GRAY,
                            "font-family": PLOT_FONT_FAMILY,
                        },
                    ),
                    html.Span(
                        "▼" if initially_open else "▶",
                        id={"type": "section-arrow", "id": section_id},
                        style={
                            "font-size": "10px",
                            "color": NVIDIA_GRAY,
                            "transition": "transform 0.2s",
                        },
                    ),
                ],
                id={"type": "section-header", "id": section_id},
                n_clicks=0,
                style={
                    "display": "flex",
                    "align-items": "center",
                    "cursor": "pointer",
                    "padding-bottom": "6px",
                    "margin-bottom": "12px",
                },
            ),
            html.Div(
                children,
                id={"type": "section-content", "id": section_id},
                style={"display": "block" if initially_open else "none"},
            ),
        ]
    )


def create_run_selector_checklist(
    run_options: list[dict],
    selected_indices: list[int],
    theme: PlotTheme,
    runs: list = None,
    *,
    group_by: str = None,
) -> html.Div:
    """
    Create a nested checklist for selecting runs to display.

    Args:
        run_options: List of dicts with 'label' and 'value' keys
        selected_indices: List of selected run indices
        theme: Plot theme
        runs: Optional list of RunData objects for grouping
        group_by: Optional field to group runs by (e.g., "model", "experiment_group")

    Returns:
        Dash HTML Div containing nested checklist
    """
    colors = {"text": NVIDIA_GRAY if theme == PlotTheme.LIGHT else "#E0E0E0"}

    # If grouping is enabled and runs are provided, create nested structure
    if runs and group_by:
        # Group runs by the specified field
        groups = {}
        for idx, run in enumerate(runs):
            group_value = getattr(run.metadata, group_by, None) or "Unknown"
            if group_value not in groups:
                groups[group_value] = []

            label = f"{run.metadata.model or 'Unknown'}"
            if run.metadata.concurrency:
                label += f" - C{run.metadata.concurrency}"

            groups[group_value].append(
                {"label": label, "value": idx, "selected": idx in selected_indices}
            )

        # Build nested structure with collapsible groups
        nested_items = []
        for group_name in sorted(groups.keys()):
            group_runs = groups[group_name]
            all_selected = all(r["selected"] for r in group_runs)

            # Group header with checkbox and collapsible content
            group_content = html.Div(
                [
                    html.Div(
                        [
                            dcc.Checklist(
                                id={"type": "group-selector", "index": group_name},
                                options=[
                                    {"label": f"  {group_name}", "value": group_name}
                                ],
                                value=[group_name] if all_selected else [],
                                style={
                                    "font-size": "12px",
                                    "font-family": PLOT_FONT_FAMILY,
                                    "font-weight": "600",
                                    "display": "inline-block",
                                },
                                labelStyle={"color": NVIDIA_GREEN},
                            ),
                            html.Span(
                                "▶",
                                id={"type": "run-group-arrow", "index": group_name},
                                style={
                                    "font-size": "10px",
                                    "color": colors["text"],
                                    "margin-left": "4px",
                                    "cursor": "pointer",
                                    "transition": "transform 0.2s",
                                },
                            ),
                        ],
                        id={"type": "run-group-header", "index": group_name},
                        n_clicks=0,
                        style={
                            "cursor": "pointer",
                            "display": "flex",
                            "align-items": "center",
                        },
                    ),
                    html.Div(
                        [
                            dcc.Checklist(
                                id={"type": "run-selector-nested", "index": group_name},
                                options=[
                                    {"label": r["label"], "value": r["value"]}
                                    for r in group_runs
                                ],
                                value=[r["value"] for r in group_runs if r["selected"]],
                                style={
                                    "font-size": "11px",
                                    "font-family": PLOT_FONT_FAMILY,
                                    "margin-left": "16px",
                                },
                                labelStyle={
                                    "display": "block",
                                    "margin": "2px 0",
                                    "color": colors["text"],
                                },
                            ),
                        ],
                        id={"type": "run-group-content", "index": group_name},
                        style={"display": "none"},
                    ),
                ],
                style={"margin-bottom": "4px"},
            )
            nested_items.append(group_content)

        return html.Div(
            [
                # Hidden checklist that holds the aggregated value for compatibility with existing callbacks
                dcc.Checklist(
                    id="run-selector",
                    options=run_options,
                    value=selected_indices,
                    style={"display": "none"},
                ),
                *nested_items,
            ],
            id="run-selector-wrapper",
        )

    # Fall back to flat checklist if no grouping
    return dcc.Checklist(
        id="run-selector",
        options=run_options,
        value=selected_indices,
        style={"font-size": "12px", "font-family": PLOT_FONT_FAMILY},
        labelStyle={"display": "block", "margin": "4px 0", "color": colors["text"]},
    )


def create_button(
    button_id: str,
    text: str,
    theme: PlotTheme,
    variant: str = "primary",
    *,
    n_clicks: int = 0,
) -> html.Button:
    """
    Create a styled button.

    Args:
        button_id: Unique ID for the button
        text: Button text
        theme: Plot theme
        variant: Button style variant ('primary', 'secondary', 'outline')
        n_clicks: Initial click count

    Returns:
        Dash HTML Button component
    """
    return html.Button(
        text, id=button_id, n_clicks=n_clicks, style=get_button_style(theme, variant)
    )


def create_sidebar_toggle_button(theme: PlotTheme) -> html.Button:
    """
    Create a button to toggle sidebar visibility.

    Args:
        theme: Plot theme

    Returns:
        Dash HTML Button component with hamburger icon
    """
    return html.Button(
        "☰",
        id="sidebar-toggle-btn",
        n_clicks=0,
        style={
            "position": "fixed",
            "top": "70px",
            "left": "10px",
            "width": "40px",
            "height": "40px",
            "background": "rgba(118, 185, 0, 0.15)",
            "color": "white",
            "border": f"2px solid {NVIDIA_GREEN}",
            "border-radius": "6px",
            "cursor": "pointer",
            "font-size": "20px",
            "z-index": "2000",
            "display": "flex",
            "align-items": "center",
            "justify-content": "center",
            "box-shadow": "0 2px 8px rgba(0,0,0,0.2)",
            "transition": "all 0.2s",
            "font-family": PLOT_FONT_FAMILY,
            "backdrop-filter": "blur(4px)",
        },
    )


def create_export_controls_card(theme: PlotTheme) -> html.Div:
    """
    Create export controls card with format and size selection.

    Provides a collapsible card containing:
    - Format selection: PNG (static) or HTML (interactive)
    - Size selection: Small/Medium/Large (PNG only)
    - Export button to trigger download
    - Hidden download component (outside collapsible section for proper functionality)

    Args:
        theme: Plot theme for consistent styling

    Returns:
        Dash HTML Div containing download component and collapsible export controls
    """
    # UI elements that go inside the collapsible section
    collapsible_content = [
        create_label("Export Format", theme),
        dcc.Dropdown(
            id="export-format-selector",
            options=[
                {"label": "PNG", "value": "png"},
                {"label": "HTML", "value": "html"},
            ],
            value="png",
            clearable=False,
            style={
                "margin-bottom": "16px",
                "font-size": "12px",
            },
        ),
        create_label("Export Size (PNG only)", theme, id="export-size-label"),
        dcc.Dropdown(
            id="export-size-selector",
            options=[
                {"label": "Small (800×400)", "value": "small"},
                {"label": "Medium (1600×800)", "value": "medium"},
                {"label": "Large (2400×1200)", "value": "large"},
            ],
            value="medium",
            clearable=False,
            style={
                "margin-bottom": "16px",
                "font-size": "12px",
            },
        ),
        create_button(
            "btn-export-png",
            "Export Visible Plots",
            theme,
            variant="secondary",
        ),
    ]

    # Return a container with download component + collapsible section
    return html.Div(
        [
            dcc.Download(id="download-png-bundle"),
            create_collapsible_section(
                section_id="export-controls",
                title="EXPORT",
                children=collapsible_content,
                theme=theme,
                initially_open=True,
            ),
        ]
    )
