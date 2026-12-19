# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure ellipse polygon geometry — no rendering dependencies."""

import math


def compute_axis_aligned_ellipse_vertices(
    center: tuple[float, float],
    x_radius: float,
    y_radius: float,
    n_vertices: int = 64,
) -> list[tuple[float, float]]:
    """Compute vertices for an axis-aligned ellipse from CI bounds.

    Args:
        center: (x, y) center.
        x_radius: Semi-axis extent along x.
        y_radius: Semi-axis extent along y.
        n_vertices: Number of polygon vertices.

    Returns:
        List of (x, y) tuples forming a closed polygon (first == last).
    """
    if n_vertices < 3:
        raise ValueError(f"n_vertices must be >= 3, got {n_vertices}")

    cx, cy = center
    vertices: list[tuple[float, float]] = []
    for i in range(n_vertices):
        t = 2.0 * math.pi * i / n_vertices
        vertices.append((cx + x_radius * math.cos(t), cy + y_radius * math.sin(t)))
    vertices.append(vertices[0])
    return vertices
