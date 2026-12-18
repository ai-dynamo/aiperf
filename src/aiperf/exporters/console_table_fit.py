# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep wide statistics tables readable on terminals narrower than the table."""

from collections.abc import Callable, Sequence

from rich.console import Console
from rich.measure import Measurement
from rich.table import Table

# Rich clamps a measurement to the width it is taken against; measure against
# something far wider than any terminal to get the table's true minimum width.
_UNBOUNDED_WIDTH = 10_000


def min_table_width(console: Console, table: Table) -> int:
    """Narrowest width at which `table` renders without cutting any cell short."""
    options = console.options.update_width(_UNBOUNDED_WIDTH)
    return Measurement.get(console, options, table).minimum


def build_tables_to_fit(
    console: Console,
    stat_keys: Sequence[str],
    build: Callable[[Sequence[str]], Table],
) -> list[Table]:
    """Build a stats table, split into stacked tables when the console is too narrow.

    When a table is wider than the console, Rich shrinks its columns and cuts
    the cells with an ellipsis (``18,264.36`` becomes ``18,264…``), silently
    hiding benchmark numbers. Instead, spread the stat columns over as few
    tables as needed so that each fits; `build` is expected to repeat the
    leading label column, so every number stays next to its metric name, and
    to mark the stat columns ``no_wrap`` so that only the label column gives
    way (the measured minimum alone does not stop Rich from shrinking them).
    Only the first table keeps the title.
    """
    table = build(stat_keys)
    width = console.width
    if len(stat_keys) <= 1 or min_table_width(console, table) <= width:
        return [table]

    chunks: list[list[str]] = []
    for key in stat_keys:
        if chunks and min_table_width(console, build([*chunks[-1], key])) <= width:
            chunks[-1].append(key)
        else:
            chunks.append([key])

    tables = [build(chunk) for chunk in chunks]
    for continuation in tables[1:]:
        continuation.title = None
    return tables
