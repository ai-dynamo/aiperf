# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generated reference pages must compile as MDX for the documentation site."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

HELPER = Path(__file__).resolve().parents[3] / "tools/markdown_mdx.py"


@pytest.fixture(scope="module")
def escape_mdx():
    spec = importlib.util.spec_from_file_location("markdown_mdx_under_test", HELPER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.escape_mdx


def test_bare_placeholders_and_braces_in_prose_are_escaped(escape_mdx) -> None:
    source = b"hf://<org>/<repo> or s3://<bucket>?v={id}; limit <= 5\n"
    assert escape_mdx(source) == (
        b"hf://\\<org>/\\<repo> or s3://\\<bucket>?v=\\{id\\}; limit \\<= 5\n"
    )


def test_code_comments_and_html_tags_are_left_alone(escape_mdx) -> None:
    source = (
        b"#### `--input-file` `<INPUT_FILE>`\n"
        b"<!-- generated -->\n"
        b'line<br>break <a id="x"></a>\n'
        b"```yaml\nkey: <value> {x}\n```\n"
    )
    assert escape_mdx(source) == source


def test_escaping_is_idempotent(escape_mdx) -> None:
    once = escape_mdx(b"a <b> {c}\n")
    assert escape_mdx(once) == once


def test_code_span_and_comment_wrapping_onto_a_second_line_are_left_alone(
    escape_mdx,
) -> None:
    source = (
        b"Use `hf://<org>/\n<repo> {x}` here, then <org> {y}.\n"
        b"<!-- note <a>\n{b} -->\n"
        b"\n"
        b"Next <paragraph> {z}\n"
    )
    assert escape_mdx(source) == (
        b"Use `hf://<org>/\n<repo> {x}` here, then \\<org> \\{y\\}.\n"
        b"<!-- note <a>\n{b} -->\n"
        b"\n"
        b"Next \\<paragraph> \\{z\\}\n"
    )


def test_table_rows_are_escaped_independently(escape_mdx) -> None:
    source = b"| `a` | x <= 1 |\n| `b | y <= 2 |\n| `c` | z <= 3 |\n"
    assert escape_mdx(source) == (
        b"| `a` | x \\<= 1 |\n| `b | y \\<= 2 |\n| `c` | z \\<= 3 |\n"
    )
