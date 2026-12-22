# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Self-tests for the GitHub-expression evaluator the workflow tests rely on.

The workflow tests evaluate concurrency groups and job names with
`workflow_expressions`; if the evaluator disagreed with GitHub, those tests
would pin the wrong behaviour. Each case here states GitHub's documented
result.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.unit.tools.workflow_expressions import evaluate, github_context, render

CONTEXT: dict[str, Any] = {
    "github": {"event_name": "push", "ref": "refs/heads/main", "missing": None},
    "number": 42,
    "list": [1, 2],
}


@pytest.mark.parametrize(
    ("template", "expected"),
    [
        ("${{ true }}", "true"),
        ("${{ false }}", "false"),
        ("${{ null }}", ""),
        ("${{ github.nothing }}", ""),
        ("${{ 1 == 1 }}", "true"),
        ("${{ github.event_name == 'pull_request' }}", "false"),
        ("x-${{ github.missing }}-y", "x--y"),
        ("${{ 42 }}", "42"),
        ("${{ github }}", "Object"),
        ("${{ list }}", "Array"),
    ],
)
def test_render_converts_values_like_github(template: str, expected: str) -> None:
    assert render(template, CONTEXT) == expected


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("startsWith(null, '')", True),
        ("startsWith(github.missing, 'refs')", False),
        ("startsWith('Refs/Heads/x', 'refs/heads/')", True),
        ("format('a{0}b', null)", "ab"),
        ("format('{0}-{1}', true, false)", "true-false"),
        ("format(null)", ""),
    ],
)
def test_functions_treat_null_as_empty_string(expression: str, expected: Any) -> None:
    assert evaluate(expression, CONTEXT) == expected


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("'1' == 1", True),
        ("'1.5e1' == 15", True),
        ("'-0' == 0", True),
        ("'1_000' == 1000", False),
        ("'inf' == 0", False),
        ("'nan' == 0", False),
        ("'' == 0", True),
        ("'abc' == 0", False),
        ("'abc' != 0", True),
        ("null == 0", True),
        ("null == false", True),
        ("true == 1", True),
        ("'true' == true", False),
        ("'ABC' == 'abc'", True),
        ("null == null", True),
    ],
)
def test_equality_coerces_mixed_operands_to_numbers(
    expression: str, expected: bool
) -> None:
    assert evaluate(expression, CONTEXT) is expected


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("github.missing || 'fallback'", "fallback"),
        ("'' || 0 || 'last'", "last"),
        ("'first' || 'second'", "first"),
        ("null || false", False),
        ("github.event_name == 'push' && 'main' || number", "main"),
        ("github.event_name == 'pr' && 'main' || number", 42),
        ("'' && 'never'", ""),
    ],
)
def test_and_or_return_operand_values(expression: str, expected: Any) -> None:
    assert evaluate(expression, CONTEXT) == expected
    assert type(evaluate(expression, CONTEXT)) is type(expected)


def test_github_context_derives_ref_name_and_pull_request_number() -> None:
    context = github_context("pull_request", "refs/pull/7/merge", pr_number=7)
    assert render("${{ github.ref_name }}", context) == "7/merge"
    assert render("${{ github.event.pull_request.number }}", context) == "7"
    assert (
        render(
            "${{ github.event.pull_request.number }}",
            github_context("push", "refs/heads/main"),
        )
        == ""
    )


@pytest.mark.parametrize(
    "expression",
    ["github.ref > 1", "contains('ab', 'a')", "github.ref[0]", "'a' == "],
)
def test_unsupported_syntax_raises(expression: str) -> None:
    with pytest.raises(ValueError):
        evaluate(expression, CONTEXT)
