# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate the small GitHub Actions expression subset the workflow tests pin.

Concurrency groups, job names and similar `${{ }}` values decide behaviour that
no unit test can otherwise observe. Pinning their literal text only proves the
text; evaluating them against concrete contexts proves which runs share a group
or which name a run reports. Supported: string/number/boolean/null literals,
dotted context lookups, `!`, `==`, `!=`, `&&`, `||`, parentheses, and the
`format` and `startsWith` functions, with GitHub's value-returning `&&`/`||`,
truthiness, case-insensitive string equality, numeric coercion of mixed-type
`==` operands, and GitHub's string conversion (`true`, `false`, and `''` for
null). Any other operator, token or function raises `ValueError`.
"""

from __future__ import annotations

import math
import re
from typing import Any

_TOKEN = re.compile(
    r"\s*(?:(?P<string>'(?:[^']|'')*')|(?P<number>\d+(?:\.\d+)?)"
    r"|(?P<op>&&|\|\||==|!=|!|\(|\)|,)|(?P<name>[A-Za-z_][\w.-]*))"
)


def _tokens(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    position = 0
    text = text.strip()
    while position < len(text):
        match = _TOKEN.match(text, position)
        if not match or match.end() == position:
            raise ValueError(f"unsupported expression text at {text[position:]!r}")
        kind = match.lastgroup
        assert kind is not None
        tokens.append((kind, match.group(kind)))
        position = match.end()
    return tokens


def _truthy(value: Any) -> bool:
    if isinstance(value, float) and math.isnan(value):
        return False
    return value not in (None, False, 0, "")


def to_string(value: Any) -> str:
    """GitHub's string conversion: null is '', booleans are lowercase."""
    if value is None:
        return ""
    if isinstance(value, dict):
        return "Object"
    if isinstance(value, list):
        return "Array"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


_JSON_NUMBER = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?")


def _to_number(value: Any) -> float:
    """Docs-based numeric coercion for the tested workflow expressions."""
    if value is None:
        return 0.0
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        # Intentionally JSON-only: '' is 0, a JSON number is itself, anything
        # else NaN. Runner/service numeric parity is not established; the
        # runner also accepts forms such as ' 1 ' and '0o10'.
        if value == "":
            return 0.0
        if _JSON_NUMBER.fullmatch(value):
            return float(value)
        return math.nan
    return math.nan


def _equal(left: Any, right: Any) -> bool:
    if isinstance(left, str) and isinstance(right, str):
        return left.casefold() == right.casefold()
    if type(left) is type(right) or (
        isinstance(left, (int, float))
        and isinstance(right, (int, float))
        and not isinstance(left, bool)
        and not isinstance(right, bool)
    ):
        return left == right
    # Mixed types compare as numbers; NaN equals nothing.
    return _to_number(left) == _to_number(right)


def _format(template: Any, *args: Any) -> str:
    return re.sub(
        r"\{(\d+)\}",
        lambda match: to_string(args[int(match.group(1))]),
        to_string(template),
    )


def _starts_with(value: Any, prefix: Any) -> bool:
    return to_string(value).casefold().startswith(to_string(prefix).casefold())


_FUNCTIONS = {
    "format": _format,
    "startswith": _starts_with,
}


class _Parser:
    def __init__(self, text: str, context: dict[str, Any]) -> None:
        self.tokens = _tokens(text)
        self.index = 0
        self.context = context

    def peek(self) -> str | None:
        return self.tokens[self.index][1] if self.index < len(self.tokens) else None

    def take(self, expected: str | None = None) -> tuple[str, str]:
        if self.index >= len(self.tokens):
            raise ValueError("unexpected end of expression")
        token = self.tokens[self.index]
        if expected is not None and token[1] != expected:
            raise ValueError(f"expected {expected!r}, found {token[1]!r}")
        self.index += 1
        return token

    def parse(self) -> Any:
        value = self.parse_or()
        if self.index != len(self.tokens):
            raise ValueError(f"trailing tokens {self.tokens[self.index :]!r}")
        return value

    def parse_or(self) -> Any:
        value = self.parse_and()
        while self.peek() == "||":
            self.take()
            right = self.parse_and()
            value = value if _truthy(value) else right
        return value

    def parse_and(self) -> Any:
        value = self.parse_equality()
        while self.peek() == "&&":
            self.take()
            right = self.parse_equality()
            value = right if _truthy(value) else value
        return value

    def parse_equality(self) -> Any:
        value = self.parse_unary()
        while self.peek() in ("==", "!="):
            operator = self.take()[1]
            right = self.parse_unary()
            same = _equal(value, right)
            value = same if operator == "==" else not same
        return value

    def parse_unary(self) -> Any:
        if self.peek() == "!":
            self.take()
            return not _truthy(self.parse_unary())
        return self.parse_primary()

    def parse_primary(self) -> Any:
        kind, text = self.take()
        if text == "(":
            value = self.parse_or()
            self.take(")")
            return value
        if kind == "string":
            return text[1:-1].replace("''", "'")
        if kind == "number":
            return float(text) if "." in text else int(text)
        if kind != "name":
            raise ValueError(f"unexpected token {text!r}")
        if text in ("true", "false"):
            return text == "true"
        if text == "null":
            return None
        if self.peek() == "(":
            function = _FUNCTIONS.get(text.casefold())
            if function is None:
                raise ValueError(f"unsupported function {text!r}")
            self.take("(")
            args: list[Any] = []
            while self.peek() != ")":
                args.append(self.parse_or())
                if self.peek() == ",":
                    self.take()
            self.take(")")
            return function(*args)
        value: Any = self.context
        for part in text.split("."):
            value = value.get(part) if isinstance(value, dict) else None
        return value


def evaluate(expression: str, context: dict[str, Any]) -> Any:
    """Evaluate one bare expression (no `${{ }}` wrapper)."""
    return _Parser(expression, context).parse()


def render(template: str, context: dict[str, Any]) -> str:
    """Substitute every `${{ expression }}` in a workflow value."""
    return re.sub(
        r"\$\{\{(.*?)\}\}",
        lambda match: to_string(evaluate(match.group(1), context)),
        template,
    )


def resolve(value: Any, context: dict[str, Any]) -> Any:
    """A whole-value `${{ }}` keeps its type; other strings are rendered."""
    if isinstance(value, str):
        whole = re.fullmatch(r"\s*\$\{\{(.*)\}\}\s*", value, re.DOTALL)
        if whole and "${{" not in whole.group(1):
            return evaluate(whole.group(1), context)
        return render(value, context)
    return value


def github_context(
    event_name: str,
    ref: str,
    *,
    workflow: str = "Workflow",
    pr_number: int | None = None,
    run_id: int = 1,
) -> dict[str, Any]:
    """A `github` context with the fields the pinned expressions read."""
    ref_name = ref.split("/", 2)[2] if ref.count("/") >= 2 else ref
    event: dict[str, Any] = {}
    if pr_number is not None:
        event["pull_request"] = {"number": pr_number}
    return {
        "github": {
            "event_name": event_name,
            "ref": ref,
            "ref_name": ref_name,
            "workflow": workflow,
            "run_id": run_id,
            "event": event,
        }
    }
