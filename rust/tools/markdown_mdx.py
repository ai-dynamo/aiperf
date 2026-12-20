# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MDX-safe Markdown for generated documentation pages."""

from __future__ import annotations

import re

# Fern renders these documents through an MDX compiler, which reads a bare
# `<name>` placeholder as a JSX tag and `{...}` as an expression. Escape them in
# prose; fenced code, inline code, HTML comments and real HTML tags stay as
# written. A backslash escape renders as the plain character on GitHub too.
_HTML_TAG = (
    "a|img|br|details|summary|sup|sub|div|span|p|kbd|code|pre|table|tr|td|th|"
    "thead|tbody|ul|ol|li|em|strong|b|i|hr|picture|source|video|audio|iframe"
)
_BARE_LT = re.compile(r"(?<!\\)<(?!!--|/?(?:" + _HTML_TAG + r")\b)")
_INLINE_CODE = re.compile(r"(`+)[\s\S]*?(?<!`)\1(?!`)")
_COMMENT = re.compile(r"<!--[\s\S]*?-->")
_FENCE = re.compile(r"[ \t]*(`{3,}|~{3,})")


def _escape_prose_line(line: str) -> str:
    kept: list[str] = []

    def keep(match: re.Match[str]) -> str:
        kept.append(match.group(0))
        return f"\0{len(kept) - 1}\0"

    text = _INLINE_CODE.sub(keep, _COMMENT.sub(keep, line))
    text = re.sub(r"(?<!\\)([{}])", r"\\\1", text)
    text = _BARE_LT.sub(r"\\<", text)
    return re.sub("\0(\\d+)\0", lambda match: kept[int(match.group(1))], text)


def escape_mdx(content: bytes) -> bytes:
    """Escape MDX-significant `<`, `{` and `}` outside code in a Markdown document.

    Prose is escaped one paragraph at a time (a run of lines between blank
    lines and fences), so an inline code span or HTML comment that wraps onto a
    second line is kept as written. A table row is its own block.
    """
    out: list[str] = []
    paragraph: list[str] = []
    fence: str | None = None

    def flush() -> None:
        if paragraph:
            out.append(_escape_prose_line("".join(paragraph)))
            paragraph.clear()

    for line in content.decode("utf-8").splitlines(keepends=True):
        opener = _FENCE.match(line)
        if fence is None and opener:
            flush()
            fence = opener.group(1)
            out.append(line)
        elif fence is not None:
            stripped = line.strip()
            if stripped.startswith(fence) and not stripped.strip(fence[0]):
                fence = None
            out.append(line)
        elif not line.strip():
            flush()
            out.append(line)
        elif line.lstrip().startswith("|"):
            # A table row cannot wrap, so it is its own block: a stray backtick
            # in one cell must not pair with a backtick in the next row.
            flush()
            out.append(_escape_prose_line(line))
        else:
            paragraph.append(line)
    flush()
    return "".join(out).encode("utf-8")
