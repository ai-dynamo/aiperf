# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stream dataset JSON without a document-sized GIL-held encoder call."""

import asyncio
from collections.abc import AsyncIterator, Iterable, Iterator
from itertools import islice
from typing import Any

import orjson

_CHUNK_SIZE = 1024 * 1024
_STRING_CHARS = (_CHUNK_SIZE - 2) // 6  # A control character expands to six bytes.
# Conservative upper bounds for encoding a small subtree in a single native
# orjson.dumps call. Even worst-case 6x control-character escaping (~768 KiB)
# plus 256 items with depth-32 indentation (~25 KiB) stays well below _CHUNK_SIZE.
_DIRECT_MAX_ITEMS = 256
_DIRECT_MAX_CHARS = 131_072
_DIRECT_MAX_DEPTH = 32
_HALF_MAX_ITEMS = _DIRECT_MAX_ITEMS // 2
_HALF_MAX_CHARS = _DIRECT_MAX_CHARS // 2
_NONE_TYPE = type(None)


def _is_scalar_type(t: type) -> bool:
    """Strict identity check for JSON scalar types (immune to custom metaclass __eq__)."""
    return t is int or t is float or t is bool or t is _NONE_TYPE


def _is_container_type(t: type) -> bool:
    """Strict identity check for built-in JSON container types."""
    return t is dict or t is list or t is tuple


def _is_all_scalars(container: list[Any] | tuple[Any, ...]) -> bool:
    """Return True if every element in a non-empty sequence is a built-in scalar.

    Single-pass identity check with locally bound types: avoids custom
    metaclass ``__eq__`` / ``__hash__`` calls and avoids a second pass on
    mixed scalar sequences.
    """
    if not container:
        return False
    _type = type
    _int = int
    _float = float
    _bool = bool
    _none = _NONE_TYPE
    first_type = _type(container[0])
    if (
        first_type is not _int
        and first_type is not _float
        and first_type is not _bool
        and first_type is not _none
    ):
        return False
    for elem in container:
        t = _type(elem)
        if (
            t is not first_type
            and t is not _int
            and t is not _float
            and t is not _bool
            and t is not _none
        ):
            return False
    return True


def _mark_chain(node_id: int, parents: dict[int, int], skip_direct: set[int]) -> None:
    """Mark ``node_id`` and its ancestors in ``skip_direct`` (cycle- and DAG-safe)."""
    seen: set[int] = set()
    cur_id = node_id
    while cur_id and cur_id not in seen:
        seen.add(cur_id)
        skip_direct.add(cur_id)
        cur_id = parents.get(cur_id, 0)


def _mark_heavy_ancestors(
    node_id: int,
    items: int,
    chars: int,
    *,
    parents: dict[int, int],
    entry_stats: dict[int, tuple[int, int]],
    skip_direct: set[int],
) -> None:
    """Mark ancestors whose subtree contributed over half of either budget.

    Uses a local ``seen`` set so cyclic ``parents`` graphs terminate and shared
    DAG subtrees still mark newly traversed ancestor chains. Note that marking
    over-half ancestors is a conservative speed heuristic (never affects output).
    """
    seen: set[int] = set()
    cur_id = node_id
    while cur_id:
        if cur_id in seen:
            skip_direct.update(seen)
            break
        seen.add(cur_id)
        entry = entry_stats.get(cur_id)
        if entry is None:
            break
        if items - entry[0] > _HALF_MAX_ITEMS or chars - entry[1] > _HALF_MAX_CHARS:
            skip_direct.add(cur_id)
        cur_id = parents.get(cur_id, 0)


def _account_str_chars(
    s: str,
    chars: int,
    items: int,
    *,
    owner_id: int,
    parents: dict[int, int],
    entry_stats: dict[int, tuple[int, int]],
    skip_direct: set[int],
) -> int | None:
    """Charge ``len(s)`` against ``_DIRECT_MAX_CHARS`` and mark overflowing ancestors."""
    s_len = len(s)
    if s_len > _DIRECT_MAX_CHARS:
        _mark_chain(owner_id, parents, skip_direct)
        return None
    chars += s_len
    if chars > _DIRECT_MAX_CHARS:
        _mark_heavy_ancestors(
            owner_id,
            items,
            chars,
            parents=parents,
            entry_stats=entry_stats,
            skip_direct=skip_direct,
        )
        return None
    return chars


def _enqueue_direct_children(
    container: dict[Any, Any] | list[Any] | tuple[Any, ...],
    child_depth: int,
    stack: list[tuple[Any, int, int]],
    *,
    items: int,
    chars: int,
    parents: dict[int, int],
    entry_stats: dict[int, tuple[int, int]],
    skip_direct: set[int],
) -> int | None:
    """Validate container children and push non-scalars onto ``stack``."""
    parent_id = id(container)
    if container and child_depth > _DIRECT_MAX_DEPTH:
        _mark_chain(parent_id, parents, skip_direct)
        return None
    if type(container) is dict:
        for k, v in container.items():
            if type(k) is not str:
                _mark_chain(parent_id, parents, skip_direct)
                return None
            next_chars = _account_str_chars(
                k,
                chars,
                items,
                owner_id=parent_id,
                parents=parents,
                entry_stats=entry_stats,
                skip_direct=skip_direct,
            )
            if next_chars is None:
                return None
            chars = next_chars
            stack.append((v, child_depth, parent_id))
        return chars
    if _is_all_scalars(container):
        return chars
    for elem in container:
        stack.append((elem, child_depth, parent_id))
    return chars


def _fits_direct_orjson(value: Any, *, depth: int, skip_direct: set[int]) -> bool:
    """Return True if ``value`` is a small, bounded subtree safe for one orjson.dumps."""
    if depth > _DIRECT_MAX_DEPTH or id(value) in skip_direct:
        return False
    items = 0
    chars = 0
    parents: dict[int, int] = {}
    entry_stats: dict[int, tuple[int, int]] = {}
    stack: list[tuple[Any, int, int]] = [(value, depth, 0)]
    while stack:
        cur, cur_depth, parent_id = stack.pop()
        if cur_depth > _DIRECT_MAX_DEPTH:
            _mark_chain(parent_id, parents, skip_direct)
            return False
        t = type(cur)
        if t is str:
            next_chars = _account_str_chars(
                cur,
                chars,
                items,
                owner_id=parent_id,
                parents=parents,
                entry_stats=entry_stats,
                skip_direct=skip_direct,
            )
            if next_chars is None:
                return False
            chars = next_chars
            continue
        if _is_scalar_type(t):
            continue
        if not _is_container_type(t):
            _mark_chain(parent_id, parents, skip_direct)
            return False
        cur_id = id(cur)
        parents[cur_id] = parent_id
        entry_stats[cur_id] = (items, chars)
        items += 1 + len(cur)
        if items > _DIRECT_MAX_ITEMS:
            _mark_heavy_ancestors(
                cur_id,
                items,
                chars,
                parents=parents,
                entry_stats=entry_stats,
                skip_direct=skip_direct,
            )
            return False
        next_chars = _enqueue_direct_children(
            cur,
            cur_depth + 1,
            stack,
            items=items,
            chars=chars,
            parents=parents,
            entry_stats=entry_stats,
            skip_direct=skip_direct,
        )
        if next_chars is None:
            return False
        chars = next_chars
    return True


def _string_parts(value: str) -> Iterator[bytes]:
    """Escape even a single large string through bounded orjson calls."""
    if len(value) <= _STRING_CHARS:
        yield orjson.dumps(value)
        return
    yield b'"'
    for start in range(0, len(value), _STRING_CHARS):
        yield orjson.dumps(value[start : start + _STRING_CHARS])[1:-1]
    yield b'"'


def _iter_array_batches(value: Any) -> Iterator[Any]:
    """Yield slices of up to 1024 elements without islice overhead on list/tuple."""
    if type(value) is list or type(value) is tuple:
        for start in range(0, len(value), 1024):
            yield value[start : start + 1024]
        return
    items = iter(value)
    while batch := tuple(islice(items, 1024)):
        yield batch


def _array_parts(
    value: Any, *, pretty: bool, depth: int, skip_direct: set[int]
) -> Iterator[bytes]:
    """Batch numeric arrays and stream other elements recursively."""
    yield b"["
    first = True
    for batch in _iter_array_batches(value):
        # Numeric batches stay below one MiB even at the maximum indentation.
        if depth < 254 and _is_all_scalars(batch):
            if not first:
                yield b","
            encoded = orjson.dumps(batch, option=orjson.OPT_INDENT_2 if pretty else 0)
            if pretty and depth:
                encoded = encoded.replace(b"\n", b"\n" + b"  " * depth)
            yield encoded[1 : -(2 * depth + 2) if pretty else -1]
        else:
            for item in batch:
                if not first:
                    yield b","
                if pretty:
                    yield b"\n" + b"  " * (depth + 1)
                yield from _parts(
                    item, pretty=pretty, depth=depth + 1, skip_direct=skip_direct
                )
                first = False
        first = False
    if pretty and not first:
        yield b"\n" + b"  " * depth
    yield b"]"


def _object_parts(
    value: dict, *, pretty: bool, depth: int, skip_direct: set[int]
) -> Iterator[bytes]:
    """Stream object members in insertion order, including large keys."""
    yield b"{"
    first = True
    for key, item in value.items():
        if type(key) is not str:
            raise orjson.JSONEncodeError("Dict key must be str")
        if not first:
            yield b","
        if pretty:
            yield b"\n" + b"  " * (depth + 1)
        yield from _string_parts(key)
        yield b": " if pretty else b":"
        yield from _parts(item, pretty=pretty, depth=depth + 1, skip_direct=skip_direct)
        first = False
    if pretty and not first:
        yield b"\n" + b"  " * depth
    yield b"}"


def _parts(
    value: Any,
    *,
    pretty: bool,
    depth: int = 0,
    skip_direct: set[int] | None = None,
) -> Iterator[bytes]:
    """Stream containers while retaining orjson's scalar encoding."""
    if depth > 254:
        raise orjson.JSONEncodeError("Recursion limit reached")
    if isinstance(value, str):
        yield from _string_parts(value)
        return
    if skip_direct is None:
        skip_direct = set()
    t = type(value)
    if _is_container_type(t) and _fits_direct_orjson(
        value, depth=depth, skip_direct=skip_direct
    ):
        data = orjson.dumps(value, option=orjson.OPT_INDENT_2 if pretty else 0)
        yield data.replace(b"\n", b"\n" + b"  " * depth) if pretty and depth else data
    elif isinstance(value, dict):
        yield from _object_parts(
            value, pretty=pretty, depth=depth, skip_direct=skip_direct
        )
        skip_direct.discard(id(value))
    elif isinstance(value, (list, Iterator)) or t is tuple:
        yield from _array_parts(
            value, pretty=pretty, depth=depth, skip_direct=skip_direct
        )
        skip_direct.discard(id(value))
    else:
        data = orjson.dumps(value, option=orjson.OPT_INDENT_2 if pretty else 0)
        yield data.replace(b"\n", b"\n" + b"  " * depth) if pretty and depth else data


def _chunks(parts: Iterator[bytes]) -> Iterator[tuple[bytes, bool]]:
    """Batch small JSON tokens to avoid a thread handoff for every scalar.

    Flags the final chunk so the caller skips a handoff just to see exhaustion.
    """
    buffer = bytearray()
    for part in parts:
        if len(buffer) + len(part) > _CHUNK_SIZE:
            yield bytes(buffer), False
            buffer.clear()
        buffer.extend(part)
    yield bytes(buffer), True


async def _iter_chunks(parts: Iterator[bytes]) -> AsyncIterator[bytes]:
    """Produce each chunk on a worker thread."""
    chunks = _chunks(parts)
    last = False
    while not last:
        chunk, last = await asyncio.to_thread(next, chunks)
        if chunk:
            yield chunk


async def iter_json_bytes(value: Any, *, pretty: bool = False) -> AsyncIterator[bytes]:
    """Yield JSON chunks with orjson's compact or two-space-indented formatting.

    Small bounded subtrees encode in one native call; large containers stream
    recursively while string slices and numeric batches bound each call.
    """
    async for chunk in _iter_chunks(_parts(value, pretty=pretty)):
        yield chunk


def json_parts(value: Any) -> Iterator[bytes]:
    """Compact JSON of ``value`` as parts, each from a bounded native call."""
    return _parts(value, pretty=False)


async def iter_record_chunks(
    records: Iterable[Iterable[bytes]], sizes: list[int]
) -> AsyncIterator[bytes]:
    """Yield the parts of each record back to back.

    Small records share a chunk, and so a thread handoff, instead of paying one
    each. Records are consumed on the worker thread, so lazy encoding stays off
    the event loop. Appends each record's byte size to ``sizes`` once produced.
    """

    def parts() -> Iterator[bytes]:
        for record in records:
            size = 0
            for part in record:
                size += len(part)
                yield part
            sizes.append(size)

    async for chunk in _iter_chunks(parts()):
        yield chunk
