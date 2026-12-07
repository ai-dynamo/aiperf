# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Parse large public JSON documents without a document-sized parent GIL hold."""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import logging
import multiprocessing as mp
import pickle
import shutil
import tempfile
import time
from collections.abc import Iterator
from itertools import chain
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any

import orjson

from aiperf.common.parent_death_watchdog import start_parent_death_watchdog
from aiperf.common.utils import (
    allow_daemon_children,
    load_json_str,
    yield_to_event_loop,
)

_INLINE_CHARS = 16 * 1024
_FRAME_BYTES = 64 * 1024
_BATCH_BYTES = _FRAME_BYTES // 2
_STRING_CHARS = (_BATCH_BYTES - 128) // 4


def _events(value: Any) -> Iterator[tuple[str, Any]]:
    """Flatten only parsed JSON types; split even individual strings and keys."""
    stack = [iter([value])]
    while stack:
        try:
            item = next(stack[-1])
        except StopIteration:
            stack.pop()
            if stack:
                yield "close", None
            continue
        if isinstance(item, dict):
            yield "open", True
            stack.append(chain.from_iterable(item.items()))
        elif isinstance(item, list):
            yield "open", False
            stack.append(iter(item))
        elif isinstance(item, str):
            for start in range(0, max(1, len(item)), _STRING_CHARS):
                end = start + _STRING_CHARS
                yield "string", (item[start:end], end >= len(item))
        else:
            yield "value", item


def _send_batch(connection: Connection, batch: list[tuple[str, Any]]) -> None:
    encoded = pickle.dumps(("batch", batch), protocol=5)
    if len(encoded) > _FRAME_BYTES:
        raise RuntimeError("JSON parser frame exceeded its transfer budget")
    connection.send_bytes(encoded)


def _send_tree(connection: Connection, value: Any) -> None:
    batch: list[tuple[str, Any]] = []
    size = 0
    for event in _events(value):
        cost = 64 + (len(event[1][0]) * 4 if event[0] == "string" else 0)
        if batch and size + cost > _BATCH_BYTES:
            _send_batch(connection, batch)
            batch, size = [], 0
        batch.append(event)
        size += cost
    if batch:
        _send_batch(connection, batch)


def _parse_worker(connection: Connection, path: str, is_text: bool) -> None:
    """Own the native parse; never return its graph as one pickle message."""
    start_parent_death_watchdog("JSON parser", 1, logging.getLogger(__name__))
    try:
        if is_text:
            with open(
                path, encoding="utf-8", errors="surrogatepass", newline=""
            ) as source:
                document = source.read()
        else:
            document = Path(path).read_bytes()
        connection.send_bytes(pickle.dumps(("started", None), protocol=5))
        started = time.monotonic_ns()
        try:
            value = load_json_str(document)
        except orjson.JSONDecodeError as error:
            connection.send_bytes(
                pickle.dumps(("parsed", (started, time.monotonic_ns())), protocol=5)
            )
            connection.send_bytes(
                pickle.dumps(
                    (
                        "json_error",
                        (
                            error.msg,
                            error.pos,
                            error.lineno,
                            error.colno,
                            error.args,
                            bool(error.doc),
                        ),
                    ),
                    protocol=5,
                )
            )
            return
        finished = time.monotonic_ns()
        del document
        connection.send_bytes(pickle.dumps(("parsed", (started, finished)), protocol=5))
        _send_tree(connection, value)
        connection.send_bytes(pickle.dumps(("done", None), protocol=5))
    except (BrokenPipeError, EOFError):
        pass
    finally:
        connection.close()


class _Tree:
    """Reconstruct one validated JSON value from bounded native-value batches."""

    def __init__(self) -> None:
        self.stack: list[Any] = [[]]
        self.keys: list[str | None] = [None]
        self.parts: list[str] = []

    def _append(self, value: Any) -> None:
        container = self.stack[-1]
        if isinstance(container, list):
            container.append(value)
        elif self.keys[-1] is None:
            self.keys[-1] = value
        else:
            container[self.keys[-1]] = value
            self.keys[-1] = None

    def apply(self, event: tuple[str, Any]) -> None:
        kind, value = event
        if kind == "value":
            self._append(value)
        elif kind == "open":
            container = {} if value else []
            self._append(container)
            self.stack.append(container)
            self.keys.append(None)
        elif kind == "close":
            self.stack.pop()
            self.keys.pop()
        elif kind == "string":
            part, final = value
            self.parts.append(part)
            if final:
                self._append("".join(self.parts))
                self.parts.clear()
        else:
            raise RuntimeError(f"Unknown JSON parser event {kind!r}")

    def finish(self) -> Any:
        if len(self.stack) != 1 or len(self.stack[0]) != 1 or self.parts:
            raise RuntimeError("JSON parser returned an incomplete document")
        return self.stack[0][0]


class _Parser:
    """Own the single child and any receive already running in a thread."""

    def __init__(self, process: BaseProcess, connection: Connection) -> None:
        self.process = process
        self.connection = connection
        self.pending: asyncio.Task[bytes] | None = None
        self.completed = False

    async def receive(self) -> tuple[str, Any]:
        self.pending = asyncio.create_task(
            asyncio.to_thread(self.connection.recv_bytes, _FRAME_BYTES)
        )
        encoded = await asyncio.shield(self.pending)
        self.pending = None
        return pickle.loads(encoded)

    async def close(self) -> None:
        await asyncio.to_thread(_stop_process, self.process, self.completed)
        if self.pending is not None:
            with contextlib.suppress(EOFError, OSError):
                await self.pending
        self.connection.close()
        self.process.close()


def _stop_process(process: BaseProcess, completed: bool) -> None:
    if completed:
        process.join(timeout=0.2)
    if process.is_alive():
        process.terminate()
    process.join(timeout=1)
    if process.is_alive():
        process.kill()
        process.join(timeout=1)
    if process.is_alive():
        raise RuntimeError("JSON parser worker did not stop")


def _start_parser(path: str, is_text: bool) -> _Parser:
    context = mp.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(
        target=_parse_worker, args=(sender, path, is_text), daemon=True
    )
    try:
        with allow_daemon_children():
            process.start()
    except BaseException:
        receiver.close()
        raise
    finally:
        sender.close()
    return _Parser(process, receiver)


def _write_document(path: str, document: str | bytes) -> None:
    with open(path, "wb") as target:
        for start in range(0, len(document), _INLINE_CHARS):
            part = document[start : start + _INLINE_CHARS]
            target.write(
                part.encode("utf-8", "surrogatepass") if isinstance(part, str) else part
            )


def _prepare_document(document: str | bytes) -> str:
    directory = tempfile.mkdtemp(prefix="aiperf-json-")
    try:
        _write_document(str(Path(directory) / "document.json"), document)
    except BaseException:
        shutil.rmtree(directory)
        raise
    return directory


def _decoded_parts(document: bytes) -> Iterator[str]:
    decoder = codecs.getincrementaldecoder("utf-8")()
    for start in range(0, len(document), _INLINE_CHARS):
        yield decoder.decode(document[start : start + _INLINE_CHARS])
    yield decoder.decode(b"", final=True)


def _json_error(
    metadata: tuple[str, int, int, int, tuple, bool], source: str
) -> orjson.JSONDecodeError:
    message, position, line, column, args, _ = metadata
    error = orjson.JSONDecodeError(message, "", 0)
    error.doc, error.pos, error.lineno, error.colno = source, position, line, column
    error.args = args
    return error


async def _decode_error(
    metadata: tuple[str, int, int, int, tuple, bool], document: str | bytes
) -> orjson.JSONDecodeError:
    source = ""
    if metadata[-1]:
        if isinstance(document, str):
            source = document
        else:
            parts = []
            for part in _decoded_parts(document):
                parts.append(part)
                await yield_to_event_loop()
            source = "".join(parts)
    return _json_error(metadata, source)


async def _receive_document(parser: _Parser, document: str | bytes) -> Any:
    tree = _Tree()
    while True:
        try:
            kind, value = await parser.receive()
        except EOFError as error:
            raise RuntimeError(
                "JSON parser worker exited before completing the document"
            ) from error
        if kind == "batch":
            for event in value:
                tree.apply(event)
        elif kind == "json_error":
            parser.completed = True
            raise await _decode_error(value, document)
        elif kind == "done":
            parser.completed = True
            return tree.finish()
        elif kind not in ("started", "parsed"):
            raise RuntimeError(f"Unknown JSON parser message {kind!r}")
        await yield_to_event_loop()


async def _cleanup(
    writer: asyncio.Task[str], starter: asyncio.Task[_Parser] | None
) -> None:
    directory = None
    try:
        directory = await writer
        if starter is not None:
            parser = await starter
            await parser.close()
    finally:
        if directory is not None:
            await asyncio.to_thread(shutil.rmtree, directory)


async def _finish_cleanup(task: asyncio.Task[None]) -> None:
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    task.result()
    if cancelled:
        raise asyncio.CancelledError


async def load_json_document(document: str | bytes) -> Any:
    """Keep native parse/IPC calls bounded in the parent while retaining orjson semantics."""
    if len(document) <= _INLINE_CHARS:
        return await asyncio.to_thread(load_json_str, document)
    writer = asyncio.create_task(asyncio.to_thread(_prepare_document, document))
    directory = None
    starter: asyncio.Task[_Parser] | None = None
    parser = None
    try:
        directory = await asyncio.shield(writer)
        path = str(Path(directory) / "document.json")
        starter = asyncio.create_task(
            asyncio.to_thread(_start_parser, path, isinstance(document, str))
        )
        parser = await asyncio.shield(starter)
        return await _receive_document(parser, document)
    finally:
        await _finish_cleanup(asyncio.create_task(_cleanup(writer, starter)))


def _receive_document_sync(parser: _Parser, document: str | bytes) -> Any:
    tree = _Tree()
    while True:
        try:
            kind, value = pickle.loads(parser.connection.recv_bytes(_FRAME_BYTES))
        except EOFError as error:
            raise RuntimeError(
                "JSON parser worker exited before completing the document"
            ) from error
        if kind == "batch":
            for event in value:
                tree.apply(event)
        elif kind == "json_error":
            parser.completed = True
            source = ""
            if value[-1]:
                source = (
                    document
                    if isinstance(document, str)
                    else "".join(_decoded_parts(document))
                )
            raise _json_error(value, source)
        elif kind == "done":
            parser.completed = True
            return tree.finish()
        elif kind not in ("started", "parsed"):
            raise RuntimeError(f"Unknown JSON parser message {kind!r}")


def load_json_document_sync(document: str | bytes) -> Any:
    """Parse from synchronous composition threads with the same bounded child protocol."""
    if len(document) <= _INLINE_CHARS:
        return load_json_str(document)
    directory = _prepare_document(document)
    parser = None
    try:
        path = str(Path(directory) / "document.json")
        parser = _start_parser(path, isinstance(document, str))
        return _receive_document_sync(parser, document)
    finally:
        try:
            if parser is not None:
                try:
                    _stop_process(parser.process, parser.completed)
                finally:
                    parser.connection.close()
                    parser.process.close()
        finally:
            shutil.rmtree(directory)
