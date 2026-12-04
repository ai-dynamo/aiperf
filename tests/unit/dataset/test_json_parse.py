# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native JSON parsing retains its contract across bounded process transfer."""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
import pickle
import threading
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import orjson
import psutil
import pytest
from pytest import param

from aiperf.dataset import json_parse
from aiperf.dataset.loader.sharegpt import ShareGPTLoader
from tests.unit.conftest import make_run_from_cli


def _isolated_document(value: str | bytes) -> str | bytes:
    """Force the real spawn route without changing its chunk budgets."""
    padding = " " * (json_parse._INLINE_CHARS + 1)
    return padding + value if isinstance(value, str) else padding.encode() + value


@pytest.mark.asyncio
@pytest.mark.parametrize("as_bytes", [False, True])
@pytest.mark.parametrize(
    "document",
    [
        param('[null,true,false,-0.0,1e-9,18446744073709551615,18446744073709551616,-9223372036854775809]', id="numbers"),
        param('{"a":1,"a":2,"empty":{},"list":[],"text":"é雪𝄞\\n"}', id="unicode-and-duplicates"),
        param('"scalar"', id="root-string"),
        param('null', id="root-null"),
    ],
)  # fmt: skip
async def test_parse_matches_orjson(document: str, as_bytes: bool) -> None:
    """Retain order, scalar types and native numeric rounding."""
    source = _isolated_document(document.encode() if as_bytes else document)
    actual = await json_parse.load_json_document(source)
    assert orjson.dumps(actual) == orjson.dumps(orjson.loads(source))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid",
    [
        param('[1,]', id="trailing-comma"),
        param('{"é":1,\r\n"x":}', id="coordinates"),
        param('{"é":1,\r\n"x":}'.encode(), id="bytes-coordinates"),
        param('["\\ud800"]', id="escaped-high-surrogate"),
        param('["\\udc00"]', id="escaped-low-surrogate"),
        param('[1e400]', id="infinite-number"),
        param('[NaN]', id="nan"),
        param('"\ud800"', id="raw-surrogate-str"),
        param(b'["\xff"]', id="invalid-utf8-bytes"),
    ],
)  # fmt: skip
async def test_parse_preserves_exact_orjson_error(invalid: str | bytes) -> None:
    """Keep the native error class, text, source and physical coordinates."""
    source = _isolated_document(invalid)
    with pytest.raises(orjson.JSONDecodeError) as expected:
        orjson.loads(source)
    with pytest.raises(orjson.JSONDecodeError) as actual:
        await json_parse.load_json_document(source)
    for attribute in ("msg", "doc", "pos", "lineno", "colno", "args"):
        assert getattr(actual.value, attribute) == getattr(expected.value, attribute)
    assert type(actual.value) is type(expected.value)
    assert str(actual.value) == str(expected.value)


@pytest.mark.asyncio
async def test_large_strings_and_keys_use_bounded_transfer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even one large scalar/key cannot become a whole native pickle frame."""
    value = {"雪𝄞" * 40_000: ["é\\\n" * 80_000, {"after": True}]}
    source = orjson.dumps(value)
    sizes = []
    original = json_parse._start_parser

    def start(path: str, is_text: bool) -> json_parse._Parser:
        parser = original(path, is_text)
        receive = parser.connection.recv_bytes

        def read(maxlength: int) -> bytes:
            data = receive(maxlength)
            sizes.append(len(data))
            return data

        parser.connection.recv_bytes = read
        return parser

    monkeypatch.setattr(json_parse, "_start_parser", start)
    actual = await json_parse.load_json_document(source)
    assert orjson.dumps(actual) == orjson.dumps(value)
    assert len(sizes) > 10
    assert max(sizes) <= json_parse._FRAME_BYTES


@pytest.mark.asyncio
async def test_parse_supports_native_decoder_depth() -> None:
    """The transport uses an explicit stack rather than a lower recursion cap."""
    source = _isolated_document("[" * 900 + "1" + "]" * 900)
    actual = await json_parse.load_json_document(source)
    for _ in range(900):
        assert isinstance(actual, list) and len(actual) == 1
        actual = actual[0]
    assert actual == 1


def _crash_worker(connection: Any, path: str, is_text: bool) -> None:
    os._exit(17)


def _incomplete_worker(connection: Any, path: str, is_text: bool) -> None:
    connection.send_bytes(
        pickle.dumps(("batch", [("open", False), ("value", 1)]), protocol=5)
    )
    connection.send_bytes(pickle.dumps(("done", None), protocol=5))
    connection.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("worker", [_crash_worker, _incomplete_worker])
async def test_crash_or_incomplete_transfer_never_returns_partial_data(
    worker: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject missing completion and unfinished containers with owned cleanup."""
    monkeypatch.setattr(json_parse, "_parse_worker", worker)
    with pytest.raises(RuntimeError, match="completing|incomplete"):
        await json_parse.load_json_document(_isolated_document("[1]"))


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["started", "batch"])
async def test_cancelled_parse_or_transfer_cleans_owned_process(
    phase: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancel the real parser/transfer, without a gate that releases its GIL."""
    source = orjson.dumps([{"text": "x" * 4096}] * 4096)
    resources = []
    original_start = json_parse._start_parser
    original_receive = json_parse._Parser.receive

    def start(path: str, is_text: bool) -> json_parse._Parser:
        parser = original_start(path, is_text)
        resources.append((parser.process.pid, Path(path).parent))
        return parser

    async def receive(self: json_parse._Parser) -> tuple[str, Any]:
        message = await original_receive(self)
        if message[0] == phase:
            asyncio.current_task().cancel()
        return message

    monkeypatch.setattr(json_parse, "_start_parser", start)
    monkeypatch.setattr(json_parse._Parser, "receive", receive)
    with pytest.raises(asyncio.CancelledError):
        await json_parse.load_json_document(source)
    assert len(resources) == 1
    pid, directory = resources[0]
    assert not psutil.pid_exists(pid)
    assert not directory.exists()


@pytest.mark.asyncio
async def test_repeated_cancellation_finishes_input_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second stop request cannot abandon a writer whose input already exists."""
    loop = asyncio.get_running_loop()
    written = asyncio.Event()
    release = threading.Event()
    directories = []
    prepare = json_parse._prepare_document

    def hold(document: str | bytes) -> str:
        directory = prepare(document)
        directories.append(Path(directory))
        loop.call_soon_threadsafe(written.set)
        if not release.wait(timeout=5):
            raise TimeoutError("test did not release input writer")
        return directory

    monkeypatch.setattr(json_parse, "_prepare_document", hold)
    task = asyncio.create_task(json_parse.load_json_document(_isolated_document("[]")))
    try:
        await asyncio.wait_for(written.wait(), timeout=10)
        task.cancel()
        await json_parse.yield_to_event_loop()
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=10)
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
    assert directories and all(not path.exists() for path in directories)


def _daemon_parent(connection: Any) -> None:
    try:
        result = asyncio.run(
            json_parse.load_json_document(_isolated_document('["daemon"]'))
        )
        connection.send((result, mp.current_process().daemon))
    finally:
        connection.close()


@pytest.mark.asyncio
async def test_parser_can_start_inside_real_daemon_process() -> None:
    """The existing scoped daemon override permits the one parser child."""
    context = mp.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_daemon_parent, args=(sender,), daemon=True)
    process.start()
    sender.close()
    try:
        result, remains_daemon = await asyncio.wait_for(
            asyncio.to_thread(receiver.recv), timeout=20
        )
        assert result == ["daemon"]
        assert remains_daemon is True
        await asyncio.to_thread(process.join, 5)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            await asyncio.to_thread(process.join, 5)
        receiver.close()
        process.close()


@pytest.mark.asyncio
async def test_sharegpt_load_validates_complete_large_document(
    monkeypatch: pytest.MonkeyPatch, mock_tokenizer_cls: type, cli_config: Any
) -> None:
    """The real public loader preserves order and rejects trailing bad data."""

    loader = ShareGPTLoader(
        run=make_run_from_cli(cli_config),
        tokenizer=mock_tokenizer_cls.from_pretrained("test-model"),
    )
    rows = [
        {"id": index, "conversations": [{"value": "NVIDIA question"}]}
        for index in range(1000)
    ]
    payload = orjson.dumps(rows).decode()
    monkeypatch.setattr(loader, "_load_dataset", AsyncMock(return_value=payload))
    assert await loader.load_dataset() == rows
    monkeypatch.setattr(
        loader, "_load_dataset", AsyncMock(return_value=payload + " garbage")
    )
    with pytest.raises(orjson.JSONDecodeError) as expected:
        orjson.loads(payload + " garbage")
    with pytest.raises(orjson.JSONDecodeError) as actual:
        await loader.load_dataset()
    assert (actual.value.args, actual.value.pos, actual.value.doc) == (
        expected.value.args,
        expected.value.pos,
        expected.value.doc,
    )
