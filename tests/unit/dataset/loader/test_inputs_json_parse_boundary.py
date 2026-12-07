# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Large custom inputs retain their native JSON and loader contracts."""

import multiprocessing as mp
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import orjson
import pytest
from pytest import param

from aiperf.config.flags import CLIConfig
from aiperf.dataset import json_parse
from aiperf.dataset.composer.custom import CustomDatasetComposer
from aiperf.dataset.loader.inputs_json import InputsJsonPayloadLoader
from aiperf.plugin.enums import CustomDatasetType
from tests.unit.conftest import make_run_from_cli


@pytest.mark.parametrize("pretty", [False, True])
def test_large_inputs_probe_load_and_inference_preserve_payload(
    tmp_path: Path, pretty: bool, default_cfg: CLIConfig
) -> None:
    """Both JSON layouts retain authored values through all three entrypoints."""
    payload = {
        "messages": [{"role": "user", "content": "雪𝄞" * 10_000}],
        "metadata": {"integer": 18446744073709551615, "float": -0.0},
    }
    source = orjson.dumps(
        {"data": [{"session_id": "authored", "payloads": [payload]}]},
        option=orjson.OPT_INDENT_2 if pretty else 0,
    )
    path = tmp_path / "inputs.json"
    path.write_bytes(source)
    loader = InputsJsonPayloadLoader(filename=path, cfg=default_cfg)
    assert loader.can_load(filename=path)
    actual = loader.load_dataset()
    assert orjson.dumps(actual["authored"][0].payloads[0]) == orjson.dumps(payload)
    conversations = loader.convert_to_conversations(actual)
    assert conversations[0].session_id == "authored"
    assert conversations[0].turns[0].raw_payload == payload
    composer = CustomDatasetComposer(
        run=make_run_from_cli(
            CLIConfig(model_names=["test-model"], input_file=str(path))
        ),
        tokenizer=None,
    )
    assert composer._infer_dataset_type(str(path)) == CustomDatasetType.INPUTS_JSON


@pytest.mark.parametrize(
    "suffix",
    [
        param(b" trailing", id="trailing-garbage"),
        param(b'\n{"other":true}', id="second-document"),
    ],
)  # fmt: skip
def test_large_inputs_reject_trailing_document_with_native_error(
    tmp_path: Path, suffix: bytes, default_cfg: CLIConfig
) -> None:
    """A plausible first object never hides invalid remaining file contents."""
    source = (
        b'{"data":[{"session_id":"s","payloads":[{"text":"'
        + b"x" * 20_000
        + b'"}]}]}'
        + suffix
    )
    path = tmp_path / "inputs.json"
    path.write_bytes(source)
    assert not InputsJsonPayloadLoader.can_load(filename=path)
    loader = InputsJsonPayloadLoader(filename=path, cfg=default_cfg)
    with pytest.raises(orjson.JSONDecodeError) as expected:
        orjson.loads(source)
    with pytest.raises(orjson.JSONDecodeError) as actual:
        loader.load_dataset()
    for field in ("msg", "doc", "pos", "lineno", "colno", "args"):
        assert getattr(actual.value, field) == getattr(expected.value, field)
    assert str(actual.value) == str(expected.value)


@pytest.mark.parametrize(
    "document",
    [
        param('{"é":1,"é":2,"v":[null,false,-0.0,18446744073709551616]}', id="native-values"),
    ],
)  # fmt: skip
def test_sync_parser_preserves_native_values(document: str) -> None:
    """The synchronous caller shares the same native scalar and depth semantics."""
    source = " " * (json_parse._INLINE_CHARS + 1) + document
    assert orjson.dumps(json_parse.load_json_document_sync(source)) == orjson.dumps(
        orjson.loads(source)
    )


def test_sync_parser_preserves_native_depth() -> None:
    """The protocol does not impose a lower nesting limit than the decoder."""
    source = " " * (json_parse._INLINE_CHARS + 1) + "[" * 900 + "1" + "]" * 900
    actual = json_parse.load_json_document_sync(source)
    for _ in range(900):
        assert isinstance(actual, list) and len(actual) == 1
        actual = actual[0]
    assert actual == 1


@pytest.mark.parametrize(
    "invalid",
    [
        param('{"é":1,\r\n"x":}', id="text-coordinates"),
        param('{"é":1,\r\n"x":}'.encode(), id="bytes-coordinates"),
        param(b'["\\ud800"]', id="escaped-surrogate"),
        param(b'["\xff"]', id="invalid-utf8"),
    ],
)  # fmt: skip
def test_sync_parser_preserves_native_error(invalid: str | bytes) -> None:
    """Keep exact exception metadata, including invalid UTF-8's empty document."""
    padding = " " * (json_parse._INLINE_CHARS + 1)
    source = (
        padding + invalid if isinstance(invalid, str) else padding.encode() + invalid
    )
    with pytest.raises(orjson.JSONDecodeError) as expected:
        orjson.loads(source)
    with pytest.raises(orjson.JSONDecodeError) as actual:
        json_parse.load_json_document_sync(source)
    for field in ("msg", "doc", "pos", "lineno", "colno", "args"):
        assert getattr(actual.value, field) == getattr(expected.value, field)
    assert str(actual.value) == str(expected.value)


def test_sync_parser_cleans_worker_and_input_after_transfer_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interrupted synchronous consumer still owns and reaps its parser."""
    resources: list[tuple[json_parse._Parser, Path]] = []
    stopped_at_close: list[tuple[int | None, bool]] = []
    start = json_parse._start_parser

    def capture(path: str, is_text: bool) -> json_parse._Parser:
        parser = start(path, is_text)
        resources.append((parser, Path(path).parent))
        close = parser.process.close

        def observe_close() -> None:
            stopped_at_close.append(
                (parser.process.exitcode, parser.process.is_alive())
            )
            close()

        monkeypatch.setattr(parser.process, "close", observe_close)
        return parser

    def fail(self: Any, event: Any) -> None:
        raise ValueError("interrupted consumer")

    monkeypatch.setattr(json_parse, "_start_parser", capture)
    monkeypatch.setattr(json_parse._Tree, "apply", fail)
    with pytest.raises(ValueError, match="interrupted consumer"):
        json_parse.load_json_document_sync('"' + "x" * 100_000 + '"')
    assert len(resources) == 1
    parser, directory = resources[0]
    assert len(stopped_at_close) == 1
    exitcode, alive = stopped_at_close[0]
    assert exitcode is not None
    assert alive is False
    assert parser.connection.closed
    with pytest.raises(ValueError, match="process object is closed"):
        parser.process.is_alive()
    assert not directory.exists()


def _daemon_sync_parent(connection: Connection) -> None:
    try:
        document = " " * (json_parse._INLINE_CHARS + 1) + '["daemon"]'
        connection.send(
            (json_parse.load_json_document_sync(document), mp.current_process().daemon)
        )
    finally:
        connection.close()


def test_sync_parser_supports_real_daemon_parent() -> None:
    """Scoped child permission works for the real synchronous service context."""
    context = mp.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_daemon_sync_parent, args=(sender,), daemon=True)
    process.start()
    sender.close()
    try:
        assert receiver.poll(20), "daemon parser did not finish"
        value, remains_daemon = receiver.recv()
        assert value == ["daemon"]
        assert remains_daemon is True
        process.join(5)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)
        receiver.close()
        process.close()


@pytest.mark.parametrize("padding", [0, 20_000], ids=["inline", "isolated"])
def test_inputs_json_decode_errors_do_not_log_private_document(
    tmp_path: Path,
    default_cfg: CLIConfig,
    capfd: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    padding: int,
) -> None:
    """Both probing and explicit loading retain silent native decoder errors."""
    private = "private-input-sentinel-4831368933"
    source = ('{"credential":"' + private + '",' + " " * padding).encode()
    path = tmp_path / "inputs.json"
    path.write_bytes(source)
    assert not InputsJsonPayloadLoader.can_load(filename=path)
    loader = InputsJsonPayloadLoader(filename=path, cfg=default_cfg)
    with pytest.raises(orjson.JSONDecodeError) as expected:
        orjson.loads(source)
    with pytest.raises(orjson.JSONDecodeError) as actual:
        loader.load_dataset()
    for field in ("msg", "doc", "pos", "lineno", "colno", "args"):
        assert getattr(actual.value, field) == getattr(expected.value, field)
    captured = capfd.readouterr()
    assert private not in captured.out + captured.err + caplog.text
