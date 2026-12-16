# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Large custom inputs retain their native JSON and loader contracts."""

from pathlib import Path

import orjson
import pytest
from pytest import param

from aiperf.config.flags import CLIConfig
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


@pytest.mark.parametrize("padding", [0, 20_000], ids=["small", "large"])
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
