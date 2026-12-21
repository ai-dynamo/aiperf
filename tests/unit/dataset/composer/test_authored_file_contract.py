# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Authored-file diagnostics and documented dataset sizing semantics."""

import gzip
from io import StringIO
from pathlib import Path

import orjson
import pytest

from aiperf.common.record_files import iter_jsonl_records_with_lines
from aiperf.config import BenchmarkRun
from aiperf.config.dataset import FileDataset
from aiperf.config.dataset.trace import SynthesisConfig
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.dataset.composer.custom import CustomDatasetComposer
from aiperf.dataset.loader import (
    MultiTurnDatasetLoader,
    RandomPoolDatasetLoader,
    SingleTurnDatasetLoader,
)
from aiperf.dataset.loader.base_loader import BaseFileLoader
from aiperf.endpoints.nim_rankings import NIMRankingsEndpoint
from aiperf.orchestrator.local_executor import LocalSubprocessExecutor
from aiperf.plugin.enums import CustomDatasetType, EndpointType
from aiperf.timing.config import TimingConfig
from tests.unit.dataset.composer.conftest import make_run
from tests.unit.endpoints.conftest import create_model_endpoint, create_request_info


@pytest.mark.parametrize(
    "loader,record,location",
    [
        (SingleTurnDatasetLoader, {"text": "hello", "max_tokens": 5}, "record 1"),
        (MultiTurnDatasetLoader, {"turns": [{"text": "hello"}], "typo": 1}, "record 1"),
        (
            MultiTurnDatasetLoader,
            {"turns": [{"text": "hello", "max_tokens": 5}]},
            "turn 1",
        ),
        (RandomPoolDatasetLoader, {"text": "hello", "max_tokens": 5}, "record 1"),
    ],
)
def test_unknown_fields_rejected_after_tolerant_detection(loader, record, location):
    kind = {
        SingleTurnDatasetLoader: "single_turn",
        MultiTurnDatasetLoader: "multi_turn",
        RandomPoolDatasetLoader: "random_pool",
    }[loader]
    assert loader.can_load({"type": kind, **record})
    with pytest.raises(ValueError, match=location) as error:
        loader(inline_records=[record]).load_dataset()
    assert "unknown dataset row field" in str(error.value)
    assert "max_tokens" in str(error.value) or "typo" in str(error.value)


def test_random_pool_unknown_field_names_file_and_line(tmp_path: Path):
    path = tmp_path / "pool.jsonl"
    path.write_text('\n{"text":"ok"}\n{"text":"bad","max_tokens":5}\n')
    with pytest.raises(ValueError, match="line 3.*max_tokens.*--osl") as error:
        RandomPoolDatasetLoader(filename=path).load_dataset()
    assert str(path) in str(error.value)


@pytest.mark.parametrize("loader", [SingleTurnDatasetLoader, MultiTurnDatasetLoader])
def test_arbitrary_extra_body_fields_remain_supported(loader):
    turn = {
        "text": "hello",
        "extra": {"max_tokens": 5, "vendor_field": {"anything": 1}},
    }
    record = {"turns": [turn]} if loader is MultiTurnDatasetLoader else turn
    assert len(loader(inline_records=[record]).load_dataset()) == 1


@pytest.mark.parametrize("loader", [SingleTurnDatasetLoader, MultiTurnDatasetLoader])
@pytest.mark.parametrize("unknown_field", [None, "messages", "typo"])
def test_authored_raw_chat_fields_preserve_payload_and_validate_siblings(
    tmp_path: Path, loader: type[BaseFileLoader], unknown_field: str | None
) -> None:
    messages = [{"role": "user", "content": "hello", "vendor": {"arbitrary": 1}}]
    tools = [{"type": "function", "function": {"name": "lookup", "vendor": True}}]
    turn = {"raw_messages": messages, "raw_tools": tools}
    if unknown_field is not None:
        turn[unknown_field] = messages
    record = {"turns": [turn]} if loader is MultiTurnDatasetLoader else turn
    path = tmp_path / "raw-chat.jsonl"
    path.write_bytes(b"\n" + orjson.dumps(record) + b"\n")
    reader = loader(filename=path)
    if unknown_field is not None:
        with pytest.raises(ValueError, match=f"line 2.*{unknown_field}"):
            reader.load_dataset()
        return
    conversations = reader.convert_to_conversations(reader.load_dataset())
    assert len(conversations) == 1
    assert conversations[0].turns[0].raw_messages == messages
    assert conversations[0].turns[0].raw_tools == tools


@pytest.mark.parametrize(
    "format",
    [
        CustomDatasetType.SINGLE_TURN,
        CustomDatasetType.MULTI_TURN,
        CustomDatasetType.RANDOM_POOL,
    ],
)
@pytest.mark.parametrize("request_count", [2, 8])
def test_no_wrap_refused_before_loader_for_authored_files(
    tmp_path: Path, mock_tokenizer, format: CustomDatasetType, request_count: int
):
    path = tmp_path / "data.jsonl"
    row = (
        {"turns": [{"text": "hello"}]}
        if format == CustomDatasetType.MULTI_TURN
        else {"text": "hello"}
    )
    path.write_bytes(b"\n".join(orjson.dumps(row) for _ in range(5)))
    run = make_run(
        CLIConfig(
            model_names=["test-model"],
            input_file=str(path),
            custom_dataset_type=format,
            request_count=request_count,
            allow_dataset_wrap=False,
        )
    )
    composer = CustomDatasetComposer(run=run, tokenizer=mock_tokenizer)
    with pytest.raises(
        ValueError, match="no-allow-dataset-wrap.*not supported.*reused"
    ):
        composer.create_dataset()
    assert composer.loader is None


@pytest.mark.parametrize(
    "format", [CustomDatasetType.SINGLE_TURN, CustomDatasetType.MULTI_TURN]
)
def test_entries_does_not_trim_authored_source_conversations(
    tmp_path: Path, mock_tokenizer, format
):
    path = tmp_path / "data.jsonl"
    turns = [{"text": f"row {i}"} for i in range(5)]
    rows = (
        [{"turns": [turn, {"text": "follow up"}]} for turn in turns]
        if format == CustomDatasetType.MULTI_TURN
        else turns
    )
    path.write_bytes(b"\n".join(orjson.dumps(row) for row in rows))
    run = make_run(
        CLIConfig(
            model_names=["test-model"],
            input_file=str(path),
            custom_dataset_type=format,
            conversation_num_dataset_entries=2,
            conversation_num=2,
        )
    )
    dataset = CustomDatasetComposer(run=run, tokenizer=mock_tokenizer).create_dataset()
    assert len(dataset) == 5
    assert all(
        len(conversation.turns) == (2 if format == CustomDatasetType.MULTI_TURN else 1)
        for conversation in dataset
    )
    assert any(phase.sessions == 2 for phase in run.cfg.phases)


def test_file_entry_help_describes_pool_size_and_source_behavior():
    description = FileDataset.model_fields["entries"].description
    assert "random_pool" in description
    assert "Does not limit source records" in description
    assert "--num-conversations" in description


@pytest.mark.parametrize(
    "loader",
    [SingleTurnDatasetLoader, MultiTurnDatasetLoader, RandomPoolDatasetLoader],
)
@pytest.mark.parametrize("compressed", [False, True])
def test_authored_file_unknown_field_reports_physical_line(
    tmp_path: Path, loader: type[BaseFileLoader], compressed: bool
) -> None:
    path = tmp_path / ("rows.jsonl.gz" if compressed else "rows.jsonl")
    row = {"text": "hello", "max_tokens": 5}
    if loader is MultiTurnDatasetLoader:
        row = {"turns": [row]}
    content = b"\n\n" + orjson.dumps(row) + b"\n"
    path.write_bytes(gzip.compress(content) if compressed else content)
    hint = "--osl" if loader is RandomPoolDatasetLoader else "output_length"
    with pytest.raises(ValueError, match=f"line 3.*max_tokens.*{hint}"):
        loader(filename=path).load_dataset()


@pytest.mark.parametrize("explicit_wrap", [None, False, True])
@pytest.mark.parametrize("by_alias", [False, True])
def test_synthesis_wrap_intent_survives_config_serialization(explicit_wrap, by_alias):
    synthesis = (
        SynthesisConfig()
        if explicit_wrap is None
        else SynthesisConfig(allow_dataset_wrap=explicit_wrap)
    )
    for serialized in [
        synthesis.model_dump(by_alias=by_alias),
        orjson.loads(synthesis.model_dump_json(by_alias=by_alias)),
    ]:
        restored = SynthesisConfig.model_validate(serialized)
        assert restored.allow_dataset_wrap is explicit_wrap


@pytest.mark.parametrize(
    "synthesis_options",
    [{}, {"synthesis_speedup_ratio": 1.0}, {"allow_dataset_wrap": False}],
)
def test_subprocess_and_adaptive_roundtrips_keep_wrap_intent(
    tmp_path: Path, mock_tokenizer, synthesis_options
):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"text":"hello"}\n')
    run = make_run(
        CLIConfig(
            model_names=["test-model"],
            input_file=str(path),
            request_count=1,
            **synthesis_options,
        )
    )
    if not synthesis_options:
        run.cfg.get_default_dataset().synthesis = SynthesisConfig()
    config_path = LocalSubprocessExecutor._prepare_run_artifacts(run, tmp_path)
    subprocess_run = BenchmarkRun.model_validate_json(config_path.read_bytes())
    adaptive_run = run.model_copy(
        update={
            "cfg": type(run.cfg).model_validate(
                run.cfg.model_dump(
                    mode="python", exclude_none=True, context={"include_secrets": True}
                )
            )
        }
    )
    for restored in [subprocess_run, adaptive_run]:
        composer = CustomDatasetComposer(run=restored, tokenizer=mock_tokenizer)
        if synthesis_options.get("allow_dataset_wrap") is False:
            with pytest.raises(
                ValueError, match="no-allow-dataset-wrap.*not supported"
            ):
                composer.create_dataset()
        else:
            assert len(composer.create_dataset()) == 1


@pytest.mark.parametrize(
    "loader",
    [SingleTurnDatasetLoader, MultiTurnDatasetLoader, RandomPoolDatasetLoader],
)
@pytest.mark.parametrize("compressed", [False, True])
def test_authored_file_invalid_json_keeps_source_line(
    tmp_path: Path, loader: type[BaseFileLoader], compressed: bool
) -> None:
    path = tmp_path / ("invalid.jsonl.gz" if compressed else "invalid.jsonl")
    content = b'\n{"text":\n'
    path.write_bytes(gzip.compress(content) if compressed else content)
    with pytest.raises(ValueError, match="Invalid JSON.*invalid.jsonl.* at line 2"):
        loader(filename=path).load_dataset()


@pytest.mark.parametrize("compressed", [False, True])
def test_random_pool_directory_probe_is_tolerant_but_load_is_strict(
    tmp_path: Path, compressed: bool
) -> None:
    path = tmp_path / ("queries.jsonl.gz" if compressed else "queries.jsonl")
    content = b'\n\n{"text":"hello","category":"unused"}\n'
    path.write_bytes(gzip.compress(content) if compressed else content)
    assert RandomPoolDatasetLoader.can_load(filename=tmp_path)
    with pytest.raises(ValueError, match="queries.jsonl.*line 3.*category"):
        RandomPoolDatasetLoader(filename=tmp_path).load_dataset()


@pytest.mark.parametrize("compressed", [False, True])
def test_random_pool_directory_probe_refuses_invalid_json(
    tmp_path: Path, compressed: bool
) -> None:
    path = tmp_path / ("queries.jsonl.gz" if compressed else "queries.jsonl")
    content = b'\n{"text":\n'
    path.write_bytes(gzip.compress(content) if compressed else content)
    assert not RandomPoolDatasetLoader.can_load(filename=tmp_path)


def test_random_pool_directory_loads_plain_and_gzipped_pools(tmp_path: Path) -> None:
    (tmp_path / "queries.jsonl.gz").write_bytes(
        gzip.compress(b'\n{"text":"query one"}\n\n{"text":"query two"}\n')
    )
    (tmp_path / "contexts.jsonl").write_text('\n{"text":"context"}\n')
    assert RandomPoolDatasetLoader.can_load(filename=tmp_path)
    loaded = RandomPoolDatasetLoader(filename=tmp_path).load_dataset()
    assert list(loaded) == ["contexts.jsonl", "queries.jsonl.gz"]
    assert [row.text for row in loaded["queries.jsonl.gz"]] == [
        "query one",
        "query two",
    ]
    assert [row.text for row in loaded["contexts.jsonl"]] == ["context"]


@pytest.mark.parametrize(
    "content",
    ['{"text":"hello","category":"unused"}\n', '{"text":\n'],
)
def test_random_pool_closes_reader_with_retained_validation_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: str
) -> None:
    path = tmp_path / "pool.jsonl"
    path.write_text(content)
    stream = StringIO(content)
    monkeypatch.setattr(
        "aiperf.common.record_files.open_text_maybe_gzip", lambda _: stream
    )
    records = iter_jsonl_records_with_lines(path)
    monkeypatch.setattr(
        "aiperf.dataset.loader.random_pool.iter_jsonl_records_with_lines",
        lambda _: records,
    )
    with pytest.raises(ValueError) as error:
        RandomPoolDatasetLoader(filename=path).load_dataset()
    assert error.value.__traceback__ is not None
    assert stream.closed


@pytest.mark.parametrize(
    "synthesis_options,expected",
    [
        (None, False),
        ({}, False),
        ({"allow_dataset_wrap": None}, False),
        ({"allow_dataset_wrap": False}, False),
        ({"allow_dataset_wrap": True}, True),
    ],
)
def test_timing_normalizes_nullable_wrap_to_runtime_boolean(
    tmp_path: Path, synthesis_options: dict[str, bool | None] | None, expected: bool
) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('{"text":"hello"}\n')
    run = make_run(
        CLIConfig(
            model_names=["test-model"],
            input_file=str(path),
            custom_dataset_type=CustomDatasetType.SINGLE_TURN,
        )
    )
    run.cfg.get_default_dataset().synthesis = (
        None if synthesis_options is None else SynthesisConfig(**synthesis_options)
    )
    assert TimingConfig.from_run(run).allow_dataset_wrap is expected


@pytest.mark.parametrize("nested", [False, True])
def test_multi_turn_output_cap_hint_names_valid_scope(nested):
    turn = {"text": "hello"}
    record = {"turns": [turn]}
    (turn if nested else record)["max_tokens"] = 5
    with pytest.raises(ValueError) as error:
        MultiTurnDatasetLoader(inline_records=[record]).load_dataset()
    assert ("output_length" if nested else "--osl") in str(error.value)
    assert "random_pool" not in str(error.value)


@pytest.mark.parametrize(
    "suffix,compressed",
    [
        (".jsonl", False),
        (".jsonl.gz", True),
        (".jsonl.GZ", True),
        (".jsonl", True),
    ],
    ids=["plain", "gzip", "uppercase-gzip", "gzip-magic-without-suffix"],
)
def test_random_pool_file_names_reach_rankings_unchanged_by_compression(
    tmp_path: Path, suffix: str, compressed: bool
) -> None:
    for pool, text in [
        ("queries", "NVIDIA GPU question"),
        ("passages", "NVIDIA GPU answer"),
    ]:
        document = orjson.dumps({"text": text}) + b"\n"
        (tmp_path / f"{pool}{suffix}").write_bytes(
            gzip.compress(document) if compressed else document
        )
    loader = RandomPoolDatasetLoader(filename=tmp_path)
    loaded = loader.load_dataset()
    assert list(loaded) == [f"passages{suffix}", f"queries{suffix}"]
    conversations = loader.convert_to_conversations(loaded)
    turn = conversations[0].turns[0]
    assert {text.name: text.contents for text in turn.texts} == {
        "queries": ["NVIDIA GPU question"],
        "passages": ["NVIDIA GPU answer"],
    }
    model_endpoint = create_model_endpoint(EndpointType.NIM_RANKINGS)
    endpoint = NIMRankingsEndpoint(model_endpoint=model_endpoint)
    payload = endpoint.format_payload(
        create_request_info(model_endpoint=model_endpoint, turns=[turn])
    )
    assert payload["query"] == {"text": "NVIDIA GPU question"}
    assert payload["passages"] == [{"text": "NVIDIA GPU answer"}]
    assert list(loaded) == [f"passages{suffix}", f"queries{suffix}"]


@pytest.mark.parametrize("compressed", [False, True], ids=["plain", "gzip"])
def test_random_pool_file_compression_preserves_authored_media_names(
    tmp_path: Path, compressed: bool
) -> None:
    suffix = ".jsonl.gz" if compressed else ".jsonl"
    path = tmp_path / f"queries{suffix}"
    document = (
        orjson.dumps(
            {"texts": [{"name": "authored-query", "contents": ["NVIDIA GPU question"]}]}
        )
        + b"\n"
    )
    path.write_bytes(gzip.compress(document) if compressed else document)
    loader = RandomPoolDatasetLoader(filename=path)
    loaded = loader.load_dataset()
    media = loaded[path.name][0].texts[0]
    conversations = loader.convert_to_conversations(loaded)
    assert list(loaded) == [path.name]
    assert media.name == "authored-query"
    assert conversations[0].turns[0].texts == [media]


def test_random_pool_inline_name_keeps_its_existing_stem_semantics() -> None:
    loader = RandomPoolDatasetLoader(
        inline_records={"queries.jsonl.gz": [{"text": "NVIDIA GPU question"}]}
    )
    loaded = loader.load_dataset()
    conversations = loader.convert_to_conversations(loaded)
    assert list(loaded) == ["queries.jsonl.gz"]
    assert conversations[0].turns[0].texts[0].name == "queries.jsonl"
