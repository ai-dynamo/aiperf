# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Authored-file diagnostics and documented dataset sizing semantics."""

from pathlib import Path

import orjson
import pytest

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
from aiperf.orchestrator.local_executor import LocalSubprocessExecutor
from aiperf.plugin.enums import CustomDatasetType
from tests.unit.dataset.composer.conftest import make_run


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


@pytest.mark.parametrize("loader", [SingleTurnDatasetLoader, MultiTurnDatasetLoader])
def test_authored_file_unknown_field_reports_physical_line(tmp_path: Path, loader):
    path = tmp_path / "rows.jsonl"
    row = {"text": "hello", "max_tokens": 5}
    if loader is MultiTurnDatasetLoader:
        row = {"turns": [row]}
    path.write_bytes(b"\n\n" + orjson.dumps(row) + b"\n")
    with pytest.raises(ValueError, match="line 3.*max_tokens.*output_length"):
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


@pytest.mark.parametrize("loader", [SingleTurnDatasetLoader, MultiTurnDatasetLoader])
def test_authored_file_invalid_json_keeps_source_line(tmp_path: Path, loader):
    path = tmp_path / "invalid.jsonl"
    path.write_text('\n{"text":\n')
    with pytest.raises(ValueError, match="Invalid JSON.*invalid.jsonl at line 2"):
        loader(filename=path).load_dataset()


@pytest.mark.parametrize("nested", [False, True])
def test_multi_turn_output_cap_hint_names_valid_scope(nested):
    turn = {"text": "hello"}
    record = {"turns": [turn]}
    (turn if nested else record)["max_tokens"] = 5
    with pytest.raises(ValueError) as error:
        MultiTurnDatasetLoader(inline_records=[record]).load_dataset()
    assert ("output_length" if nested else "--osl") in str(error.value)
    assert "random_pool" not in str(error.value)
