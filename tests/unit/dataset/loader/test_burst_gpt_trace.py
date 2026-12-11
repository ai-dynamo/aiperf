# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import csv
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import ValidationError
from pytest import param

from aiperf.common.exceptions import DatasetLoaderError
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.dataset.loader.burst_gpt import BurstGPTTraceDatasetLoader
from aiperf.dataset.loader.models import BurstGPTTrace
from tests.unit.conftest import make_run_from_cli

# ============================================================================
# Helpers
# ============================================================================

_CSV_HEADER = [
    "Timestamp",
    "Model",
    "Request tokens",
    "Response tokens",
    "Total tokens",
    "Log Type",
]


def _make_csv_file(
    rows: list[dict], tmp_path: Path, filename: str = "burst_gpt.csv"
) -> str:
    path = tmp_path / filename
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_HEADER)
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


def _make_loader(
    filename: str, cli_config: CLIConfig | None = None
) -> BurstGPTTraceDatasetLoader:
    cli_config = cli_config or CLIConfig(model_names=["test-model"])
    prompt_generator = Mock()
    prompt_generator.generate.return_value = "Generated prompt"
    prompt_generator._decoded_cache = {}
    prompt_generator._build_token_sequence.return_value = [1, 2, 3]
    return BurstGPTTraceDatasetLoader(
        filename=filename,
        run=make_run_from_cli(cli_config),
        prompt_generator=prompt_generator,
    )


def _make_row(
    timestamp: str = "0.1",
    request_tokens: str = "100",
    response_tokens: str = "40",
    model: str = "gpt-4",
) -> dict:
    return {
        "Timestamp": timestamp,
        "Model": model,
        "Request tokens": request_tokens,
        "Response tokens": response_tokens,
        "Total tokens": str(int(request_tokens) + int(response_tokens)),
        "Log Type": "chat",
    }


# ============================================================================
# BurstGPTTrace Model Tests
# ============================================================================


class TestBurstGPTTrace:
    def test_create_valid(self) -> None:
        trace = BurstGPTTrace(
            timestamp=1.5,
            input_length=512,
            output_length=128,
        )
        assert trace.timestamp == 1.5
        assert trace.input_length == 512
        assert trace.output_length == 128

    def test_missing_timestamp_raises(self) -> None:
        with pytest.raises(ValidationError, match="timestamp"):
            BurstGPTTrace(input_length=10, output_length=5)

    def test_missing_input_length_raises(self) -> None:
        with pytest.raises(ValidationError, match="input_length"):
            BurstGPTTrace(timestamp=1.0, output_length=5)

    def test_missing_output_length_raises(self) -> None:
        with pytest.raises(ValidationError, match="output_length"):
            BurstGPTTrace(timestamp=1.0, input_length=10)


# ============================================================================
# can_load Tests
# ============================================================================


class TestCanLoad:
    def test_valid_csv_returns_true(self, tmp_path: Path) -> None:
        path = _make_csv_file([], tmp_path)
        assert BurstGPTTraceDatasetLoader.can_load(filename=path) is True

    def test_missing_column_returns_false(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.csv"
        with open(path, "w") as f:
            f.write("Timestamp,Request tokens\n")  # missing Response tokens
        assert BurstGPTTraceDatasetLoader.can_load(filename=path) is False

    def test_non_csv_file_returns_false(self, tmp_path: Path) -> None:
        path = tmp_path / "data.jsonl"
        path.write_text('{"input_length": 10}\n')
        assert BurstGPTTraceDatasetLoader.can_load(filename=path) is False

    def test_none_filename_returns_false(self) -> None:
        assert BurstGPTTraceDatasetLoader.can_load(filename=None) is False

    def test_nonexistent_file_returns_false(self, tmp_path: Path) -> None:
        non_existent = tmp_path / "does_not_exist.csv"
        assert BurstGPTTraceDatasetLoader.can_load(filename=str(non_existent)) is False


# ============================================================================
# load_dataset Tests
# ============================================================================


class TestLoadDataset:
    def test_each_row_becomes_its_own_session(self, tmp_path: Path) -> None:
        rows = [_make_row("0.1", "100", "40"), _make_row("0.2", "200", "80")]
        path = _make_csv_file(rows, tmp_path)
        loader = _make_loader(path)
        data = loader.load_dataset()

        # Each row gets a unique session ID
        assert len(data) == 2
        for traces in data.values():
            assert len(traces) == 1

    def test_timestamps_converted_to_milliseconds(self, tmp_path: Path) -> None:
        rows = [_make_row("1.5", "10", "5")]
        path = _make_csv_file(rows, tmp_path)
        loader = _make_loader(path)
        data = loader.load_dataset()

        trace = next(iter(data.values()))[0]
        assert trace.timestamp == 1500.0

    def test_finite_negative_timestamp_is_preserved(self, tmp_path: Path) -> None:
        path = _make_csv_file([_make_row(timestamp="-0.5")], tmp_path)
        loader = _make_loader(path)
        loader.warning = Mock()

        trace = next(iter(loader.load_dataset().values()))[0]

        assert trace.timestamp == -500.0
        loader.warning.assert_not_called()

    def test_loads_token_counts(self, tmp_path: Path) -> None:
        rows = [_make_row("0.1", "300", "75")]
        path = _make_csv_file(rows, tmp_path)
        loader = _make_loader(path)
        data = loader.load_dataset()

        trace = next(iter(data.values()))[0]
        assert trace.input_length == 300
        assert trace.output_length == 75

    @pytest.mark.parametrize(
        "column,value,reason",
        [
            param("Timestamp", "", "Timestamp must be a number", id="empty_timestamp"),
            param("Timestamp", "not_a_timestamp", "Timestamp must be a number", id="bad_timestamp"),
            param("Timestamp", "nan", "Timestamp must be finite after conversion to milliseconds", id="nan_timestamp"),
            param("Timestamp", "inf", "Timestamp must be finite after conversion to milliseconds", id="infinite_timestamp"),
            param("Timestamp", "1e308", "Timestamp must be finite after conversion to milliseconds", id="overflow_milliseconds"),
            param("Request tokens", "", "Request tokens must be an integer", id="empty_input"),
            param("Request tokens", "bad_input_value", "Request tokens must be an integer", id="bad_input"),
            param("Request tokens", "0", "Request tokens must be positive", id="zero_input"),
            param("Request tokens", "-1", "Request tokens must be positive", id="negative_input"),
            param("Response tokens", "", "Response tokens must be an integer", id="empty_output"),
            param("Response tokens", "nan", "Response tokens must be an integer", id="bad_output"),
            param("Response tokens", "-1", "Response tokens must be non-negative", id="negative_output"),
        ],
    )  # fmt: skip
    def test_invalid_row_warns_with_line_and_reason_and_keeps_valid_rows(
        self, tmp_path: Path, column: str, value: str, reason: str
    ) -> None:
        invalid_row = _make_row("0.2")
        invalid_row[column] = value
        path = _make_csv_file(
            [_make_row("0.1"), invalid_row, _make_row("0.3")], tmp_path
        )
        loader = _make_loader(path)
        loader.warning = Mock()

        conversations = loader.convert_to_conversations(loader.load_dataset())

        assert len(conversations) == 2
        loader.warning.assert_any_call(f"Skipping BurstGPT row at CSV line 3: {reason}")
        loader.warning.assert_any_call(
            "Skipped invalid BurstGPT rows: skipped_rows=1, detailed_rows=1, suppressed_rows=0"
        )
        assert loader.warning.call_count == 2

    def test_missing_csv_cell_warns_with_line_and_reason(self, tmp_path: Path) -> None:
        path = tmp_path / "short.csv"
        path.write_text(
            "Timestamp,Request tokens,Response tokens\n"
            "0.1,100,40\n"
            "0.2,100\n"
            "0.3,100,40\n"
        )
        loader = _make_loader(str(path))
        loader.warning = Mock()

        assert len(loader.convert_to_conversations(loader.load_dataset())) == 2
        loader.warning.assert_any_call(
            "Skipping BurstGPT row at CSV line 3: Response tokens must be an integer"
        )
        assert loader.warning.call_count == 2

    @pytest.mark.parametrize("invalid_count", [1, 10, 11, 100])
    def test_invalid_row_warnings_are_bounded_and_summarized(
        self, tmp_path: Path, invalid_count: int
    ) -> None:
        invalid = _make_row()
        invalid["Response tokens"] = "private-malformed-cell"
        loader = _make_loader(
            _make_csv_file([invalid] * invalid_count + [_make_row()], tmp_path)
        )
        loader.warning = Mock()

        assert len(loader.load_dataset()) == 1

        details = min(10, invalid_count)
        assert loader.warning.call_count == details + 1
        loader.warning.assert_any_call(
            "Skipped invalid BurstGPT rows: "
            f"skipped_rows={invalid_count}, detailed_rows={details}, "
            f"suppressed_rows={invalid_count - details}"
        )
        messages = [call.args[0] for call in loader.warning.call_args_list]
        assert all("private-malformed-cell" not in message for message in messages)
        for index in range(details):
            assert f"CSV line {index + 2}:" in messages[index]

    @pytest.mark.parametrize("rows", [[], [_make_row(response_tokens="-1")] * 12])
    def test_no_replayable_rows_raise_clear_error(
        self, tmp_path: Path, rows: list[dict]
    ) -> None:
        loader = _make_loader(_make_csv_file(rows, tmp_path))
        with pytest.raises(DatasetLoaderError, match="No replayable BurstGPT rows"):
            loader.load_dataset()

    def test_skips_rows_with_bad_timestamp(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(_CSV_HEADER)
            writer.writerow(["not_a_float", "gpt-4", "100", "40", "140", "chat"])
            writer.writerow(["0.3", "gpt-4", "100", "40", "140", "chat"])  # valid
        loader = _make_loader(str(path))
        data = loader.load_dataset()

        assert len(data) == 1

    def test_skips_rows_with_bad_token_count(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(_CSV_HEADER)
            writer.writerow(["0.2", "gpt-4", "not_an_int", "40", "40", "chat"])
            writer.writerow(["0.3", "gpt-4", "100", "40", "140", "chat"])  # valid
        loader = _make_loader(str(path))
        data = loader.load_dataset()

        assert len(data) == 1


# ============================================================================
# Synthesis Hook Tests
# ============================================================================


class TestSynthesisHooks:
    def test_synthesis_exclude_fields_is_empty(self, tmp_path: Path) -> None:
        path = _make_csv_file([], tmp_path)
        loader = _make_loader(path)
        assert loader._synthesis_exclude_fields() == frozenset()

    def test_reconstruct_traces(self, tmp_path: Path) -> None:
        path = _make_csv_file([], tmp_path)
        loader = _make_loader(path)
        originals = [
            BurstGPTTrace(timestamp=100.0, input_length=100, output_length=40),
        ]
        synth_dicts = [{"timestamp": 200.0, "input_length": 150, "output_length": 60}]
        result = loader._reconstruct_traces(originals, synth_dicts)

        assert len(result) == 1
        assert result[0].timestamp == 200.0
        assert result[0].input_length == 150
        assert result[0].output_length == 60

    def test_reconstruct_raises_on_length_mismatch(self, tmp_path: Path) -> None:
        path = _make_csv_file([], tmp_path)
        loader = _make_loader(path)
        originals = [
            BurstGPTTrace(timestamp=100.0, input_length=100, output_length=40),
        ]
        synth_dicts = [
            {"timestamp": 200.0, "input_length": 150, "output_length": 60},
            {"timestamp": 300.0, "input_length": 180, "output_length": 70},
        ]
        with pytest.raises(ValueError, match="synth_dicts length"):
            loader._reconstruct_traces(originals, synth_dicts)


class TestMaxOslCapApplied:
    """--synthesis-max-osl must cap output_length for BurstGPT too. The
    base-loader refactor moved the cap out of _filter_and_cap_trace into a
    grouped pass run by the base load_dataset; this loader overrides
    load_dataset and must call _cap_grouped_traces_max_osl explicitly (it once
    returned uncapped output lengths)."""

    def test_output_length_capped_after_load(self, tmp_path: Path) -> None:
        path = _make_csv_file([_make_row(response_tokens="200")], tmp_path)
        loader = _make_loader(path)
        loader._max_osl = 50
        data = loader.load_dataset()
        osls = [t.output_length for traces in data.values() for t in traces]
        assert osls and all(o == 50 for o in osls)
        assert loader._capped_max_osl == 1

    def test_under_cap_unchanged(self, tmp_path: Path) -> None:
        path = _make_csv_file([_make_row(response_tokens="30")], tmp_path)
        loader = _make_loader(path)
        loader._max_osl = 50
        data = loader.load_dataset()
        osls = [t.output_length for traces in data.values() for t in traces]
        assert osls == [30]
        assert loader._capped_max_osl == 0


class TestFailedRows:
    """The upstream BurstGPT files with failures record failed requests as
    Response tokens = 0. Turn.max_tokens requires >= 1, so those rows must be
    floored to 1 instead of failing conversation building."""

    def test_zero_response_tokens_floored_to_one(self, tmp_path: Path) -> None:
        rows = [_make_row("0.1", "100", "40"), _make_row("0.2", "50", "0")]
        path = _make_csv_file(rows, tmp_path)
        loader = _make_loader(path)
        data = loader.load_dataset()

        osls = sorted(t.output_length for traces in data.values() for t in traces)
        assert osls == [1, 40]
        assert loader._floored_zero_osl == 1

    def test_zero_response_tokens_convert_to_conversations(
        self, tmp_path: Path
    ) -> None:
        rows = [_make_row("0.1", "100", "40"), _make_row("0.2", "50", "0")]
        path = _make_csv_file(rows, tmp_path)
        loader = _make_loader(path)
        conversations = loader.convert_to_conversations(loader.load_dataset())

        max_tokens = sorted(
            turn.max_tokens for conv in conversations for turn in conv.turns
        )
        assert max_tokens == [1, 40]

    def test_filtered_zero_rows_not_counted(self, tmp_path: Path) -> None:
        rows = [_make_row("0.1", "100", "40"), _make_row("5", "50", "0")]
        path = _make_csv_file(rows, tmp_path)
        loader = _make_loader(path)
        loader._start_offset = 0
        loader._end_offset = 1000
        data = loader.load_dataset()

        assert len(data) == 1
        assert loader._floored_zero_osl == 0


class TestEverythingFiltered:
    def test_offset_window_excluding_every_row_raises(self, tmp_path: Path) -> None:
        path = _make_csv_file([_make_row("5", "100", "40")], tmp_path)
        loader = _make_loader(path)
        loader._start_offset = 0
        loader._end_offset = 1000
        with pytest.raises(DatasetLoaderError, match="offset window"):
            loader.load_dataset()

    def test_max_isl_excluding_every_row_raises(self, tmp_path: Path) -> None:
        path = _make_csv_file([_make_row("0.1", "500", "40")], tmp_path)
        loader = _make_loader(path)
        loader._max_isl = 100
        with pytest.raises(DatasetLoaderError, match="1 over max_isl of 100"):
            loader.load_dataset()

    def test_empty_file_raises_clear_error(self, tmp_path: Path) -> None:
        path = _make_csv_file([], tmp_path)
        loader = _make_loader(path)
        with pytest.raises(DatasetLoaderError, match="No replayable BurstGPT rows"):
            loader.load_dataset()
