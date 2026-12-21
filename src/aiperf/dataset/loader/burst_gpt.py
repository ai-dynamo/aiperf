# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import csv
from pathlib import Path
from typing import Any

from aiperf.common.exceptions import DatasetLoaderError
from aiperf.common.finite import is_finite_value
from aiperf.dataset.loader.base_trace_loader import (
    BaseTraceDatasetLoader,
    _has_meaningful_synthesis,
)
from aiperf.dataset.loader.models import BurstGPTTrace


class BurstGPTTraceDatasetLoader(BaseTraceDatasetLoader[BurstGPTTrace]):
    """Dataset loader for BurstGPT real-world bursty LLM traffic traces.

    Loads a BurstGPT CSV file where each row is an independent request prescribing
    request/response token counts. AIPerf synthesizes prompts of the prescribed
    length rather than replaying actual prompts.

    Expected CSV columns: Timestamp, Request tokens, Response tokens
    (additional columns such as Model, Total tokens, Log Type are ignored)

    Timestamps are seconds since the start of the trace and are converted to
    milliseconds internally.
    """

    reads_parquet = False

    _REQUIRED_COLUMNS = frozenset({"Timestamp", "Request tokens", "Response tokens"})
    _MAX_INVALID_ROW_WARNINGS = 10

    @classmethod
    def can_load(
        cls, data: dict[str, Any] | None = None, filename: str | Path | None = None
    ) -> bool:
        """Detect BurstGPT CSV by checking for the expected header columns."""
        if filename is None:
            return False
        try:
            with open(filename, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                return cls._REQUIRED_COLUMNS.issubset(set(reader.fieldnames or []))
        except (OSError, csv.Error, UnicodeDecodeError):
            return False

    # ------------------------------------------------------------------
    # Template-method hooks (see BaseTraceDatasetLoader)
    # ------------------------------------------------------------------

    def _parse_trace(self, record: dict) -> BurstGPTTrace:
        # BurstGPT is CSV format; load_dataset() is overridden to use csv.DictReader.
        raise NotImplementedError

    def _parse_row(self, row: dict[str, str]) -> BurstGPTTrace:
        """Parse replayable counts without exposing malformed cell contents."""
        try:
            timestamp = float(row["Timestamp"])
        except (KeyError, TypeError, ValueError):
            raise ValueError("Timestamp must be a number") from None
        if not is_finite_value(timestamp * 1000.0):
            raise ValueError(
                "Timestamp must be finite after conversion to milliseconds"
            )

        counts: list[int] = []
        for column in ("Request tokens", "Response tokens"):
            try:
                count = int(row[column])
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"{column} must be an integer") from None
            if column == "Request tokens" and count <= 0:
                raise ValueError("Request tokens must be positive")
            if column == "Response tokens" and count < 0:
                raise ValueError("Response tokens must be non-negative")
            counts.append(count)

        return BurstGPTTrace(
            timestamp=timestamp,
            input_length=counts[0],
            output_length=counts[1],
        )

    def _preprocess_trace(self, trace: BurstGPTTrace) -> None:
        """Convert timestamp from seconds to milliseconds."""
        trace.timestamp = trace.timestamp * 1000.0

    def _group_traces(
        self, items: list[BurstGPTTrace]
    ) -> dict[str, list[BurstGPTTrace]]:
        """Each BurstGPT row is an independent request; assign a unique session ID per trace."""
        return {self.session_id_generator.next(): [trace] for trace in items}

    # ------------------------------------------------------------------
    # load_dataset — override to read CSV instead of JSONL
    # ------------------------------------------------------------------

    def load_dataset(self) -> dict[str, list[BurstGPTTrace]]:
        """Load, filter, group, and optionally synthesize BurstGPT trace data."""
        self._skipped_traces = 0
        self._skipped_max_isl = 0
        self._capped_max_osl = 0
        self._floored_zero_osl = 0
        # BurstGPT overrides the base load_dataset (CSV, not JSONL records), so it
        # must set up the per-file hash_id scope itself (clears the prompt cache
        # and reseeds the corpus RNG with this file's trace_id) the same way
        # BaseTraceDatasetLoader.load_dataset does.
        self._delay_cap_tracker.reset()
        self._init_trace_scope()
        items: list[BurstGPTTrace] = []
        invalid_rows = 0

        with open(self.filename, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            missing = self._REQUIRED_COLUMNS - set(reader.fieldnames or [])
            if missing:
                raise DatasetLoaderError(
                    f"Missing required columns {missing} in '{self.filename}'"
                )
            for row in reader:
                try:
                    trace = self._parse_row(row)
                except ValueError as exc:
                    invalid_rows += 1
                    if invalid_rows <= self._MAX_INVALID_ROW_WARNINGS:
                        self.warning(
                            f"Skipping BurstGPT row at CSV line {reader.line_num}: {exc}"
                        )
                    continue

                self._preprocess_trace(trace)

                if not self._filter_and_cap_trace(trace):
                    continue

                # The upstream files with failures record failed requests as
                # Response tokens = 0, but Turn.max_tokens requires >= 1. Keep
                # the arrival and replay it with one output token. Counted after
                # filtering so skipped rows do not inflate the summary.
                if trace.output_length < 1:
                    trace.output_length = 1
                    self._floored_zero_osl += 1

                items.append(trace)

        self._validate_loaded_rows(items, invalid_rows)

        data = self._group_traces(items)
        self.debug(
            lambda: (
                f"Loaded {sum(len(v) for v in data.values()):,} traces "
                f"across {len(data):,} sessions from {self.filename}"
            )
        )

        if _has_meaningful_synthesis(self._synthesis):
            data = self._apply_synthesis(data)

        # Apply --synthesis-max-osl AFTER synthesis (matches the base
        # load_dataset). This override otherwise returned uncapped output
        # lengths -- the base-loader refactor moved the cap out of
        # _filter_and_cap_trace into this grouped pass, which overriding
        # loaders must call explicitly. Log AFTER the cap so the capped count
        # is reflected in the summary (matches the base order).
        data = self._cap_grouped_traces_max_osl(data)
        self._log_filtering_summary()
        if self._floored_zero_osl > 0:
            self.info(
                f"Floored {self._floored_zero_osl:,} traces with Response tokens=0 "
                f"(failed requests) to an output_length of 1"
            )

        return data

    def _validate_loaded_rows(
        self, items: list[BurstGPTTrace], invalid_rows: int
    ) -> None:
        """Summarize malformed rows and reject an empty replay workload."""
        if invalid_rows:
            detailed_rows = min(invalid_rows, self._MAX_INVALID_ROW_WARNINGS)
            self.warning(
                "Skipped invalid BurstGPT rows: "
                f"skipped_rows={invalid_rows}, detailed_rows={detailed_rows}, "
                f"suppressed_rows={invalid_rows - detailed_rows}"
            )
        if not items:
            if self._skipped_traces or self._skipped_max_isl:
                raise DatasetLoaderError(self._everything_filtered_message())
            raise DatasetLoaderError(
                f"No replayable BurstGPT rows in '{self.filename}': "
                f"{invalid_rows} invalid rows; request tokens must be positive "
                "integers, response tokens must be non-negative integers, "
                "and timestamps must be finite numbers."
            )

    # ------------------------------------------------------------------
    # Synthesis hooks
    # ------------------------------------------------------------------

    def _synthesis_exclude_fields(self) -> frozenset[str]:
        return frozenset()

    def _reconstruct_traces(
        self, originals: list[BurstGPTTrace], synth_dicts: list[dict[str, Any]]
    ) -> list[BurstGPTTrace]:
        if not originals:
            raise ValueError("originals must not be empty")
        if len(synth_dicts) != len(originals):
            raise ValueError(
                f"synth_dicts length ({len(synth_dicts)}) != originals length ({len(originals)})"
            )
        result: list[BurstGPTTrace] = []
        for i, synth_dict in enumerate(synth_dicts):
            original = originals[i]
            result.append(
                BurstGPTTrace(
                    timestamp=synth_dict.get("timestamp", original.timestamp),
                    input_length=synth_dict["input_length"],
                    output_length=synth_dict["output_length"],
                )
            )
        return result
