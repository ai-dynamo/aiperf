# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import orjson
import zstandard
from pydantic import ValidationError

from aiperf.common.enums import ConversationContextMode
from aiperf.common.exceptions import DatasetLoaderError
from aiperf.common.models import Conversation
from aiperf.dataset.generator.prompt import PromptGenerator
from aiperf.dataset.loader.base_hf_dataset import BaseHFDatasetLoader
from aiperf.dataset.loader.h_cua_perf_processing import (
    HCuaPerfFilters,
    count_trace_screenshots,
    iter_selected_records,
    memory_shortfall,
    open_dataset,
    reject_ignore_trace_delays,
    select_trace_lengths,
    supported_filter_keys,
    verify_trace,
)
from aiperf.dataset.loader.models import MooncakeTrace
from aiperf.dataset.loader.mooncake_trace import MooncakeTraceDatasetLoader
from aiperf.plugin.enums import DatasetSamplingStrategy

if TYPE_CHECKING:
    from aiperf.config.resolution.plan import BenchmarkRun


class HCuaPerfDatasetLoader(BaseHFDatasetLoader):
    """Download ``Hcompany/h_cua_perf`` and replay it as a Mooncake trace."""

    tag: ClassVar[str] = "HCuaPerf"
    hf_filename: ClassVar[str] = "h_cua.jsonl.zst"
    hf_manifest_filename: ClassVar[str] = "h_cua.meta.json"

    def __init__(
        self,
        *,
        run: BenchmarkRun | None = None,
        hf_dataset_name: str,
        hf_split: str = "train",
        hf_subset: str | None = None,
        prompt_generator: PromptGenerator,
        default_block_size: int | None = None,
        filters: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        # The corpus is one file fetched whole; HF streaming mode does not apply.
        kwargs.pop("streaming", None)
        super().__init__(
            run=run,
            hf_dataset_name=hf_dataset_name,
            hf_split=hf_split,
            hf_subset=hf_subset,
            streaming=False,
            **kwargs,
        )
        if hf_subset is not None:
            raise DatasetLoaderError(
                f"{self.tag}: {hf_dataset_name} has no subsets; drop --hf-subset"
            )
        reject_ignore_trace_delays(self.tag, run)
        try:
            self.filters = HCuaPerfFilters.model_validate(filters or {})
        except ValidationError as e:
            raise DatasetLoaderError(
                f"Invalid h_cua_perf dataset filters: {e}; supported keys: "
                f"{supported_filter_keys()}"
            ) from e
        self._mooncake_kwargs = {
            "run": self.run,
            "prompt_generator": prompt_generator,
            "default_block_size": default_block_size,
        }
        self._mooncake: MooncakeTraceDatasetLoader | None = None

    def _load_hf_dataset(self) -> tuple[Path, Path]:
        """Fetch the manifest and the trace file into the Hub cache."""
        # hf_hub_download caches the 2.5 GB file across runs; datasets.load_dataset
        # would re-stream it every run (streaming) or write a 9 GB Arrow copy.
        from huggingface_hub import hf_hub_download

        manifest, trace = (
            Path(
                hf_hub_download(
                    repo_id=self.hf_dataset_name,
                    filename=filename,
                    repo_type="dataset",
                    revision=self.hf_revision,
                )
            )
            for filename in (self.hf_manifest_filename, self.hf_filename)
        )
        return manifest, trace

    def _explicit_entries(self) -> int | None:
        """``--num-dataset-entries`` when set explicitly; request-count fallbacks must not cap."""
        dataset = self.run.cfg.get_default_dataset()
        if not getattr(dataset, "entries_explicit", False):
            return None
        return getattr(dataset, "entries", None)

    def _count_screenshots(self, trace: Path) -> dict[str, list[int]]:
        with open_dataset(trace) as lines:
            records = (orjson.loads(line) for line in lines if line.strip())
            return count_trace_screenshots(records)

    def _read_records(self, trace: Path, plan: dict[str, int]) -> list[dict[str, Any]]:
        with open_dataset(trace) as lines:
            records = (orjson.loads(line) for line in lines if line.strip())
            return list(iter_selected_records(records, plan, self.filters))

    async def load_dataset(self) -> dict[str, list[MooncakeTrace]]:
        """Download, plan the trajectory selection, read that far, delegate the rest."""
        manifest, trace = (await super().load_dataset())["dataset"]
        loop = asyncio.get_running_loop()
        try:
            raw_manifest = await asyncio.to_thread(manifest.read_bytes)
            meta = await asyncio.to_thread(orjson.loads, raw_manifest)
            session_turns = meta["session_turns"]
            screenshots = None
            if self.filters.max_trace_screenshots is not None:
                # Counting reads the trace, so verify it first.
                await loop.run_in_executor(None, self._verify_trace, meta, trace)
                screenshots = await loop.run_in_executor(
                    None, self._count_screenshots, trace
                )
            plan = await asyncio.to_thread(self._select_plan, meta, screenshots)
            if screenshots is None:
                await loop.run_in_executor(None, self._verify_trace, meta, trace)
            records = await loop.run_in_executor(None, self._read_records, trace, plan)
        except (KeyError, ValueError, zstandard.ZstdError) as e:
            raise DatasetLoaderError(f"{self.tag}: {e}") from e

        self._mooncake = MooncakeTraceDatasetLoader(
            inline_records=records, **self._mooncake_kwargs
        )
        data = await loop.run_in_executor(None, self._mooncake.load_dataset)
        self.info(
            f"Selected {len(data)}/{len(session_turns)} trajectories "
            f"({len(records):,} requests) from {self.hf_dataset_name}"
        )
        return data

    def _select_plan(
        self,
        meta: dict[str, Any],
        screenshots: dict[str, list[int]] | None = None,
    ) -> dict[str, int]:
        plan = select_trace_lengths(
            self.filters,
            meta["session_turns"],
            first_n=self._explicit_entries(),
            screenshots=screenshots,
        )
        self._warn_if_selection_exceeds_memory(meta, plan)
        return plan

    def _verify_trace(self, meta: dict[str, Any], trace: Path) -> None:
        """The Hub cache persists across runs, so a mismatch is fixed by downloading again."""
        verify_trace(
            meta,
            trace,
            mismatch_hint="; delete it from the Hub cache and download again",
        )

    def _warn_if_selection_exceeds_memory(
        self, meta: dict[str, Any], plan: dict[str, int]
    ) -> None:
        if shortfall := memory_shortfall(meta, plan):
            self.warning(
                f"{self.tag}: {shortfall}; select fewer with --num-dataset-entries "
                "or --dataset-filter"
            )

    async def convert_to_conversations(
        self, data: dict[str, list[MooncakeTrace]]
    ) -> list[Conversation]:
        if self._mooncake is None:
            raise DatasetLoaderError(f"{self.tag}: load_dataset() must run first")
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, self._mooncake.convert_to_conversations, data
        )

    @classmethod
    def get_default_context_mode(cls) -> ConversationContextMode | None:
        return MooncakeTraceDatasetLoader.get_default_context_mode()

    @classmethod
    def get_preferred_sampling_strategy(cls) -> DatasetSamplingStrategy:
        return DatasetSamplingStrategy.SEQUENTIAL
