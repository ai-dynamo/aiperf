# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for ``SemiAnalysisCCTracesWekaLoader``."""

import asyncio
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from aiperf.common.enums import PromptCorpus
from aiperf.common.exceptions import DatasetLoaderError
from aiperf.dataset.loader.base_hf_dataset import BaseHFDatasetLoader
from aiperf.dataset.loader.semianalysis_cc_traces_weka import (
    SemiAnalysisCCTracesWekaLoader,
)
from aiperf.dataset.loader.weka_trace import WekaTraceLoader
from aiperf.dataset.loader.weka_trace_models import WekaTrace
from aiperf.plugin import plugins
from aiperf.plugin.enums import (
    DatasetSamplingStrategy,
    PluginType,
    PublicDatasetType,
)

# Fixtures and helpers


_NO_SUBAGENTS_HF_DATASET_NAME = "semianalysisai/cc-traces-weka-no-subagents-051826"


@pytest.fixture
def user_config():
    """A real v2 BenchmarkRun (named ``user_config`` for minimal churn)."""
    from tests.unit.dataset.loader.conftest import make_weka_run

    return make_weka_run(model_names=["test-model"], weka_nested_timestamp_basis="auto")


def _make_trace_dict(
    trace_id: str = "trace-1", *, with_request: bool = True
) -> dict[str, Any]:
    """Smallest valid WekaTrace row dict (matches existing model tests)."""
    requests: list[dict[str, Any]] = []
    if with_request:
        requests.append({"t": 0.0, "type": "n", "model": "m", "in": 10, "out": 1})
    return {
        "id": trace_id,
        "models": ["m"],
        "block_size": 64,
        "hash_id_scope": "local",
        "requests": requests,
    }


def _subagent(marker_t: float, inner_t: float) -> dict[str, Any]:
    return {
        "t": marker_t,
        "type": "subagent",
        "agent_id": "agent-1",
        "subagent_type": "Explore",
        "duration_ms": 100,
        "total_tokens": 11,
        "tool_use_count": 0,
        "status": "completed",
        "requests": [
            {
                "t": inner_t,
                "type": "n",
                "model": "m",
                "in": 10,
                "out": 1,
            }
        ],
        "models": ["m"],
    }


@pytest.fixture
async def loader(user_config) -> SemiAnalysisCCTracesWekaLoader:
    pg = MagicMock()
    return SemiAnalysisCCTracesWekaLoader(
        run=user_config,
        hf_dataset_name=_NO_SUBAGENTS_HF_DATASET_NAME,
        hf_split="train",
        prompt_generator=pg,
        default_block_size=64,
    )


# Constructor wiring


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["preflight", "reconstruction"])
async def test_slow_weka_processing_keeps_the_event_loop_responsive(
    loader: SemiAnalysisCCTracesWekaLoader,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    responsive = False

    def slow_processing(data: Any) -> list[Any]:
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(timeout=20), "Weka processing blocked the event loop"
        assert responsive, "the heartbeat task could not run during Weka processing"
        return []

    async def heartbeat() -> None:
        nonlocal responsive
        await entered.wait()
        responsive = True
        release.set()

    if stage == "preflight":
        monkeypatch.setattr(loader, "_validate_rows", slow_processing)
        monkeypatch.setattr(
            "aiperf.dataset.loader.base_hf_dataset.BaseHFDatasetLoader.load_dataset",
            AsyncMock(return_value={"dataset": []}),
        )
        operation = loader.load_dataset()
    else:
        monkeypatch.setattr(loader._weka, "convert_to_conversations", slow_processing)
        operation = loader.convert_to_conversations({})

    pulse = asyncio.create_task(heartbeat())
    try:
        assert await operation == []
        await asyncio.wait_for(pulse, timeout=20)
    finally:
        release.set()
        pulse.cancel()
        await asyncio.gather(pulse, return_exceptions=True)


@pytest.mark.asyncio
class TestConstructorWiring:
    """The HF loader must construct a delegated WekaTraceLoader correctly."""

    async def test_constructs_inner_weka_loader_with_no_filename(
        self, loader: SemiAnalysisCCTracesWekaLoader
    ) -> None:
        assert isinstance(loader._weka, WekaTraceLoader)
        assert loader._weka.filename is None
        assert loader._weka._path is None

    async def test_propagates_prompt_generator_to_inner_loader(
        self, user_config
    ) -> None:
        pg = MagicMock()
        loader = SemiAnalysisCCTracesWekaLoader(
            run=user_config,
            hf_dataset_name=_NO_SUBAGENTS_HF_DATASET_NAME,
            prompt_generator=pg,
            default_block_size=64,
        )
        assert loader._weka.prompt_generator is pg

    async def test_default_block_size_is_not_a_block_size_override(
        self, user_config
    ) -> None:
        """Each row declares its own block_size; the plugin default must not override it."""
        loader = SemiAnalysisCCTracesWekaLoader(
            run=user_config,
            hf_dataset_name=_NO_SUBAGENTS_HF_DATASET_NAME,
            prompt_generator=MagicMock(),
            default_block_size=128,
        )
        assert loader._weka._user_block_size_override is None

    async def test_streaming_forced_off_even_when_caller_passes_true(
        self, user_config
    ) -> None:
        loader = SemiAnalysisCCTracesWekaLoader(
            run=user_config,
            hf_dataset_name=_NO_SUBAGENTS_HF_DATASET_NAME,
            prompt_generator=MagicMock(),
            default_block_size=64,
            streaming=True,
        )
        assert loader.streaming is False

    async def test_records_hf_dataset_name(
        self, loader: SemiAnalysisCCTracesWekaLoader
    ) -> None:
        assert loader.hf_dataset_name == _NO_SUBAGENTS_HF_DATASET_NAME
        assert loader.hf_split == "train"

    async def test_hub_commit_is_pinned_for_loading(
        self, loader: SemiAnalysisCCTracesWekaLoader
    ) -> None:
        with (
            patch("huggingface_hub.HfApi") as api,
            patch.object(BaseHFDatasetLoader, "_load_hf_dataset") as load,
        ):
            api.return_value.dataset_info.return_value.sha = "a" * 40

            def load_pinned_dataset() -> SimpleNamespace:
                assert loader.hf_revision == "a" * 40
                return SimpleNamespace(
                    cache_files=[{"filename": f"/cache/{'a' * 40}/data.arrow"}]
                )

            load.side_effect = load_pinned_dataset
            loader._load_hf_dataset()

        assert loader.hf_revision == "a" * 40
        assert loader.source_hf_commit == "a" * 40
        api.return_value.dataset_info.assert_called_once_with(
            loader.hf_dataset_name, revision=None, timeout=10
        )
        load.assert_called_once_with()

    async def test_cached_fallback_does_not_claim_a_different_hub_commit(
        self, loader: SemiAnalysisCCTracesWekaLoader
    ) -> None:
        with (
            patch("huggingface_hub.HfApi") as api,
            patch.object(BaseHFDatasetLoader, "_load_hf_dataset") as load,
            patch.object(loader, "warning") as warning,
        ):
            api.return_value.dataset_info.return_value.sha = "b" * 40

            def load_pinned_dataset() -> SimpleNamespace:
                assert loader.hf_revision == "b" * 40
                return SimpleNamespace(
                    cache_files=[{"filename": f"/cache/{'a' * 40}/data.arrow"}]
                )

            load.side_effect = load_pinned_dataset
            loader._load_hf_dataset()

        assert loader.hf_revision == "b" * 40
        assert loader.source_hf_commit is None
        warning.assert_called_once_with(
            f"Hub commit not confirmed for {loader.hf_dataset_name}; "
            "recording row digest only"
        )
        api.return_value.dataset_info.assert_called_once_with(
            loader.hf_dataset_name, revision=None, timeout=10
        )

    async def test_cache_root_named_for_commit_does_not_confirm_cached_revision(
        self, loader: SemiAnalysisCCTracesWekaLoader
    ) -> None:
        with (
            patch("huggingface_hub.HfApi") as api,
            patch.object(BaseHFDatasetLoader, "_load_hf_dataset") as load,
        ):
            api.return_value.dataset_info.return_value.sha = "b" * 40
            load.return_value = SimpleNamespace(
                cache_files=[
                    {
                        "filename": f"/cache/{'b' * 40}/repo/default/0.0.0/{'a' * 40}/data.arrow"
                    }
                ]
            )
            loader._load_hf_dataset()

        assert loader.source_hf_commit is None


# Row validation: load_dataset


@pytest.mark.asyncio
class TestLoadDatasetRowValidation:
    """``load_dataset`` returns ``{trace_id: [WekaTrace]}`` after validating rows."""

    async def test_returns_validated_traces_keyed_by_id(
        self, loader: SemiAnalysisCCTracesWekaLoader
    ) -> None:
        rows = [_make_trace_dict("a"), _make_trace_dict("b")]
        with patch(
            "aiperf.dataset.loader.semianalysis_cc_traces_weka.BaseHFDatasetLoader.load_dataset",
            new=AsyncMock(return_value={"dataset": rows}),
        ):
            result = await loader.load_dataset()

        assert set(result.keys()) == {"a", "b"}
        for trace_id, traces in result.items():
            assert len(traces) == 1
            assert isinstance(traces[0], WekaTrace)
            assert traces[0].id == trace_id

    async def test_source_digest_tracks_validated_rows_before_selection(
        self, loader: SemiAnalysisCCTracesWekaLoader
    ) -> None:
        rows = [_make_trace_dict("a"), _make_trace_dict("b")]
        dataset = loader.run.cfg.get_default_dataset()
        dataset.entries = 1
        # The shared Weka fixture uses FileDataset; add the public-only cap marker.
        object.__setattr__(dataset, "entries_explicit", True)
        assert list(loader._validate_rows(rows)) == ["a"]
        original = loader.source_sha256
        assert original is not None and len(original) == 64

        assert list(loader._validate_rows(rows)) == ["a"]
        assert loader.source_sha256 == original

        rows[1]["requests"][0]["in"] = 11
        assert list(loader._validate_rows(rows)) == ["a"]
        assert loader.source_sha256 != original

    async def test_empty_dataset_returns_empty_dict(
        self, loader: SemiAnalysisCCTracesWekaLoader
    ) -> None:
        with patch(
            "aiperf.dataset.loader.semianalysis_cc_traces_weka.BaseHFDatasetLoader.load_dataset",
            new=AsyncMock(return_value={"dataset": []}),
        ):
            result = await loader.load_dataset()
        assert result == {}

    async def test_invalid_row_raises_dataset_loader_error_with_index(
        self, loader: SemiAnalysisCCTracesWekaLoader
    ) -> None:
        bad_row = {"id": "x"}  # missing required fields
        rows = [_make_trace_dict("good"), bad_row]
        with (
            patch(
                "aiperf.dataset.loader.semianalysis_cc_traces_weka.BaseHFDatasetLoader.load_dataset",
                new=AsyncMock(return_value={"dataset": rows}),
            ),
            pytest.raises(DatasetLoaderError, match="failed WekaTrace validation"),
        ):
            await loader.load_dataset()

    async def test_invalid_row_message_includes_row_index(
        self, loader: SemiAnalysisCCTracesWekaLoader
    ) -> None:
        rows = [_make_trace_dict("good"), {"id": "x"}]
        with (
            patch(
                "aiperf.dataset.loader.semianalysis_cc_traces_weka.BaseHFDatasetLoader.load_dataset",
                new=AsyncMock(return_value={"dataset": rows}),
            ),
            pytest.raises(DatasetLoaderError) as exc_info,
        ):
            await loader.load_dataset()
        # Bad row is at index 1.
        assert "Row 1" in str(exc_info.value)

    async def test_duplicate_trace_id_raises_dataset_loader_error(
        self, loader: SemiAnalysisCCTracesWekaLoader
    ) -> None:
        rows = [_make_trace_dict("dup"), _make_trace_dict("dup")]
        with (
            patch(
                "aiperf.dataset.loader.semianalysis_cc_traces_weka.BaseHFDatasetLoader.load_dataset",
                new=AsyncMock(return_value={"dataset": rows}),
            ),
            pytest.raises(DatasetLoaderError, match="Duplicate trace id"),
        ):
            await loader.load_dataset()

    async def test_timestamp_preflight_scans_rows_before_context_filter(self) -> None:
        from tests.unit.dataset.loader.conftest import make_weka_run

        run = make_weka_run(
            model_names=["test-model"],
            max_context_length=100,
            weka_nested_timestamp_basis="auto",
        )
        loader = SemiAnalysisCCTracesWekaLoader(
            run=run,
            hf_dataset_name=_NO_SUBAGENTS_HF_DATASET_NAME,
            prompt_generator=MagicMock(),
        )
        valid = _make_trace_dict("valid")
        malformed_filtered_out = _make_trace_dict("malformed")
        malformed_filtered_out["requests"][0]["in"] = 1_000
        malformed_filtered_out["requests"].append(_subagent(10.0, float("nan")))

        with pytest.raises(
            DatasetLoaderError,
            match=r"Trace 'malformed' in row 1.*must be finite",
        ):
            loader._validate_rows([valid, malformed_filtered_out])


# Delegation to WekaTraceLoader


@pytest.mark.asyncio
class TestConvertToConversationsDelegation:
    """``convert_to_conversations`` delegates to the inner WekaTraceLoader so file- and HF-based replay share backing code."""

    async def test_delegates_to_inner_weka_convert(
        self, loader: SemiAnalysisCCTracesWekaLoader
    ) -> None:
        sentinel = [object()]
        loader._weka.convert_to_conversations = MagicMock(return_value=sentinel)

        data = {"trace-1": [WekaTrace.model_validate(_make_trace_dict("trace-1"))]}
        result = await loader.convert_to_conversations(data)

        assert result is sentinel
        loader._weka.convert_to_conversations.assert_called_once_with(data)


# Sampling strategy


class TestSamplingStrategy:
    def test_preferred_sampling_strategy_is_sequential(self) -> None:
        assert (
            SemiAnalysisCCTracesWekaLoader.get_preferred_sampling_strategy()
            == DatasetSamplingStrategy.SEQUENTIAL
        )


# Plugin registry integration


class TestPluginRegistry:
    def test_class_registered_under_public_dataset_loader(self) -> None:
        cls = plugins.get_class(
            PluginType.PUBLIC_DATASET_LOADER,
            PublicDatasetType.SEMIANALYSIS_CC_TRACES_WEKA,
        )
        assert cls is SemiAnalysisCCTracesWekaLoader

    def test_metadata_marks_loader_as_trace(self) -> None:
        meta = plugins.get_public_dataset_loader_metadata(
            PublicDatasetType.SEMIANALYSIS_CC_TRACES_WEKA
        )
        assert meta.is_trace is True

    def test_metadata_carries_default_block_size(self) -> None:
        meta = plugins.get_public_dataset_loader_metadata(
            PublicDatasetType.SEMIANALYSIS_CC_TRACES_WEKA
        )
        assert meta.default_block_size == 64

    def test_metadata_default_prompt_corpus_is_coding(self) -> None:
        meta = plugins.get_public_dataset_loader_metadata(
            PublicDatasetType.SEMIANALYSIS_CC_TRACES_WEKA
        )
        assert meta.default_prompt_corpus == PromptCorpus.CODING

    def test_metadata_weka_hf_is_trace(self) -> None:
        meta = plugins.get_public_dataset_loader_metadata(PublicDatasetType.WEKA_HF)
        assert meta.is_trace is True

    def test_metadata_weka_hf_has_no_pinned_dataset_name(self) -> None:
        meta = plugins.get_public_dataset_loader_metadata(PublicDatasetType.WEKA_HF)
        assert meta.hf_dataset_name is None

    def test_metadata_weka_hf_carries_default_block_size(self) -> None:
        meta = plugins.get_public_dataset_loader_metadata(PublicDatasetType.WEKA_HF)
        assert meta.default_block_size == 64

    def test_metadata_weka_hf_default_prompt_corpus_is_coding(self) -> None:
        meta = plugins.get_public_dataset_loader_metadata(PublicDatasetType.WEKA_HF)
        assert meta.default_prompt_corpus == PromptCorpus.CODING

    def test_metadata_hf_dataset_name_pinned(self) -> None:
        meta = plugins.get_public_dataset_loader_metadata(
            PublicDatasetType.SEMIANALYSIS_CC_TRACES_WEKA_NO_SUBAGENTS
        )
        assert meta.hf_dataset_name == _NO_SUBAGENTS_HF_DATASET_NAME

    def test_metadata_default_weka_alias_hf_dataset_name_pinned(self) -> None:
        meta = plugins.get_public_dataset_loader_metadata(
            PublicDatasetType.SEMIANALYSIS_CC_TRACES_WEKA
        )
        assert meta.hf_dataset_name == _NO_SUBAGENTS_HF_DATASET_NAME
