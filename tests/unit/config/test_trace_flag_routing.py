# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agentx trace-replay flags (--prompt-corpus, --cache-bust, --inter-turn-delay-cap-seconds, ...) route natively onto file and public trace datasets through the converter."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import Mock

import pytest
from pytest import param

from aiperf.config.dataset import FileDataset, PublicDataset
from aiperf.config.flags._converter_dataset import build_dataset
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.config.flags.converter import convert_cli_to_aiperf
from aiperf.config.flags.resolver import (
    _apply_dataset_overrides,
    resolve_config,
)
from aiperf.config.loader.errors import ConfigurationError
from aiperf.config.resolution.plan import BenchmarkRun
from aiperf.dataset.composer.public import PublicDatasetComposer
from aiperf.dataset.loader.hf_mooncake_trace import HFMooncakeTraceDatasetLoader
from aiperf.plugin.enums import CustomDatasetType, PublicDatasetType
from tests.unit.conftest import make_run_from_cli

_WEKA_HF = PublicDatasetType.SEMIANALYSIS_CC_TRACES_WEKA_WITH_SUBAGENTS


@pytest.fixture
def trace_jsonl(tmp_path: Path) -> Path:
    p = tmp_path / "trace.jsonl"
    p.touch()
    return p


def _file_cli(trace_jsonl: Path, **extra: object) -> CLIConfig:
    dataset_type = extra.pop("custom_dataset_type", CustomDatasetType.MOONCAKE_TRACE)
    return CLIConfig(
        model_names=["test-model"],
        endpoint_type="chat",
        input_file=str(trace_jsonl),
        custom_dataset_type=dataset_type,
        **extra,
    )


def _public_cli(**extra: object) -> CLIConfig:
    return CLIConfig(
        model_names=["test-model"],
        endpoint_type="chat",
        public_dataset=_WEKA_HF,
        **extra,
    )


class TestWekaTimestampConfigRoundTrip:
    @pytest.mark.parametrize("format", ["single_turn", "multi_turn", "mooncake_trace"])
    def test_non_weka_file_round_trip(self, trace_jsonl: Path, format: str) -> None:
        dataset = FileDataset(
            type="file", name="default", path=trace_jsonl, format=format
        )
        dumped = dataset.model_dump(mode="json", exclude_none=True)
        assert "weka_nested_timestamp_basis" not in dumped
        assert FileDataset.model_validate(dumped).weka_nested_timestamp_basis is None
        assert (
            FileDataset.model_validate(dataset.model_dump()).weka_nested_timestamp_basis
            is None
        )

    @pytest.mark.parametrize("source", ["file", "public"])
    def test_non_weka_benchmark_run_round_trip(
        self, trace_jsonl: Path, source: str, tmp_path: Path
    ) -> None:
        cli = (
            _file_cli(trace_jsonl, custom_dataset_type=CustomDatasetType.MULTI_TURN)
            if source == "file"
            else CLIConfig(
                model_names=["test-model"], public_dataset=PublicDatasetType.SHAREGPT
            )
        )
        run = BenchmarkRun(
            benchmark_id="weka-config-roundtrip",
            cfg=convert_cli_to_aiperf(cli).benchmark,
            artifact_dir=tmp_path,
        )
        restored = BenchmarkRun.model_validate(
            run.model_dump(mode="json", exclude_none=True)
        )
        assert restored.cfg.datasets[0].weka_nested_timestamp_basis is None

    @pytest.mark.parametrize("basis", ["auto", "absolute", "relative"])
    @pytest.mark.parametrize("source", ["file", "public"])
    def test_weka_basis_survives_round_trip(
        self, trace_jsonl: Path, basis: str, source: str
    ) -> None:
        dataset = (
            FileDataset(
                type="file",
                name="default",
                path=trace_jsonl,
                format="weka_trace",
                weka_nested_timestamp_basis=basis,
            )
            if source == "file"
            else PublicDataset(
                type="public",
                name="default",
                dataset=_WEKA_HF,
                weka_nested_timestamp_basis=basis,
            )
        )
        restored = type(dataset).model_validate(
            dataset.model_dump(mode="json", exclude_none=True)
        )
        assert restored.weka_nested_timestamp_basis == basis

    @pytest.mark.parametrize("basis", ["auto", "absolute", "relative"])
    @pytest.mark.parametrize("source", ["file", "public"])
    def test_explicit_weka_basis_rejected_for_known_non_weka(
        self, trace_jsonl: Path, basis: str, source: str
    ) -> None:
        with pytest.raises(ValueError, match="weka-nested-timestamp-basis"):
            if source == "file":
                FileDataset(
                    type="file",
                    name="default",
                    path=trace_jsonl,
                    format="multi_turn",
                    weka_nested_timestamp_basis=basis,
                )
            else:
                PublicDataset(
                    type="public",
                    name="default",
                    dataset=PublicDatasetType.SHAREGPT,
                    weka_nested_timestamp_basis=basis,
                )


class TestPromptCorpusRouting:
    def test_routes_onto_file_trace(self, trace_jsonl: Path) -> None:
        out = build_dataset(_file_cli(trace_jsonl, prompt_corpus="coding"))
        assert out["type"] == "file"
        assert out.get("prompts", {}).get("corpus") == "coding"
        ds = convert_cli_to_aiperf(
            _file_cli(trace_jsonl, prompt_corpus="coding")
        ).benchmark.datasets[0]
        assert ds.prompts is not None
        assert ds.prompts.corpus == "coding"

    def test_routes_onto_public_weka_hf(self) -> None:
        out = build_dataset(_public_cli(prompt_corpus="coding"))
        assert out["type"] == "public"
        assert out.get("prompts", {}).get("corpus") == "coding"
        ds = convert_cli_to_aiperf(
            _public_cli(prompt_corpus="coding")
        ).benchmark.datasets[0]
        assert ds.prompts is not None
        assert ds.prompts.corpus == "coding"

    def test_routes_onto_synthetic_prompts_corpus(self) -> None:
        cli = CLIConfig(
            model_names=["test-model"],
            endpoint_type="chat",
            prompt_corpus="coding",
            prompt_input_tokens_mean=16,
        )
        out = build_dataset(cli)
        assert out["type"] == "synthetic"
        assert out.get("prompts", {}).get("corpus") == "coding"


class TestCacheBustRouting:
    def test_routes_onto_file_trace(self, trace_jsonl: Path) -> None:
        out = build_dataset(_file_cli(trace_jsonl, cache_bust="first_turn_prefix"))
        assert out.get("cache_bust") == {"target": "first_turn_prefix"}
        ds = convert_cli_to_aiperf(
            _file_cli(trace_jsonl, cache_bust="first_turn_prefix")
        ).benchmark.datasets[0]
        assert str(ds.cache_bust.target) == "first_turn_prefix"

    def test_routes_onto_public_weka_hf(self) -> None:
        out = build_dataset(_public_cli(cache_bust="first_turn_prefix"))
        assert out.get("cache_bust") == {"target": "first_turn_prefix"}
        ds = convert_cli_to_aiperf(
            _public_cli(cache_bust="first_turn_prefix")
        ).benchmark.datasets[0]
        assert str(ds.cache_bust.target) == "first_turn_prefix"

    def test_media_uuids_routes_onto_file_trace(self, trace_jsonl: Path) -> None:
        cli = _file_cli(
            trace_jsonl, cache_bust="system_suffix", cache_bust_media_uuids=True
        )
        assert build_dataset(cli).get("cache_bust") == {
            "target": "system_suffix",
            "media_uuids": True,
        }
        benchmark = convert_cli_to_aiperf(cli).benchmark
        assert benchmark.is_cache_bust_media_uuids_enabled()

    def test_media_uuids_routes_onto_synthetic_prompts(self) -> None:
        cli = CLIConfig(
            model_names=["test-model"],
            endpoint_type="chat",
            cache_bust="first_turn_prefix",
            cache_bust_media_uuids=True,
        )
        assert build_dataset(cli)["prompts"]["cache_bust"] == {
            "target": "first_turn_prefix",
            "media_uuids": True,
        }
        benchmark = convert_cli_to_aiperf(cli).benchmark
        assert benchmark.is_cache_bust_media_uuids_enabled()

    def test_scope_routes_onto_file_trace(self, trace_jsonl: Path) -> None:
        cli = _file_cli(trace_jsonl, cache_bust="system_prefix", cache_bust_scope="run")
        assert build_dataset(cli).get("cache_bust") == {
            "target": "system_prefix",
            "scope": "run",
        }
        assert str(convert_cli_to_aiperf(cli).benchmark.get_cache_bust_scope()) == "run"

    def test_scope_routes_onto_public_weka_hf(self) -> None:
        cli = _public_cli(cache_bust="first_turn_prefix", cache_bust_scope="run")
        assert str(convert_cli_to_aiperf(cli).benchmark.get_cache_bust_scope()) == "run"

    def test_scope_routes_onto_synthetic_prompts(self) -> None:
        cli = CLIConfig(
            model_names=["test-model"],
            endpoint_type="chat",
            cache_bust="first_turn_prefix",
            cache_bust_scope="run",
        )
        assert build_dataset(cli)["prompts"]["cache_bust"] == {
            "target": "first_turn_prefix",
            "scope": "run",
        }
        assert str(convert_cli_to_aiperf(cli).benchmark.get_cache_bust_scope()) == "run"

    def test_scope_defaults_to_play(self, trace_jsonl: Path) -> None:
        cli = _file_cli(trace_jsonl, cache_bust="system_suffix")
        assert (
            str(convert_cli_to_aiperf(cli).benchmark.get_cache_bust_scope()) == "play"
        )

    @pytest.mark.parametrize(
        "target",
        [
            param(None, id="unset"),
            param("none", id="none"),
            param("warmup_isolation_system", id="warmup_isolation_system"),
        ],
    )  # fmt: skip
    def test_run_scope_needs_a_rid_target(
        self, trace_jsonl: Path, target: str | None
    ) -> None:
        extra = {} if target is None else {"cache_bust": target}
        cli = _file_cli(trace_jsonl, cache_bust_scope="run", **extra)
        with pytest.raises(ValueError, match="--cache-bust-scope run requires a RID"):
            convert_cli_to_aiperf(cli)

    def test_run_scope_needs_a_rid_target_on_synthetic_and_public(self) -> None:
        synthetic = CLIConfig(
            model_names=["test-model"], endpoint_type="chat", cache_bust_scope="run"
        )
        for cli in (synthetic, _public_cli(cache_bust_scope="run")):
            with pytest.raises(
                ValueError, match="--cache-bust-scope run requires a RID"
            ):
                convert_cli_to_aiperf(cli)

    def test_run_scope_rejects_explicit_random_pool(self, trace_jsonl: Path) -> None:
        cli = _file_cli(
            trace_jsonl,
            custom_dataset_type=CustomDatasetType.RANDOM_POOL,
            cache_bust="system_prefix",
            cache_bust_scope="run",
        )
        with pytest.raises(ValueError, match="rejected with the random_pool"):
            convert_cli_to_aiperf(cli)

    def test_cli_scope_composes_with_config_file_target(self, tmp_path: Path) -> None:
        trace = tmp_path / "trace.jsonl"
        trace.write_text('{"text": "hi", "hash_ids": [1]}\n')
        cfg = tmp_path / "trace.yaml"
        cfg.write_text(
            f"""\
schemaVersion: "2.0"
benchmark:
  model: test-model
  endpoint:
    url: http://localhost:8000
  dataset:
    type: file
    path: {trace}
    format: mooncake_trace
    cache_bust:
      target: system_prefix
  phases:
    type: concurrency
    concurrency: 1
    requests: 1
"""
        )
        resolved = resolve_config(CLIConfig(cache_bust_scope="run"), cfg)
        assert str(resolved.benchmark.get_cache_bust_target()) == "system_prefix"
        assert str(resolved.benchmark.get_cache_bust_scope()) == "run"

    def test_media_uuids_defaults_off(self, trace_jsonl: Path) -> None:
        cli = _file_cli(trace_jsonl, cache_bust="system_suffix")
        benchmark = convert_cli_to_aiperf(cli).benchmark
        assert not benchmark.is_cache_bust_media_uuids_enabled()

    @pytest.mark.parametrize(
        "target",
        [
            param("none", id="none"),
            param("warmup_isolation_system", id="warmup_isolation_system"),
            param("warmup_isolation_first_turn", id="warmup_isolation_first_turn"),
        ],
    )  # fmt: skip
    def test_media_uuids_needs_a_rid_target(
        self, trace_jsonl: Path, target: str
    ) -> None:
        cli = _file_cli(trace_jsonl, cache_bust=target, cache_bust_media_uuids=True)
        with pytest.raises(ValueError, match="--cache-bust-media-uuids requires a RID"):
            convert_cli_to_aiperf(cli)

    @pytest.mark.parametrize(
        "endpoint_type",
        [
            param("responses", id="responses"),
            param("messages", id="messages"),
        ],
    )  # fmt: skip
    def test_media_uuids_needs_the_chat_endpoint(self, endpoint_type: str) -> None:
        cli = CLIConfig(
            model_names=["test-model"],
            endpoint_type=endpoint_type,
            cache_bust="first_turn_prefix",
            cache_bust_media_uuids=True,
        )
        with pytest.raises(ValueError, match="requires endpoint type 'chat'"):
            convert_cli_to_aiperf(cli)


class TestInterTurnDelayCapRouting:
    @pytest.mark.parametrize(
        "cli_factory_id",
        [param("file", id="file"), param("public", id="public_weka_hf")],
    )
    def test_routes_onto_trace_datasets(
        self, trace_jsonl: Path, cli_factory_id: str
    ) -> None:
        def _cli() -> CLIConfig:
            return (
                _file_cli(trace_jsonl, inter_turn_delay_cap_seconds=60.0)
                if cli_factory_id == "file"
                else _public_cli(inter_turn_delay_cap_seconds=60.0)
            )

        out = build_dataset(_cli())
        assert out.get("inter_turn_delay_cap_seconds") == 60.0
        ds = convert_cli_to_aiperf(_cli()).benchmark.datasets[0]
        assert ds.inter_turn_delay_cap_seconds == 60.0


class TestTraceDelayFlagRouting:
    """The trace-delay flags route onto both file and public datasets rather than being dropped by build_dataset."""

    @pytest.mark.parametrize(
        "cli_factory_id",
        [param("file", id="file"), param("public", id="public_weka_hf")],
    )
    def test_ignore_trace_delays_routes(
        self, trace_jsonl: Path, cli_factory_id: str
    ) -> None:
        def _cli() -> CLIConfig:
            return (
                _file_cli(trace_jsonl, ignore_trace_delays=True)
                if cli_factory_id == "file"
                else _public_cli(ignore_trace_delays=True)
            )

        out = build_dataset(_cli())
        assert out.get("ignore_trace_delays") is True
        ds = convert_cli_to_aiperf(_cli()).benchmark.datasets[0]
        assert ds.ignore_trace_delays is True

    @pytest.mark.parametrize(
        "cli_factory_id",
        [param("file", id="file"), param("public", id="public_weka_hf")],
    )
    def test_use_think_time_only_routes(
        self, trace_jsonl: Path, cli_factory_id: str
    ) -> None:
        def _cli() -> CLIConfig:
            return (
                _file_cli(trace_jsonl, use_think_time_only=True)
                if cli_factory_id == "file"
                else _public_cli(use_think_time_only=True)
            )

        out = build_dataset(_cli())
        assert out.get("use_think_time_only") is True
        ds = convert_cli_to_aiperf(_cli()).benchmark.datasets[0]
        assert ds.use_think_time_only is True

    @pytest.mark.parametrize(
        "cli_factory_id",
        [param("file", id="file"), param("public", id="public_weka_hf")],
    )
    def test_weka_nested_timestamp_basis_routes(
        self, trace_jsonl: Path, cli_factory_id: str
    ) -> None:
        def _cli() -> CLIConfig:
            return (
                _file_cli(
                    trace_jsonl,
                    custom_dataset_type=CustomDatasetType.WEKA_TRACE,
                    weka_nested_timestamp_basis="relative",
                )
                if cli_factory_id == "file"
                else _public_cli(weka_nested_timestamp_basis="relative")
            )

        out = build_dataset(_cli())
        assert out["weka_nested_timestamp_basis"] == "relative"
        ds = convert_cli_to_aiperf(_cli()).benchmark.datasets[0]
        assert ds.weka_nested_timestamp_basis == "relative"

    @pytest.mark.parametrize(
        "cli_factory_id",
        [param("file", id="file"), param("public", id="public_weka_hf")],
    )
    def test_trace_idle_gap_cap_routes(
        self, trace_jsonl: Path, cli_factory_id: str
    ) -> None:
        def _cli() -> CLIConfig:
            return (
                _file_cli(trace_jsonl, trace_idle_gap_cap_seconds=10.0)
                if cli_factory_id == "file"
                else _public_cli(trace_idle_gap_cap_seconds=10.0)
            )

        out = build_dataset(_cli())
        assert out.get("trace_idle_gap_cap_seconds") == 10.0
        ds = convert_cli_to_aiperf(_cli()).benchmark.datasets[0]
        assert ds.trace_idle_gap_cap_seconds == 10.0


class TestSynthesisCapRouting:
    """--max-isl/--max-osl route into a synthesis sub-config on both file and public (weka_hf) datasets."""

    def test_routes_onto_file_trace(self, trace_jsonl: Path) -> None:
        ds = convert_cli_to_aiperf(
            _file_cli(trace_jsonl, synthesis_max_isl=4096, synthesis_max_osl=512)
        ).benchmark.datasets[0]
        assert ds.synthesis is not None
        assert ds.synthesis.max_isl == 4096
        assert ds.synthesis.max_osl == 512

    def test_routes_onto_public_weka_hf(self) -> None:
        ds = convert_cli_to_aiperf(
            _public_cli(synthesis_max_isl=4096, synthesis_max_osl=512)
        ).benchmark.datasets[0]
        assert ds.synthesis is not None
        assert ds.synthesis.max_isl == 4096
        assert ds.synthesis.max_osl == 512


class TestSynthesisYamlOverride:
    """Explicit synthesis flags overlay valid YAML datasets and report invalid shapes."""

    async def test_cli_overrides_yaml_synthesis(
        self, tmp_path: Path, trace_jsonl: Path
    ) -> None:
        config_file = tmp_path / "base.yaml"
        await asyncio.to_thread(
            config_file.write_text,
            f"""
schemaVersion: "2.0"
benchmark:
  model: target-model
  endpoint:
    url: http://localhost:8000
    type: chat
  dataset:
    type: file
    path: {trace_jsonl}
    format: mooncake_trace
    synthesis:
      speedupRatio: 2.0
      maxOsl: 16000
  profiling:
    type: concurrency
    requests: 1
    concurrency: 1
""",
        )

        config = await asyncio.to_thread(
            resolve_config,
            CLIConfig(config_file=config_file, synthesis_max_osl=12000),
        )
        dataset = config.benchmark.get_default_dataset()

        assert dataset.synthesis is not None
        assert dataset.synthesis.max_osl == 12000
        assert dataset.synthesis.speedup_ratio == 2.0

    @pytest.mark.parametrize(
        "datasets",
        [
            param([], id="empty"),
            param([None], id="first-not-dict"),
        ],
    )  # fmt: skip
    def test_invalid_yaml_datasets_raise(self, datasets: list[object]) -> None:
        merged = {"benchmark": {"datasets": datasets}}

        with pytest.raises(
            ConfigurationError, match="require a dataset in the config file"
        ):
            _apply_dataset_overrides(merged, CLIConfig(synthesis_max_osl=512))

    def test_multiple_yaml_datasets_warns_and_updates_only_first(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        first = {
            "type": "file",
            "synthesis": {"speedupRatio": 2.0, "maxOsl": 16000},
        }
        second = {"type": "file", "synthesis": {"maxOsl": 8000}}
        merged = {"benchmark": {"datasets": [first, second]}}

        with caplog.at_level("WARNING", logger="aiperf.config.flags.resolver"):
            _apply_dataset_overrides(merged, CLIConfig(synthesis_max_osl=12000))

        assert "apply only to the first dataset" in caplog.text
        assert first["synthesis"] == {"speedupRatio": 2.0, "max_osl": 12000}
        assert second["synthesis"] == {"maxOsl": 8000}

    def test_non_trace_yaml_dataset_is_rejected(self) -> None:
        """Synthesis has no meaning on a synthetic dataset, so say so.

        This previously warned and dropped the flag; a warning on stderr is
        not enough when the result is a benchmark that ignored what the user
        asked for.
        """
        dataset = {"type": "synthetic"}
        merged = {"benchmark": {"datasets": [dataset]}}

        with pytest.raises(ConfigurationError, match="have no effect"):
            _apply_dataset_overrides(merged, CLIConfig(synthesis_max_osl=512))

        assert dataset == {"type": "synthetic"}

    @pytest.mark.parametrize(
        ("cli_kwargs", "match"),
        [
            param(
                {"synthesis_speedup_ratio": 2.0},
                "--synthesis-speedup-ratio is not supported",
                id="speedup",
            ),
            param(
                {"synthesis_prompt_len_multiplier": 2.0},
                "hash_ids",
                id="prompt-reshaping",
            ),
        ],
    )  # fmt: skip
    def test_baseten_yaml_rejects_unsupported_synthesis(
        self, cli_kwargs: dict[str, object], match: str
    ) -> None:
        merged = {
            "benchmark": {"datasets": [{"type": "file", "format": "baseten_trace"}]}
        }

        with pytest.raises(ValueError, match=match) as exc_info:
            _apply_dataset_overrides(merged, CLIConfig(**cli_kwargs))

        assert "YAML format: baseten_trace" in str(exc_info.value)
        assert "--custom-dataset-type" not in str(exc_info.value)

    def test_baseten_yaml_accepts_output_len_synthesis(self) -> None:
        dataset = {"type": "file", "format": "baseten_trace"}
        merged = {"benchmark": {"datasets": [dataset]}}

        _apply_dataset_overrides(merged, CLIConfig(synthesis_output_len_multiplier=2.0))

        assert dataset["synthesis"] == {"output_len_multiplier": 2.0}


class TestOslFallbackRouting:
    """The --osl per-record fallback routes onto the flat osl field on either file or public datasets."""

    def test_routes_onto_file_trace(self, trace_jsonl: Path) -> None:
        ds = convert_cli_to_aiperf(
            _file_cli(trace_jsonl, prompt_output_tokens_mean=128)
        ).benchmark.datasets[0]
        assert ds.osl is not None
        assert ds.osl.expected_value == 128

    def test_routes_onto_public_weka_hf(self) -> None:
        ds = convert_cli_to_aiperf(
            _public_cli(prompt_output_tokens_mean=128)
        ).benchmark.datasets[0]
        assert ds.osl is not None
        assert ds.osl.expected_value == 128


class TestWekaHfFailFast:
    """weka_hf <-> hf_weka_dataset consistency is validated at config-load time so a missing/mismatched repo fails fast."""

    def test_weka_hf_without_repo_raises(self):
        from aiperf.config.dataset.config import PublicDataset

        with pytest.raises(ValueError, match="requires"):
            PublicDataset(type="public", name="m", dataset=PublicDatasetType.WEKA_HF)

    def test_weka_hf_empty_repo_raises(self):
        from aiperf.config.dataset.config import PublicDataset

        with pytest.raises(ValueError, match="non-empty"):
            PublicDataset(
                type="public",
                name="m",
                dataset=PublicDatasetType.WEKA_HF,
                hf_weka_dataset="   ",
            )

    def test_hf_weka_dataset_on_non_weka_raises(self):
        from aiperf.config.dataset.config import PublicDataset

        with pytest.raises(ValueError, match="can only be used"):
            PublicDataset(
                type="public",
                name="m",
                dataset=PublicDatasetType.SHAREGPT,
                hf_weka_dataset="example/repo",
            )

    def test_weka_hf_with_repo_strips_and_validates(self):
        from aiperf.config.dataset.config import PublicDataset

        d = PublicDataset(
            type="public",
            name="m",
            dataset=PublicDatasetType.WEKA_HF,
            hf_weka_dataset="  semianalysisai/cc-traces-weka-061526  ",
        )
        assert d.hf_weka_dataset == "semianalysisai/cc-traces-weka-061526"

    def test_pinned_weka_alias_needs_no_repo(self):
        from aiperf.config.dataset.config import PublicDataset

        d = PublicDataset(type="public", name="m", dataset=_WEKA_HF)
        assert d.hf_weka_dataset is None  # registry-defined repo, no flag needed


class TestMooncakeHFFailFast:
    """Mooncake HF repositories and mappings are validated at config-load time."""

    @pytest.mark.parametrize("flags,error", [
        param({"endpoint_type": "completions"}, "requires --endpoint-type chat", id="endpoint"),
        param({"fixed_schedule": True}, "no recorded timing", id="timing"),
        param({"extra_inputs": {"messages": []}}, "must not override.*messages", id="messages"),
        param({"extra_inputs": {"input": "other"}}, "must not override.*input", id="input"),
        param({"extra_inputs": {"model": "other"}}, "must not override.*model", id="model"),
        param({"extra_inputs": {"tools": []}}, "must not override.*tools", id="tools"),
    ])  # fmt: skip
    def test_incompatible_replay_config_raises(
        self, flags: dict[str, object], error: str
    ) -> None:
        with pytest.raises(ValueError, match=error):
            convert_cli_to_aiperf(
                CLIConfig(
                    model_names=["target"],
                    hf_mooncake_dataset="example/trajectories",
                    **flags,
                )
            )

    @pytest.mark.parametrize("repo", [None, "   "])
    def test_missing_or_empty_repo_raises(self, repo: str | None) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            PublicDataset(
                type="public",
                name="m",
                dataset=PublicDatasetType.MOONCAKE_HF,
                hf_mooncake_dataset=repo,
            )

    def test_repo_on_other_loader_raises(self) -> None:
        with pytest.raises(ValueError, match="can only be used with.*mooncake_hf"):
            PublicDataset(
                type="public",
                name="m",
                dataset=PublicDatasetType.SHAREGPT,
                hf_mooncake_dataset="example/repo",
            )

    def test_repo_strips_and_validates(self) -> None:
        dataset = PublicDataset(
            type="public",
            name="m",
            dataset=PublicDatasetType.MOONCAKE_HF,
            hf_mooncake_dataset="  example/trajectories  ",
        )
        assert dataset.hf_mooncake_dataset == "example/trajectories"

    @pytest.mark.parametrize(
        "flags,error",
        [
            param({"public_dataset": "mooncake_hf"}, "requires a non-empty hf_mooncake_dataset", id="missing_repo"),
            param({"public_dataset": "aimo", "hf_mooncake_dataset": "example/repo"}, "--hf-mooncake-dataset", id="wrong_plugin"),
            param({"mooncake_trace_to_hf_mapping": ["messages=turns"]}, "--mooncake-trace-to-hf-mapping", id="orphan_mapping"),
            param({"public_dataset": "aimo", "mooncake_trace_to_hf_mapping": ["messages=turns"]}, "--mooncake-trace-to-hf-mapping", id="mapping_wrong_public_loader"),
            param({"custom_dataset_type": "mooncake_trace", "mooncake_trace_to_hf_mapping": ["messages=turns"]}, "--mooncake-trace-to-hf-mapping", id="mapping_local_trace"),
            param({"hf_mooncake_split": "train"}, "hf_mooncake_split", id="orphan_split"),
            param({"public_dataset": "aimo", "hf_mooncake_split": "train"}, "--hf-mooncake-split", id="split_wrong_public_loader"),
            param({"custom_dataset_type": "mooncake_trace", "hf_mooncake_split": "train"}, "hf_mooncake_split", id="split_local_trace"),
            param({"hf_mooncake_dataset": "example/repo", "hf_mooncake_split": ""}, "hf_mooncake_split", id="empty_split"),
            param({"hf_mooncake_dataset": "example/repo", "hf_mooncake_split": "   "}, "hf_mooncake_split", id="blank_split"),
            param({"hf_mooncake_dataset": "example/repo", "mooncake_trace_to_hf_mapping": ["messages=turns", "messages=other"]}, "Duplicate --mooncake-trace-to-hf-mapping", id="duplicate_mapping"),
            param({"hf_mooncake_dataset": "example/repo", "mooncake_trace_to_hf_mapping": ["messages"]}, "Invalid --mooncake-trace-to-hf-mapping", id="malformed_mapping"),
            param({"hf_mooncake_dataset": "example/repo", "hf_weka_dataset": "example/weka"}, "--hf-mooncake-dataset", id="conflicting_repos"),
            param({"hf_mooncake_dataset": "example/repo", "custom_dataset_type": "mooncake_trace"}, "public.format", id="conflicting_format"),
        ],
    )  # fmt: skip
    def test_invalid_mooncake_flags_raise(
        self, trace_jsonl: Path, flags: dict[str, object], error: str
    ) -> None:
        if "custom_dataset_type" in flags and "hf_mooncake_dataset" not in flags:
            flags = flags | {"input_file": str(trace_jsonl)}
        with pytest.raises(ValueError, match=error):
            convert_cli_to_aiperf(CLIConfig(model_names=["m"], **flags))

    @pytest.mark.parametrize(
        "mapping,error",
        [
            param({"timestamp": "time"}, "unsupported", id="unsupported_target"),
            param({"extra.": "temperature"}, "unsupported", id="empty_extra_key"),
            param({"messages": ""}, "invalid source path", id="empty_source"),
            param({"messages": "nested..messages"}, "invalid source path", id="empty_path_segment"),
        ],
    )  # fmt: skip
    def test_invalid_mooncake_mapping_raises(
        self, mapping: dict[str, str], error: str
    ) -> None:
        with pytest.raises(ValueError, match=error):
            PublicDataset(
                name="default",
                type="public",
                dataset=PublicDatasetType.MOONCAKE_HF,
                hf_mooncake_dataset="example/trajectories",
                mooncake_trace_to_hf_mapping=mapping,
            )


class TestHfWekaDatasetConverterRouting:
    """``--hf-weka-dataset`` is copied by build_dataset and, when set alone, auto-selects --public-dataset weka_hf."""

    def test_weka_hf_with_repo_routes_hf_weka_dataset(self) -> None:
        out = build_dataset(
            CLIConfig(
                model_names=["m"],
                public_dataset=PublicDatasetType.WEKA_HF,
                hf_weka_dataset="semianalysisai/cc-traces-weka-061526",
            )
        )
        assert out["type"] == "public"
        assert out["dataset"] == PublicDatasetType.WEKA_HF
        assert out["hf_weka_dataset"] == "semianalysisai/cc-traces-weka-061526"

    def test_hf_weka_dataset_alone_auto_selects_weka_hf(self) -> None:
        out = build_dataset(
            CLIConfig(
                model_names=["m"],
                hf_weka_dataset="semianalysisai/cc-traces-weka-061526",
            )
        )
        assert out["type"] == "public"
        assert out["dataset"] == PublicDatasetType.WEKA_HF
        assert out["hf_weka_dataset"] == "semianalysisai/cc-traces-weka-061526"


class TestHfMooncakeDatasetConverterRouting:
    """The Mooncake repository flag selects its loader and routes source settings."""

    @pytest.mark.parametrize("explicit_loader", [False, True])
    def test_repository_flag_selects_loader(self, explicit_loader: bool) -> None:
        flags = (
            {"public_dataset": PublicDatasetType.MOONCAKE_HF} if explicit_loader else {}
        )
        cli = CLIConfig(
            model_names=["m"], hf_mooncake_dataset="example/trajectories", **flags
        )
        out = build_dataset(cli)
        assert out["type"] == "public"
        assert out["dataset"] == PublicDatasetType.MOONCAKE_HF
        assert out["hf_mooncake_dataset"] == "example/trajectories"
        dataset = convert_cli_to_aiperf(cli).benchmark.get_default_dataset()
        assert dataset.dataset == PublicDatasetType.MOONCAKE_HF
        assert dataset.hf_mooncake_dataset == "example/trajectories"

    @pytest.mark.parametrize(
        "split,expected_split",
        [param(None, "test", id="default"), param("train", "train", id="override")],
    )  # fmt: skip
    def test_mooncake_source_settings_reach_loader(
        self, monkeypatch: pytest.MonkeyPatch, split: str | None, expected_split: str
    ) -> None:
        run = make_run_from_cli(
            CLIConfig(
                model_names=["m"],
                hf_mooncake_dataset="example/trajectories",
                hf_dataset_subset="custom-subset",
                hf_mooncake_split=split,
                mooncake_trace_to_hf_mapping=[
                    "messages=turns",
                    "extra.temperature=params.temperature",
                ],
                dataset_filters=["model=source/model"],
            )
        )
        dataset = run.cfg.get_default_dataset()
        assert dataset.mooncake_trace_to_hf_mapping == {
            "messages": "turns",
            "extra.temperature": "params.temperature",
        }
        assert dataset.filters == {"model": "source/model"}
        composer = PublicDatasetComposer(run=run, tokenizer=None)
        composer.prompt_generator = Mock()
        monkeypatch.setattr(
            "aiperf.dataset.generator.corpus.resolve_prompt_generator",
            Mock(return_value=composer.prompt_generator),
        )
        kwargs = composer._build_loader_kwargs(
            PublicDatasetType.MOONCAKE_HF, HFMooncakeTraceDatasetLoader
        )
        assert kwargs["hf_dataset_name"] == "example/trajectories"
        assert kwargs["hf_subset"] == "custom-subset"
        assert kwargs["hf_split"] == expected_split
        assert "hf_revision" not in kwargs
        assert kwargs["field_mapping"] == dataset.mooncake_trace_to_hf_mapping
        assert kwargs["filters"] == dataset.filters
        assert kwargs["streaming"] is True


class TestTraceDelayExclusivity:
    """All three trace-delay flags set Turn.delay differently, so at most one
    may be active. Regression for PR #1165 (lkomali): the prior validator only
    rejected the ignore+think_time pair.
    """

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"ignore_trace_delays": True, "use_think_time_only": True},
        ],
    )
    def test_file_rejects_conflicting_delay_flags(self, kwargs) -> None:
        from aiperf.config.dataset.config import FileDataset

        # The delay-exclusivity validator runs before the source (path/records)
        # validator, so a source is not needed to exercise it.
        with pytest.raises(ValueError, match="mutually exclusive"):
            FileDataset(type="file", name="m", **kwargs)
