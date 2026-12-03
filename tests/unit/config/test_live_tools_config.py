# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``--live-tools-*`` routing onto ``FileDataset.live_tools`` and its validation."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from aiperf.config import BenchmarkConfig
from aiperf.config.dataset.live_tools import LiveToolsConfig, live_tools_config
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.config.flags.converter import convert_cli_to_aiperf
from aiperf.plugin.enums import PluginType
from aiperf.workers.tool_executor import RecordedDelayExecutor
from tests.harness import mock_plugin


@pytest.fixture(autouse=True)
def _dynamo_sandbox_executor():
    """The dynamo_sandbox tool executor comes from the dynamo-sandbox
    package; a stand-in registers the name here."""
    with mock_plugin(PluginType.TOOL_EXECUTOR, "dynamo_sandbox", RecordedDelayExecutor):
        yield


def _cli(**kwargs: Any) -> CLIConfig:
    return CLIConfig(
        model_names=["mock-model"],
        url="http://localhost:8000",
        request_count=1,
        **kwargs,
    )


@pytest.fixture
def v2_file(tmp_path: Path) -> Path:
    path = tmp_path / "v2.jsonl"
    path.write_text('{"conversation_id": "a", "conversation_idx": 0, "messages": []}\n')
    return path


def _file_cli(path: Path, **kwargs: Any) -> CLIConfig:
    return _cli(input_file=str(path), custom_dataset_type="agentperf", **kwargs)


def _benchmark(dataset: dict[str, Any]) -> BenchmarkConfig:
    return BenchmarkConfig(
        models=["test-model"],
        endpoint={"urls": ["http://localhost:8000/v1/chat/completions"]},
        datasets=[{"name": "profiling", **dataset}],
        phases=[
            {
                "name": "profiling",
                "type": "concurrency",
                "concurrency": 1,
                "requests": 5,
            }
        ],
    )


def test_live_tools_flags_route_onto_the_file_dataset(v2_file: Path) -> None:
    cli = _file_cli(
        v2_file,
        live_tools_driver="runc",
        live_tools_driver_options='{"state_dir": "/local/dsbx"}',
        live_tools_image="dir:/stage/rootfs/{repo}",
        live_tools_suspend="pause",
        live_tools_timeout=30.0,
    )

    live = live_tools_config(convert_cli_to_aiperf(cli).benchmark.get_default_dataset())

    assert live == LiveToolsConfig(
        driver="runc",
        driver_options={"state_dir": "/local/dsbx"},
        image="dir:/stage/rootfs/{repo}",
        suspend="pause",
        timeout=30.0,
    )


def test_live_tools_repos_routes_onto_the_file_dataset(v2_file: Path) -> None:
    cli = _file_cli(
        v2_file,
        live_tools_driver="runc",
        live_tools_image="dir:/stage/rootfs/{repo}",
        live_tools_repos="/stage/repos.json",
    )

    live = live_tools_config(convert_cli_to_aiperf(cli).benchmark.get_default_dataset())

    assert live is not None and live.repos == "/stage/repos.json"


def test_live_tools_network_routes_onto_the_file_dataset(v2_file: Path) -> None:
    cli = _file_cli(
        v2_file,
        live_tools_driver="docker-agent",
        live_tools_image="dsbx/{repo_lower}:v1",
        live_tools_network="none",
    )

    live = live_tools_config(convert_cli_to_aiperf(cli).benchmark.get_default_dataset())

    assert live is not None and live.network == "none"


def test_live_tools_off_without_flags(v2_file: Path) -> None:
    dataset = convert_cli_to_aiperf(_file_cli(v2_file)).benchmark.get_default_dataset()

    assert live_tools_config(dataset) is None


def test_live_tools_flags_on_a_synthetic_dataset_raise() -> None:
    with pytest.raises(ValueError, match="file dataset"):
        convert_cli_to_aiperf(_cli(live_tools_driver="noop", live_tools_image="img"))


def test_live_tools_driver_options_must_be_a_json_object(v2_file: Path) -> None:
    with pytest.raises(ValueError, match="JSON"):
        convert_cli_to_aiperf(
            _file_cli(
                v2_file,
                live_tools_driver="noop",
                live_tools_image="img",
                live_tools_driver_options="[1, 2]",
            )
        )


def test_live_tools_need_the_agentperf_format() -> None:
    with pytest.raises(ValidationError, match="agentperf"):
        _benchmark(
            {
                "type": "file",
                "path": "trace.jsonl",
                "format": "mooncake_trace",
                "live_tools": {"driver": "noop", "image": "img"},
            }
        )


def test_live_tools_image_with_an_unknown_placeholder_raises() -> None:
    with pytest.raises(ValidationError, match="only"):
        LiveToolsConfig(driver="noop", image="dir:/stage/{task}")


def test_live_tools_shape_routes_onto_the_file_dataset(v2_file: Path) -> None:
    cli = _file_cli(
        v2_file,
        live_tools_driver="noop",
        live_tools_image="img",
        live_tools_cpus=2,
        live_tools_memory_gib=8,
    )

    live = live_tools_config(convert_cli_to_aiperf(cli).benchmark.get_default_dataset())

    assert live is not None and (live.cpus, live.memory_gib) == (2, 8)


def test_live_tools_executor_alone_turns_the_mode_on(v2_file: Path) -> None:
    cli = _file_cli(v2_file, live_tools_executor="recorded_delay")

    live = live_tools_config(convert_cli_to_aiperf(cli).benchmark.get_default_dataset())

    assert (
        live is not None and live.executor == "recorded_delay" and live.driver is None
    )


def test_live_tools_with_an_executor_not_installed_fail_clearly(v2_file: Path) -> None:
    cli = _file_cli(v2_file, live_tools_executor="not_installed")

    with pytest.raises(
        ValueError, match="no tool_executor plugin named 'not_installed'"
    ):
        convert_cli_to_aiperf(cli)
