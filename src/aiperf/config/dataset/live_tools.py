# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live-tool mode: a ``tool_executor`` plugin owns the gap between a recorded
session's turns, for example running the session's recorded tool calls in a
sandbox instead of waiting out each turn's recorded delay.

The ``agentperf`` and ``dag_jsonl`` file loaders provide the recorded calls
(the flat and the DAG AgentPerf v2 sets). Every consumer
(the loader, the worker, the dataset cache key) resolves the setting through
``live_tools_config`` from the serialized dataset config, so Kubernetes pods,
which never run the CLI resolver chain, see the same value.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import ConfigDict, Field, field_validator

from aiperf.config.base import BaseConfig

LIVE_TOOLS_FORMATS = ("agentperf", "dag_jsonl")


class LiveToolsConfig(BaseConfig):
    """Which tool executor owns the gaps between turns, and how its sandboxes
    run the recorded tool calls."""

    model_config = ConfigDict(extra="forbid")

    executor: Annotated[
        str,
        Field(
            default="dynamo_sandbox",
            description="The tool_executor plugin that owns the gaps between a "
            "session's turns: dynamo_sandbox (registered by the dynamo-sandbox "
            "package) runs the recorded tool calls in sandboxes; recorded_delay "
            "waits each turn's recorded delay in the worker.",
        ),
    ]
    driver: Annotated[
        str | None,
        Field(
            default=None,
            description="dynamo.sandbox driver that runs the calls: a built-in name "
            "(runc, gvisor, docker, noop) or module:Class. Each worker runs its own "
            "sandbox service in process; runc and gvisor need AIPerf to run under "
            "rootlesskit.",
        ),
    ]
    driver_options: Annotated[
        dict[str, Any],
        Field(
            default_factory=dict,
            description="Options passed to the driver. A ``state_dir`` gets one "
            "subdirectory per worker, because a starting driver removes sandboxes "
            "in its state directory that it does not hold.",
        ),
    ]
    image: Annotated[
        str | None,
        Field(
            default=None,
            description="Image template of a session's sandbox, for example "
            "``dir:/stage/rootfs/{repo}``: ``{repo}`` and ``{repo_lower}`` are the "
            "repository named by the session's working directory "
            "(/home/user/<repo> in the system prompt), ``{id}`` the conversation ID. "
            "A session the template cannot name an image for waits its recorded "
            "delays instead.",
        ),
    ]
    suspend: Annotated[
        Literal["none", "pause", "release"],
        Field(
            default="none",
            description="Suspend the session's sandbox after each tool phase, while "
            "the model works: pause keeps its memory, release frees it.",
        ),
    ]
    network: Annotated[
        Literal["all", "none"],
        Field(
            default="all",
            description="Network of the sessions' sandboxes: all, or none.",
        ),
    ]
    cpus: Annotated[
        float,
        Field(
            default=1.0,
            gt=0,
            le=1024,
            description="CPUs of each session's sandbox (the runtime's CPU quota; "
            "pinned CPUs when its driver pins).",
        ),
    ]
    memory_gib: Annotated[
        float,
        Field(
            default=2.0,
            gt=0,
            le=4096,
            description="Memory of each session's sandbox in GiB, as the runtime "
            "is told it; rootless runc and gVisor do not enforce it.",
        ),
    ]
    repos: Annotated[
        str | None,
        Field(
            default=None,
            description="JSON file mapping a conversation ID to the ``{repo}`` of its "
            "image when its working directory names no /home/user/<repo>.",
        ),
    ]
    timeout: Annotated[
        float,
        Field(
            default=120.0,
            gt=0,
            le=86400,
            description="Timeout of one tool call in seconds. A bash call's own "
            "recorded timeout wins, up to 600 s.",
        ),
    ]

    @field_validator("image")
    @classmethod
    def _image_placeholders_are_known(cls, image: str | None) -> str | None:
        if image is None:
            return None
        try:
            image.format(repo="r", repo_lower="r", id="i")
        except (KeyError, IndexError, ValueError) as e:
            raise ValueError(
                f"image template {image!r}: only {{repo}}, {{repo_lower}} and {{id}} "
                f"are filled in ({e!r})"
            ) from e
        return image


def live_tools_config(dataset: object) -> LiveToolsConfig | None:
    """The dataset's live-tool settings, or None when the mode is off."""
    return getattr(dataset, "live_tools", None)
