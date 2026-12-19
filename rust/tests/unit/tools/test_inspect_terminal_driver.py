# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the actual framed Inspect smoke wrapper without container effects."""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("trailing_record", ["", "invalid-json\n"])
def test_inspect_driver_retains_large_logs_without_independent_timeout(
    tmp_path: Path,
    trailing_record: str,
) -> None:
    path = (
        ROOT / "crates/aiperf/tests/fixtures/inspect_terminal_v1/environment/driver.py"
    )
    spec = importlib.util.spec_from_file_location("inspect_terminal_fixture", path)
    assert spec is not None and spec.loader is not None
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    (tmp_path / "work").mkdir()
    retained = b"opaque-inspect-log-bytes\0" * 50_000
    calls: list[list[str]] = []
    messages: list[dict] = []

    def run(argv: list[str], **kwargs: object) -> None:
        calls.append(argv)
        assert "timeout" not in kwargs
        assert kwargs["check"] is True
        output = kwargs["stdout"]
        assert isinstance(output, io.TextIOBase)
        output.write(
            json.dumps(
                {
                    "event": "done",
                    "logs": [{"status": "success"}],
                    "fixture_padding": "x" * 1_100_000,
                }
            )
            + "\n"
            + trailing_record
        )
        logs = tmp_path / "work/inspect-logs"
        logs.mkdir()
        (logs / "fixture.eval").write_bytes(retained)
        (tmp_path / "work/inspect-answer.txt").write_text("proof")

    driver.Path = lambda value: tmp_path / str(value).lstrip("/")
    driver.os = SimpleNamespace(
        environ={"OPENAI_BASE_URL": "http://keyless.example/v1"}
    )
    driver.subprocess = SimpleNamespace(run=run, DEVNULL=-3)
    frames = [
        {
            "trial_id": "fixture",
            "span": "span",
            "operation": operation,
            "message": {"type": kind},
        }
        for operation, kind in [
            ("hello", "hello"),
            ("terminal", "request_trial_terminal"),
        ]
    ]
    driver.sys = SimpleNamespace(
        stdin=io.StringIO("".join(json.dumps(frame) + "\n" for frame in frames))
    )
    driver.emit = lambda _trial_id, _span, _operation, _sequence, message: (
        messages.append(message)
    )
    if trailing_record:
        with pytest.raises(json.JSONDecodeError):
            driver.main()
        assert not (tmp_path / "work/inspect-log.eval").exists()
        return
    driver.main()
    assert len(calls) == 1
    assert [message["type"] for message in messages] == [
        "ready",
        "trial_terminal_candidate",
    ]
    assert len(retained) > 1_000_000
    assert (tmp_path / "work/inspect-log.eval").read_bytes() == retained


@pytest.mark.parametrize("fails", [False, True])
def test_external_inspect_inherits_stderr_without_polluting_launch_json(
    tmp_path: Path,
    fails: bool,
) -> None:
    path = (
        ROOT
        / "crates/aiperf/tests/fixtures/harbor_external/inspect-terminal"
        / "environment/run_inspect.py"
    )
    spec = importlib.util.spec_from_file_location("external_inspect_fixture", path)
    assert spec is not None and spec.loader is not None
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    (tmp_path / "work").mkdir()
    (tmp_path / "testbed").mkdir()
    calls: list[list[str]] = []

    def run(argv: list[str], **kwargs: object) -> None:
        calls.append(argv)
        # Inherit the wrapper's stderr into AIPerf's bounded/redacted command
        # capture, never DEVNULL or the raw declared JSONL artifact.
        assert kwargs["stderr"] is None
        assert kwargs["check"] is True
        assert kwargs["timeout"] == 60
        assert kwargs["cwd"] == "/environment"
        output = kwargs["stdout"]
        assert isinstance(output, io.TextIOBase)
        if fails:
            raise subprocess.CalledProcessError(1, argv)
        output.write(
            json.dumps({"event": "done", "logs": [{"status": "success"}]}) + "\n"
        )
        logs = tmp_path / "work/inspect-logs"
        logs.mkdir()
        (logs / "fixture.eval").write_bytes(b"inspect-log")
        (tmp_path / "testbed/inspect-answer.txt").write_text("INSPECT_PROOF_OK")

    driver.Path = lambda value: tmp_path / str(value).lstrip("/")
    driver.os = SimpleNamespace(
        environ={"OPENAI_BASE_URL": "http://keyless.example/v1"}
    )
    driver.subprocess = SimpleNamespace(run=run)
    if fails:
        with pytest.raises(subprocess.CalledProcessError) as raised:
            driver.main()
        assert raised.value.returncode == 1
        assert (tmp_path / "work/inspect-launch.jsonl").read_bytes() == b""
        assert not (tmp_path / "work/inspect-log.eval").exists()
        assert not (tmp_path / "testbed/inspect-answer.txt").exists()
    else:
        driver.main()
        launch = (tmp_path / "work/inspect-launch.jsonl").read_text()
        assert json.loads(launch)["event"] == "done"
        assert (tmp_path / "work/inspect-log.eval").read_bytes() == b"inspect-log"
    assert len(calls) == 1
