# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source-only checks for ``tools/check_capabilities_catalog.py``.

The tool is the only thing that compares the shipped distribution's
``--capabilities`` inventory with the reviewed fixture, so its producer
selection, its bounds, its diff and its re-bless path are pinned here without
needing a built ``aiperf``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from tools import check_capabilities_catalog as check

CATALOG = {
    "schema_version": "1",
    "endpoint": {"chat": {"metadata": {"requires_form_data": False}}},
    "transport": {"http": {"description": "http"}},
}


def catalog_bytes(document: dict | None = None) -> bytes:
    """One catalog document in the byte shape ``--capabilities`` prints."""
    return (
        json.dumps(document if document is not None else CATALOG, separators=(",", ":"))
        + "\n"
    ).encode()


def fixture(tmp_path: Path, document: dict | None = None) -> Path:
    path = tmp_path / "capabilities-full.json"
    path.write_bytes(catalog_bytes(document))
    return path


def producer(monkeypatch: pytest.MonkeyPatch, source: str) -> Path:
    """Point the tool at an interpreter running ``source`` as the producer."""
    monkeypatch.setattr(
        check, "_command", lambda binary: [sys.executable, "-c", source]
    )
    return Path(sys.executable)


def test_identical_catalog_has_no_differences() -> None:
    expected = catalog_bytes()
    assert check.differences(expected, expected) == []


def test_differences_name_added_removed_and_changed_entries() -> None:
    produced = catalog_bytes(
        {
            "schema_version": "1",
            "endpoint": {"chat": {"metadata": {"requires_form_data": True}}},
            "transport": {
                "grpc": {"description": "grpc"},
                "http": {"description": "http"},
            },
        }
    )
    lines = "\n".join(check.differences(produced, catalog_bytes()))
    assert "new in produced catalog: transport.grpc" in lines
    assert "changed: endpoint.chat.metadata.requires_form_data: False -> True" in lines
    assert "new in produced catalog: endpoint" not in lines


def test_differences_report_a_byte_only_change() -> None:
    """Same document, different bytes: name the offset instead of nothing."""
    produced = b'{"schema_version": "1"}\n'
    expected = b'{"schema_version":"1"}\n'
    lines = check.differences(produced, expected)
    assert len(lines) == 1, lines
    assert "bytes differ at offset" in lines[0]


def test_bounded_read_reports_a_missing_fixture(tmp_path: Path) -> None:
    """A missing fixture is a catalog error, not a traceback."""
    with pytest.raises(check.CatalogError, match="could not be read"):
        check._bounded_read(tmp_path / "absent.json", "capability fixture")


def test_parse_catalog_requires_schema_version() -> None:
    with pytest.raises(check.CatalogError, match="schema_version"):
        check.parse_catalog(b'{"endpoint":{}}', "test catalog")


def test_default_binary_prefers_the_aiperf_bin_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AIPERF_BIN", str(tmp_path / "custom" / "aiperf"))
    monkeypatch.setenv("CARGO_TARGET_DIR", str(tmp_path / "elsewhere"))
    assert check.default_binary() == tmp_path / "custom" / "aiperf"


def test_default_binary_follows_the_cargo_target_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A custom target must not resolve to a stale ``target/debug``."""
    monkeypatch.delenv("AIPERF_BIN", raising=False)
    monkeypatch.setenv("CARGO_TARGET_DIR", str(tmp_path / "custom-target"))
    assert check.default_binary() == (
        tmp_path / "custom-target" / "debug" / check._binary_name("aiperf")
    )


def test_default_binary_prefers_a_built_profile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("AIPERF_BIN", raising=False)
    monkeypatch.setenv("CARGO_TARGET_DIR", str(tmp_path))
    built = tmp_path / "release" / check._binary_name("aiperf")
    built.parent.mkdir(parents=True)
    built.write_bytes(b"")
    assert check.default_binary() == built


def test_binary_name_carries_the_windows_suffix() -> None:
    assert check._binary_name("aiperf", "nt") == "aiperf.exe"
    assert check._binary_name("aiperf", "posix") == "aiperf"


def test_run_catalog_rejects_a_failed_binary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binary = producer(monkeypatch, "import sys; sys.stderr.write('boom'); sys.exit(3)")
    with pytest.raises(check.CatalogError, match="exited 3: boom"):
        check.run_catalog(binary, 30.0)


def test_run_catalog_rejects_non_json(monkeypatch: pytest.MonkeyPatch) -> None:
    binary = producer(monkeypatch, "print('not json')")
    with pytest.raises(check.CatalogError, match="not JSON"):
        check.run_catalog(binary, 30.0)


def test_run_catalog_accepts_a_successful_producer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binary = producer(
        monkeypatch, f"import sys; sys.stdout.buffer.write({catalog_bytes()!r})"
    )
    assert check.run_catalog(binary, 30.0) == catalog_bytes()


def test_run_catalog_waits_for_exit_after_stdout_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EOF on stdout is not an exit; a cleaning-up producer must not be killed."""
    source = (
        "import os, sys, time\n"
        f"sys.stdout.buffer.write({catalog_bytes()!r})\n"
        "sys.stdout.flush()\n"
        "os.dup2(os.open(os.devnull, os.O_WRONLY), 1)\n"
        "time.sleep(0.3)\n"
        "sys.exit(0)\n"
    )
    binary = producer(monkeypatch, source)
    assert check.run_catalog(binary, 30.0) == catalog_bytes()


def test_run_catalog_bounds_a_runaway_producer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bound is enforced while reading, not after buffering the output."""
    monkeypatch.setattr(check, "MAX_CATALOG_BYTES", 1024)
    binary = producer(
        monkeypatch, "import sys; sys.stdout.write('x' * 100000); sys.stdout.flush()"
    )
    with pytest.raises(check.CatalogError, match="exceeds 1024 bytes"):
        check.run_catalog(binary, 30.0)


def test_run_catalog_bounds_a_runaway_stderr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing producer's stderr is drained, and only its prefix is kept."""
    monkeypatch.setattr(check, "MAX_ERROR_BYTES", 256)
    binary = producer(
        monkeypatch,
        "import sys; sys.stderr.write('e' * 200000); sys.stderr.flush(); sys.exit(4)",
    )
    with pytest.raises(check.CatalogError) as raised:
        check.run_catalog(binary, 30.0)
    message = str(raised.value)
    assert "exited 4" in message
    assert len(message) < 1000, message


def test_run_catalog_enforces_the_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    binary = producer(monkeypatch, "import time; time.sleep(30)")
    with pytest.raises(check.CatalogError, match="timed out after 0.2s"):
        check.run_catalog(binary, 0.2)


def test_run_catalog_reports_a_missing_binary(tmp_path: Path) -> None:
    with pytest.raises(check.CatalogError, match="binary not found"):
        check.run_catalog(tmp_path / "absent", 5.0)


def test_main_passes_a_matching_catalog(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    expected = fixture(tmp_path)
    monkeypatch.setattr(check, "run_catalog", lambda binary, timeout: catalog_bytes())
    status = check.main(
        ["--binary", str(tmp_path / "aiperf"), "--expected", str(expected)]
    )
    assert status == 0
    assert "bytes match" in capsys.readouterr().out


def test_main_reports_a_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    expected = fixture(tmp_path)
    truncated = {"schema_version": "1", "endpoint": {}, "transport": {}}
    monkeypatch.setattr(
        check, "run_catalog", lambda binary, timeout: catalog_bytes(truncated)
    )
    status = check.main(
        ["--binary", str(tmp_path / "aiperf"), "--expected", str(expected)]
    )
    captured = capsys.readouterr()
    assert status == 1
    assert "differs" in captured.err
    assert "missing in produced catalog: endpoint.chat" in captured.err
    assert "--write" in captured.err


def test_main_reports_a_byte_only_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A byte-only difference must not be reported as a registration change."""
    expected = fixture(tmp_path)
    spaced = (json.dumps(CATALOG, indent=1) + "\n").encode()
    monkeypatch.setattr(check, "run_catalog", lambda binary, timeout: spaced)
    status = check.main(
        ["--binary", str(tmp_path / "aiperf"), "--expected", str(expected)]
    )
    captured = capsys.readouterr()
    assert status == 1
    assert "bytes differ at offset" in captured.err
    assert "without a structural difference" in captured.err
    assert "A capability registration changed" not in captured.err


def test_main_write_reblesses_the_fixture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    expected = tmp_path / "nested" / "capabilities-full.json"
    monkeypatch.setattr(check, "run_catalog", lambda binary, timeout: catalog_bytes())
    status = check.main(
        ["--binary", str(tmp_path / "aiperf"), "--expected", str(expected), "--write"]
    )
    assert status == 0
    assert json.loads(expected.read_bytes()) == CATALOG


def test_bounded_read_refuses_an_oversized_fixture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "big.json"
    path.write_bytes(b"x" * 32)
    monkeypatch.setattr(check, "MAX_CATALOG_BYTES", 8)
    with pytest.raises(check.CatalogError, match="exceeds"):
        check._bounded_read(path, "capability fixture")


def test_committed_fixture_is_a_capability_catalog() -> None:
    document = json.loads(check.FIXTURE.read_bytes())
    assert isinstance(document["schema_version"], str) and document["schema_version"]
    assert document["endpoint"], "the reviewed catalog names no endpoint"
