# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``tools/rename_wheel.py``."""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.util
import io
import stat
import subprocess
import zipfile
from pathlib import Path

import orjson
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
_VERSION = "7.8.9"
_REQUIRES_PYTHON = ">=3.11,<3.14"
_EXEC_ATTR = (stat.S_IFREG | 0o755) << 16
_SCRIPT = f"aiperf-{_VERSION}.data/scripts/aiperf"


def _load_tool(name: str):
    spec = importlib.util.spec_from_file_location(
        name, _REPO_ROOT / "tools" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rename_wheel = _load_tool("rename_wheel")
wheel_validator = _load_tool("check_maturin_wheel")
# These tests are about the wheel *rename*, not about reading ELF, and the
# synthetic native member below is a stub rather than a real binary. The
# platform-tag floor gate stages every native member and shells out to
# `readelf`, so the reader is stubbed to the valid absence here — the same
# treatment `test_maturin_packaging.py` gives it, and for the same reason. A
# stub would otherwise be refused as `_ELF_MALFORMED`, which is the gate
# behaving correctly on input these tests never meant to supply.
wheel_validator._readelf_glibc_floor = lambda binary: None


@pytest.fixture
def project_root(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    sources = {
        "aiperf/__init__.py": b"from importlib.metadata import version\n"
        b"__version__ = version('aiperf')\n",
        "aiperf/planner_shim.py": b"# planner module\n",
        "aiperf/plot/plugins.yaml": b"plugins: []\n",
    }
    for relative, contents in sources.items():
        path = root / "src" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
    (root / "LICENSE").write_bytes(b"Synthetic Apache-2.0 license\n")
    (root / "ATTRIBUTIONS.md").write_bytes(b"Synthetic attributions\n")
    manifest = root / "crates/aiperf/Cargo.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        '[package]\nname = "aiperf-cli"\nversion = "7.8.9"\n',
        encoding="utf-8",
    )
    (root / "pyproject.toml").write_text(
        """\
[project]
name = "aiperf"
version = "7.8.9"
requires-python = ">=3.11,<3.14"
license = "Apache-2.0"
license-files = ["LICENSE", "ATTRIBUTIONS.md"]
dependencies = []

[project.optional-dependencies]
mlflow = []
botorch = []
dev = ["aiperf[mlflow]", "not-aiperf-helper>=1"]
optuna = ["aiperf[botorch]"]

[project.entry-points."aiperf.plugins"]
aiperf = "aiperf.plot:plugins.yaml"

[tool.maturin]
manifest-path = "crates/aiperf/Cargo.toml"
targets = [{ name = "aiperf", kind = "bin" }]
""",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "add",
            "pyproject.toml",
            "src/aiperf",
            "crates/aiperf/Cargo.toml",
            "LICENSE",
            "ATTRIBUTIONS.md",
        ],
        check=True,
    )
    return root


def _record_hash(contents: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(contents).digest()).rstrip(b"=")
    return f"sha256={digest.decode('ascii')}"


def _wheel_with_executable_script(project_root: Path) -> Path:
    wheel = project_root / f"aiperf-{_VERSION}-py3-none-manylinux_2_39_x86_64.whl"
    dist_info = f"aiperf-{_VERSION}.dist-info"
    members = {
        relative.relative_to(project_root / "src").as_posix(): relative.read_bytes()
        for relative in (project_root / "src/aiperf").rglob("*")
        if relative.is_file()
    }
    members.update(
        {
            _SCRIPT: b"\x7fELF-stub",
            f"{dist_info}/METADATA": (
                "Metadata-Version: 2.4\n"
                "Name: aiperf\n"
                f"Version: {_VERSION}\n"
                f"Requires-Python: {_REQUIRES_PYTHON}\n"
                "License-Expression: Apache-2.0\n"
                "License-File: LICENSE\n"
                "License-File: ATTRIBUTIONS.md\n"
                "Requires-Dist: aiperf[mlflow] ; extra == 'dev'\n"
                "Requires-Dist: not-aiperf-helper>=1 ; extra == 'dev'\n"
                "Requires-Dist: aiperf[botorch] ; extra == 'optuna'\n"
                "Provides-Extra: mlflow\n"
                "Provides-Extra: botorch\n"
                "Provides-Extra: dev\n"
                "Provides-Extra: optuna\n"
            ).encode(),
            f"{dist_info}/WHEEL": b"Wheel-Version: 1.0\n"
            b"Generator: maturin (1.15.0)\n"
            b"Root-Is-Purelib: false\n"
            b"Tag: py3-none-manylinux_2_39_x86_64\n",
            f"{dist_info}/entry_points.txt": (
                b"[aiperf.plugins]\naiperf=aiperf.plot:plugins.yaml\n"
            ),
            f"{dist_info}/licenses/LICENSE": (project_root / "LICENSE").read_bytes(),
            f"{dist_info}/licenses/ATTRIBUTIONS.md": (
                project_root / "ATTRIBUTIONS.md"
            ).read_bytes(),
            f"{dist_info}/sboms/aiperf-cli.cyclonedx.json": orjson.dumps(
                {
                    "bomFormat": "CycloneDX",
                    "specVersion": "1.5",
                    "version": 1,
                    "metadata": {
                        "component": {
                            "name": "aiperf-cli",
                            "version": _VERSION,
                        }
                    },
                }
            ),
        }
    )
    record_path = f"{dist_info}/RECORD"
    rows = [
        (name, _record_hash(contents), str(len(contents)))
        for name, contents in members.items()
    ]
    rows.append((record_path, "", ""))
    output = io.StringIO(newline="")
    csv.writer(output, lineterminator="\n").writerows(rows)
    members[record_path] = output.getvalue().encode()

    with zipfile.ZipFile(wheel, "w") as archive:
        for name, contents in members.items():
            info = zipfile.ZipInfo(name)
            info.external_attr = (
                _EXEC_ATTR if name == _SCRIPT else (stat.S_IFREG | 0o644) << 16
            )
            info.create_system = 3
            archive.writestr(info, contents)
    return wheel


def _rename(monkeypatch: pytest.MonkeyPatch, wheel: Path, new_name: str) -> Path:
    monkeypatch.setattr(
        "sys.argv", ["rename_wheel.py", str(wheel), "--new-name", new_name]
    )
    assert rename_wheel.main() == 0
    escaped = rename_wheel.escape_name(new_name)
    return next(wheel.parent.glob(f"{escaped}-*.whl"))


def test_rename_preserves_the_script_executable_bit(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
):
    renamed = _rename(
        monkeypatch, _wheel_with_executable_script(project_root), "aiperf-nightly"
    )
    with zipfile.ZipFile(renamed) as archive:
        script = next(
            name for name in archive.namelist() if name.endswith(".data/scripts/aiperf")
        )
        mode = archive.getinfo(script).external_attr >> 16
        assert stat.S_ISREG(mode)
        assert mode & 0o111
        init_mode = archive.getinfo("aiperf/__init__.py").external_attr >> 16
        assert not init_mode & 0o111


def test_rename_moves_data_dir_and_rebuilds_record(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
):
    renamed = _rename(
        monkeypatch, _wheel_with_executable_script(project_root), "aiperf-nightly"
    )
    with zipfile.ZipFile(renamed) as archive:
        names = archive.namelist()
        assert f"aiperf_nightly-{_VERSION}.data/scripts/aiperf" in names
        assert not any(name.startswith(f"aiperf-{_VERSION}.data/") for name in names)
        record = archive.read(f"aiperf_nightly-{_VERSION}.dist-info/RECORD").decode()
    listed = [line.split(",")[0] for line in record.splitlines() if line]
    assert sorted(listed) == sorted(names)


def test_rename_rewrites_only_self_referential_requirements(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
):
    renamed = _rename(
        monkeypatch, _wheel_with_executable_script(project_root), "aiperf-nightly"
    )
    with zipfile.ZipFile(renamed) as archive:
        metadata = archive.read(
            f"aiperf_nightly-{_VERSION}.dist-info/METADATA"
        ).decode()
    assert "Requires-Dist: aiperf-nightly[mlflow] ; extra == 'dev'" in metadata
    assert "Requires-Dist: aiperf-nightly[botorch] ; extra == 'optuna'" in metadata
    assert "Requires-Dist: not-aiperf-helper>=1 ; extra == 'dev'" in metadata
    assert "not-aiperf-nightly-helper" not in metadata


def test_nightly_rename_passes_release_wheel_validator(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
):
    renamed = _rename(
        monkeypatch, _wheel_with_executable_script(project_root), "aiperf-nightly"
    )
    assert wheel_validator.validate_wheel(renamed, project_root) == []


def test_default_suffix_does_not_stack(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
):
    wheel = _wheel_with_executable_script(project_root)
    monkeypatch.setattr("sys.argv", ["rename_wheel.py", str(wheel)])
    assert rename_wheel.main() == 0
    once = next(project_root.glob("aiperf_nightly-*.whl"))
    monkeypatch.setattr("sys.argv", ["rename_wheel.py", str(once)])
    assert rename_wheel.main() == 0
    twice = next(project_root.glob("aiperf_nightly-*.whl"))
    with zipfile.ZipFile(twice) as archive:
        names = archive.namelist()
    assert not any(
        "nightly_nightly" in name or "nightly-nightly" in name for name in names
    )
    assert f"aiperf_nightly-{_VERSION}.data/scripts/aiperf" in names


def test_rename_is_idempotent(project_root: Path, monkeypatch: pytest.MonkeyPatch):
    once = _rename(
        monkeypatch, _wheel_with_executable_script(project_root), "aiperf-nightly"
    )
    twice = _rename(monkeypatch, once, "aiperf-nightly-again")
    with zipfile.ZipFile(twice) as archive:
        assert archive.testzip() is None
        names = archive.namelist()
        script = f"aiperf_nightly_again-{_VERSION}.data/scripts/aiperf"
        assert script in names
        assert not any(name.startswith(f"aiperf-{_VERSION}.data/") for name in names)
        assert not any(
            name.startswith(f"aiperf_nightly-{_VERSION}.data/") for name in names
        )
        assert archive.getinfo(script).external_attr >> 16 & 0o111
