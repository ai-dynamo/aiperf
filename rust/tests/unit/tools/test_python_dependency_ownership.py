# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep Python GPU tooling and test-only dependencies out of the default graph."""

import subprocess
import sys
import tomllib

from packaging.requirements import Requirement

from tools.repo_layout import NATIVE_ROOT, REPO_ROOT

_ROOT = NATIVE_ROOT


def _manifest() -> dict:
    return tomllib.loads((_ROOT / "pyproject.toml").read_text())


def test_shared_gpu_default_import_does_not_load_plot_or_retired_package() -> None:
    """The shared default must not acquire an upward dependency on plotting."""
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import importlib.util, sys; sys.path.insert(0, sys.argv[1]); "
            "from aiperf.common.constants import UNKNOWN_GPU_TELEMETRY_PLATFORM; "
            "assert UNKNOWN_GPU_TELEMETRY_PLATFORM == 'unknown'; "
            "assert importlib.util.find_spec('aiperf.gpu_telemetry') is None; "
            "assert not any(name.startswith('aiperf.plot') for name in sys.modules); "
            "assert 'pynvml' not in sys.modules",
            str(_ROOT / "src"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_gpu_and_process_tooling_dependencies_have_explicit_owners() -> None:
    project = _manifest()["project"]
    core = {Requirement(value).name for value in project["dependencies"]}
    extras = project["optional-dependencies"]
    assert core.isdisjoint({"psutil", "filelock", "nvidia-ml-py", "tqdm"})
    assert "psutil~=7.0.0" in extras["test"]
    assert "filelock~=4.2.1" in extras["test"]
    assert extras["gpu-debug"] == ["nvidia-ml-py"]
    dev_self = next(
        Requirement(value)
        for value in extras["dev"]
        if Requirement(value).name == "aiperf"
    )
    assert "test" in dev_self.extras
    assert "gpu-debug" not in dev_self.extras
    # The native ASR decoder loads the bundled libsndfile shared library.
    assert "soundfile==0.13.1" in project["dependencies"]


def test_retained_dependency_floors_match_manifest_and_lock() -> None:
    project = _manifest()["project"]
    extras = project["optional-dependencies"]
    packages = tomllib.loads((_ROOT / "uv.lock").read_text())["package"]
    locked_project = next(
        package for package in packages if package["name"] == "aiperf"
    )
    requirements = locked_project["metadata"]["requires-dist"]
    expected = {
        "aiohttp": ("test", ">=3.14.4,<4"),
        "filelock": ("test", "~=4.2.1"),
        "mlflow": ("mlflow", ">=3.17.2,<4.0.0"),
    }

    for name, (extra, specifier) in expected.items():
        requirement = next(
            Requirement(value)
            for value in extras[extra]
            if Requirement(value).name == name
        )
        assert requirement.specifier == Requirement(f"{name}{specifier}").specifier
        locked = next(
            item
            for item in requirements
            if item["name"] == name and item["marker"] == f"extra == '{extra}'"
        )
        assert locked["specifier"] == specifier

    prohibited = {"pillow", "gitpython"}
    declared = [
        Requirement(value).name.lower()
        for group in [project["dependencies"], *extras.values()]
        for value in group
    ]
    assert prohibited.isdisjoint(declared)
    assert prohibited.isdisjoint(item["name"] for item in requirements)


def test_uvloop_keeps_intentional_minimum_and_windows_policy() -> None:
    requirement = next(
        Requirement(value)
        for value in _manifest()["project"]["dependencies"]
        if Requirement(value).name == "uvloop"
    )
    assert str(requirement.specifier) == ">=0.22.1"
    assert requirement.marker is not None
    assert requirement.marker.evaluate({"platform_system": "Linux"})
    assert requirement.marker.evaluate({"platform_system": "Darwin"})
    assert not requirement.marker.evaluate({"platform_system": "Windows"})


def test_lock_preserves_transitive_installs_and_all_extras_attributions() -> None:
    packages = tomllib.loads((_ROOT / "uv.lock").read_text())["package"]
    by_name = {package["name"]: package for package in packages}
    project = by_name["aiperf"]
    core = {dependency["name"] for dependency in project["dependencies"]}
    assert core.isdisjoint({"psutil", "filelock", "nvidia-ml-py", "tqdm"})
    assert {dep["name"] for dep in project["optional-dependencies"]["gpu-debug"]} == {
        "nvidia-ml-py"
    }
    for extra in ("test", "dev"):
        assert {"psutil", "filelock"} <= {
            dep["name"] for dep in project["optional-dependencies"][extra]
        }
    assert "tqdm" in {dep["name"] for dep in by_name["optuna"]["dependencies"]}
    uvicorn_standard = by_name["uvicorn"]["optional-dependencies"]["standard"]
    uvloop = next(dep for dep in uvicorn_standard if dep["name"] == "uvloop")
    marker = Requirement(f"uvloop; {uvloop['marker']}").marker
    assert marker is not None
    assert not marker.evaluate({"sys_platform": "win32"})
    assert not marker.evaluate({"platform_python_implementation": "PyPy"})
    assert not marker.evaluate({"sys_platform": "cygwin"})
    # All four packages remain in the all-extras graph; do not delete licenses.
    # The attribution documents stay at the repository root.
    attributions = (REPO_ROOT / "ATTRIBUTIONS-Python.md").read_text()
    for name in ("psutil", "nvidia-ml-py", "tqdm", "uvloop"):
        assert f"## {name} ({by_name[name]['version']})" in attributions
    requirements = project["metadata"]["requires-dist"]
    for name, extra in (
        ("psutil", "test"),
        ("filelock", "test"),
        ("nvidia-ml-py", "gpu-debug"),
    ):
        entry = next(item for item in requirements if item["name"] == name)
        assert entry["marker"] == f"extra == '{extra}'"
    assert not any(item["name"] == "tqdm" for item in requirements)
