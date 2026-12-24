# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for lazy CLI startup imports and deferred root help discovery."""

import copy
import io
import subprocess
import sys

import cyclopts
import pytest
from cyclopts import App, UnknownCommandError
from rich.console import Console

try:
    from cyclopts.docs.base import iterate_commands
except ImportError:
    from cyclopts.docs.base import BaseDocGenerator

    iterate_commands = BaseDocGenerator.iterate_commands

from aiperf.cli import _LazyHelpApp, app


def test_import_cli_defers_plugin_discovery() -> None:
    """Importing aiperf.cli must not eagerly import aiperf.plugin.plugins."""
    code = (
        "import sys, aiperf.cli\n"
        "assert 'aiperf.plugin.plugins' not in sys.modules\n"
        "help_text = aiperf.cli.app.help\n"
        "assert 'Installed Plugin Packages:' in help_text\n"
        "assert 'aiperf.plugin.plugins' in sys.modules\n"
        "assert aiperf.cli.app.help is help_text\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_cli_version_skips_plugin_discovery() -> None:
    """Invoking --version prints the package version without plugin discovery."""
    code = (
        "import io, sys\n"
        "from rich.console import Console\n"
        "import aiperf, aiperf.cli\n"
        "buf = io.StringIO()\n"
        "aiperf.cli.app(['--version'], console=Console(file=buf), exit_on_error=False, result_action='return_value')\n"
        "assert buf.getvalue().strip() == aiperf.__version__, repr(buf.getvalue())\n"
        "assert 'aiperf.plugin.plugins' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_cli_root_help_renders_plugins_and_subcommand_help_skips_plugins() -> None:
    """Root --help includes plugins while lightweight subcommand --help skips them."""
    sub_code = (
        "import io, sys\n"
        "import cyclopts\n"
        "from rich.console import Console\n"
        "import aiperf.cli\n"
        "buf = io.StringIO()\n"
        "aiperf.cli.app(['validate', '--help'], console=Console(file=buf), exit_on_error=False, result_action='return_value')\n"
        "assert 'validate' in buf.getvalue().lower()\n"
        "assert aiperf.cli.app._help is None\n"
        "assert aiperf.cli.app._help_factory is not None\n"
        "from packaging.version import Version\n"
        "if Version(cyclopts.__version__) >= Version('4.10'):\n"
        "    assert 'aiperf.plugin.plugins' not in sys.modules\n"
    )
    sub_proc = subprocess.run(
        [sys.executable, "-c", sub_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert sub_proc.returncode == 0, sub_proc.stderr

    root_code = (
        "import io\n"
        "from rich.console import Console\n"
        "import aiperf.cli\n"
        "buf = io.StringIO()\n"
        "aiperf.cli.app(['--help'], console=Console(file=buf), exit_on_error=False, result_action='return_value')\n"
        "assert 'Installed Plugin Packages:' in buf.getvalue()\n"
    )
    root_proc = subprocess.run(
        [sys.executable, "-c", root_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert root_proc.returncode == 0, root_proc.stderr


def test_root_app_help_assignment_clears_lazy_factory_without_discovery() -> None:
    """Assigning app.help = 'custom' then None on exported root app never loads plugins."""
    code = (
        "import sys, aiperf.cli\n"
        "aiperf.cli.app.help = 'custom help'\n"
        "assert aiperf.cli.app.help == 'custom help'\n"
        "aiperf.cli.app.help = None\n"
        "assert aiperf.cli.app.help == ''\n"
        "assert 'aiperf.plugin.plugins' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_lazy_help_app_meta_and_config_base_remain_intact() -> None:
    """_LazyHelpApp leaves _meta unset so app.meta and cyclopts.config work normally."""
    assert app._meta is None
    assert isinstance(app, App)
    assert isinstance(App(), type(app))
    assert _LazyHelpApp.__repr__ is App.__repr__
    assert "_commands=" not in repr(app)

    root = _LazyHelpApp(name="test-root")
    root._help_factory = lambda: "lazy"
    sub = App(name="sub", config=cyclopts.config.Dict({"sub": {"value": 42}}))

    @sub.default
    def _run(value: int = 0) -> int:
        return value

    root.command(sub)
    assert root._meta is None
    assert root(["sub"], result_action="return_value") == 42
    assert "sub" in root.meta
    assert root.meta._meta_parent is root


def test_lazy_help_app_copy_and_deepcopy_preserve_factory() -> None:
    """Shallow and deep copies of _LazyHelpApp preserve the deferred help factory."""
    root = _LazyHelpApp(name="copy-root")
    root._help_factory = lambda: "deferred banner"

    shallow = copy.copy(root)
    deep = copy.deepcopy(root)

    assert root._help is None
    assert shallow.help == "deferred banner"
    assert deep.help == "deferred banner"
    assert root._help is None


def test_root_app_preserves_command_discovery_and_typo_suggestions() -> None:
    """Root app keeps full command discovery and UnknownCommandError typo suggestions."""
    discovered = {name for name, _ in iterate_commands(app)}
    assert {"profile", "validate", "plot", "plugins", "kube"} <= discovered

    buf = io.StringIO()
    with pytest.raises(UnknownCommandError) as exc_info:
        app(
            ["profil"],
            console=Console(file=buf),
            error_console=Console(file=buf),
            exit_on_error=False,
        )
    err_text = f"{exc_info.value}\n{buf.getvalue()}"
    assert 'Did you mean "profile"?' in err_text


def test_install_completion_subcommand_keeps_its_own_help() -> None:
    """Sub-apps registered on root app must not inherit root plugin help."""
    install_app = app["--install-completion"]
    assert "Install shell completion" in install_app.help
    assert "Installed Plugin Packages:" not in install_app.help


def test_apply_scenario_defaults_skips_scenario_import_when_unset() -> None:
    """_apply_scenario_defaults must not import aiperf.common.scenario without --scenario."""
    code = (
        "import sys\n"
        "from aiperf.config.flags.cli_config import CLIConfig\n"
        "from aiperf.config.flags.converter import _apply_scenario_defaults\n"
        "cli = CLIConfig(model_names=['test-model'])\n"
        "assert cli.model_names == ['test-model']\n"
        "result = _apply_scenario_defaults(cli)\n"
        "assert result is cli\n"
        "assert 'aiperf.common.scenario' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
