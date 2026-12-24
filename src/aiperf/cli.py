# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CLI entry point for the AIPerf system."""

from collections.abc import Callable

from attrs import define, field
from cyclopts import App

from aiperf.common.event_loop import configure_event_loop_policy_for_platform

# Must run before any subcommand's asyncio.run()/uvloop.run() call ever
# constructs an event loop -- setting the policy later has no effect on a
# loop that already exists. This is the single top-level entrypoint for the
# `aiperf` console script (see pyproject.toml [project.scripts]) and
# `python -m aiperf`, so every subcommand routed through `app` below
# (including nested calls like `aiperf profile`'s preflight/multi-run/
# single-run paths) is covered by this one call. See
# aiperf.common.event_loop for the full rationale and the other process
# entrypoints (aiperf.sweep_controller.main,
# aiperf.orchestrator.subprocess_runner) that must call it independently
# because they are launched via `python -m`, never through this module.
configure_event_loop_policy_for_platform()


def _get_help_text() -> str:
    """Generate help text with installed plugin information."""
    # Get aiperf version for the title
    from aiperf import __version__ as aiperf_version
    from aiperf.plugin import plugins

    packages = plugins.list_packages()
    plugin_list = []
    for pkg in packages:
        meta = plugins.get_package_metadata(pkg)
        plugin_list.append(f"{pkg} (v{meta.version})")

    plugins_str = ", ".join(plugin_list) if plugin_list else "none"
    return f"NVIDIA AIPerf v{aiperf_version} - AI Performance Benchmarking Tool\n\nInstalled Plugin Packages: {plugins_str}"


class _AppCompatMeta(type):
    """Treat plain cyclopts.App sub-apps as compatible with _LazyHelpApp.

    Cyclopts filters subcommands via ``isinstance(subapp, type(parent_app))`` in
    ``UnknownCommandError``, ``iterate_commands()``, and ``should_skip_command()``.
    Sub-apps in ``aiperf.cli_commands.*`` are plain ``cyclopts.App`` instances,
    so delegating ``__instancecheck__`` to ``App`` preserves typo suggestions,
    command traversal, and doc generation while keeping ``app._meta`` unset.
    """

    def __instancecheck__(cls, instance: object) -> bool:
        return isinstance(instance, App)


@define(repr=False)
class _LazyHelpApp(App, metaclass=_AppCompatMeta):
    """Root App subclass that defers computing help text until first accessed."""

    _help_factory: Callable[[], str] | None = field(
        default=None, init=False, repr=False
    )

    @property
    def help(self) -> str:
        if self._help is None and (factory := self._help_factory) is not None:
            self._help = factory()
            self._help_factory = None
        return super().help

    @help.setter
    def help(self, value: str | None) -> None:
        self._help = value
        self._help_factory = None


app = _LazyHelpApp(name="aiperf")
app._help_factory = _get_help_text

# Register --install-completion flag to install completion for the current shell
app.register_install_completion_command()


# Register all CLI commands (lazily loaded at invocation time)
# NOTE: The order here determines the order they will appear in docs/cli-options.md
app.command("aiperf.cli_commands.analyze:app", name="analyze")
app.command("aiperf.cli_commands.analyze_trace:app", name="analyze-trace")
app.command("aiperf.cli_commands.chat:app", name="chat")
app.command("aiperf.cli_commands.config:app", name="config")
app.command("aiperf.cli_commands.kube:app", name="kube")
app.command("aiperf.cli_commands.profile:app", name="profile")
app.command("aiperf.cli_commands.plot:app", name="plot")
app.command("aiperf.cli_commands.plugins:app", name="plugins")
app.command("aiperf.cli_commands.proxy:app", name="proxy")
app.command("aiperf.cli_commands.service:app", name="service")
app.command("aiperf.cli_commands.speed_bench_report:app", name="speed-bench-report")
app.command("aiperf.cli_commands.synthesize:app", name="synthesize")
app.command("aiperf.cli_commands.validate:app", name="validate")
