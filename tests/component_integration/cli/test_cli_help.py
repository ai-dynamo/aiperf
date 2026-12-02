# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from aiperf import __version__ as aiperf_version
from tests.harness.utils import AIPerfCLI


@pytest.fixture
def disabled_parameters() -> list[str]:
    """Parameters that should NOT appear in help."""
    return [
        "--service-config.zmq-tcp.event-bus-proxy-config.frontend-port",
        "--service-config.zmq-tcp.event-bus-proxy-config.backend-port",
        "--service-config.zmq-tcp.event-bus-proxy-config.control-port",
        "--service-config.zmq-tcp.event-bus-proxy-config.capture-port",
        "--service-config.zmq-tcp.dataset-manager-proxy-config.frontend-port",
        "--service-config.zmq-tcp.dataset-manager-proxy-config.backend-port",
        "--service-config.zmq-tcp.dataset-manager-proxy-config.control-port",
        "--service-config.zmq-tcp.dataset-manager-proxy-config.capture-port",
        "--service-config.zmq-tcp.raw-inference-proxy-config.frontend-port",
        "--service-config.zmq-tcp.raw-inference-proxy-config.backend-port",
        "--service-config.zmq-tcp.raw-inference-proxy-config.control-port",
        "--service-config.zmq-tcp.raw-inference-proxy-config.capture-port",
    ]


class TestCLIHelp:
    def test_profile_readiness_help_describes_models_fallback(
        self, cli: AIPerfCLI
    ) -> None:
        result = cli.run_sync("aiperf profile --help")
        help_text = " ".join(result.stdout.replace("│", " ").split())
        assert "404" in help_text
        assert "2xx" in help_text
        assert "liveness only" in help_text
        assert "catalog-or-liveness check" in help_text

    def test_profile_help_does_not_show_parameters(self, cli: AIPerfCLI):
        """Ensure help text for profile command does not show miscellaneous un-grouped parameters."""
        result = cli.run_sync("aiperf profile -h", assert_success=False)
        assert "─ Parameters ─" not in result.stdout

    def test_no_args_does_not_crash(self, cli: AIPerfCLI):
        """Ensure CLI does not crash when no arguments are provided."""
        result = cli.run_sync("aiperf", assert_success=False)
        assert "Usage: aiperf COMMAND" in result.stdout
        assert "─ Commands ─" in result.stdout


class TestCLIVersion:
    def test_version_flag(self, cli: AIPerfCLI):
        """Test that --version returns the correct package version."""
        result = cli.run_sync("aiperf --version", assert_success=False)
        assert result.exit_code == 0

        actual_version = result.stdout.strip()
        assert actual_version == aiperf_version
