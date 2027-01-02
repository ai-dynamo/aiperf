# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resolve the argv prefix that invokes the ``aiperf`` CLI from a test.

Prefer the provisioned venv binary over ``uv run aiperf``.

CI provisions the Kubernetes lanes with ``make ci-install-wheel``, which syncs
the locked dependencies with ``--no-install-project`` and then installs the
wheel exported from the Dockerfile ``wheel-artifact`` stage (``Makefile``
``ci-install-wheel``). The project is deliberately *not* installed as a local
package, so a bare ``uv run aiperf`` re-syncs it and rebuilds in place through
maturin's ``build_editable`` backend. That rebuild is a host compile, and it
needs clang and mold, which the Kubernetes workflows do not install
(``setup-aiperf-tools`` invoked with ``native-build: 'false'``) because the
wheel already carries the binary. The rebuild therefore dies with::

    clang: error: invalid linker name in argument '-fuse-ld=mold'

``.cargo/config.toml`` pins ``linker = "clang"`` and
``-C link-arg=-fuse-ld=mold`` for ``x86_64-unknown-linux-gnu``, so any
host-side link needs both tools present. Invoking the installed binary keeps the
host build out of the test path, which is the entire point of the wheel install.
"""

from __future__ import annotations

from pathlib import Path

# tests/kubernetes/helpers/cli.py -> tests/kubernetes/helpers -> tests/kubernetes
# -> tests -> repository root
_REPO_ROOT = Path(__file__).resolve().parents[3]


def aiperf_argv(project_root: Path | None = None) -> list[str]:
    """Return the argv prefix for invoking the ``aiperf`` CLI.

    Args:
        project_root: Repository root holding the provisioned ``.venv``.
            Defaults to the root derived from this module's location.

    Returns:
        ``[<venv>/bin/aiperf]`` when the venv binary is installed, otherwise
        ``["uv", "run", "aiperf"]`` for an unprovisioned development checkout.
    """
    root = _REPO_ROOT if project_root is None else project_root
    installed = root / ".venv" / "bin" / "aiperf"
    if installed.exists():
        return [str(installed)]
    return ["uv", "run", "aiperf"]
