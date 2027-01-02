# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The one denied-crate list of the crate ownership model's closure rules.

The crate ownership model denies the same families twice: in the external AISim consumer's resolved closure
and in ``core``'s own closure (``check_model_metadata.py``). One list means the
two rules cannot drift apart.
"""

from __future__ import annotations

from collections.abc import Iterable

# External families an external AISim build may not compile: cluster and
# control-plane clients, RPC and socket servers, HTTP servers and tower
# middleware, CLI parsing, GPU vendor bindings and dynamic loading. Matching is
# exact or ``-``/``_`` suffix (see ``denied_family``), so one entry covers the
# whole family; members that do not end in the family name are named too.
DENIED_FAMILIES = (
    "kube",
    "kube-client",
    "kube-core",
    "kube-derive",
    "kube-runtime",
    "k8s-openapi",
    "tonic",
    "tonic-build",
    "tonic-health",
    "tonic-prost",
    "tonic-reflection",
    "tonic-types",
    "tungstenite",
    "tokio-tungstenite",
    "nvml-wrapper",
    "nvml-wrapper-sys",
    "libloading",
    "axum",
    "axum-core",
    "axum-extra",
    "axum-server",
    "tower-http",
    "clap",
    "clap-builder",
    "clap-complete",
    "clap-derive",
    "clap-lex",
    "clap-mangen",
    "bollard",
    "rusqlite",
)


def normalise_crate(name: str) -> str:
    """A crate name lowercased with ``_`` folded to ``-``.

    Cargo treats ``-`` and ``_`` as the same character and crate names are
    conventionally lowercase, so folding both keeps ``kube_client``,
    ``kube-client`` and ``Kube-Client`` one family.
    """
    return name.strip().replace("_", "-").lower()


def denied_family(name: str, families: Iterable[str] | None = None) -> str | None:
    """The denied family ``name`` belongs to, or ``None``.

    An exact match wins over a suffix match so a name that is itself a family
    reports that family. Otherwise the name matches when it ends with
    ``-<family>`` in normalised form, which covers ``tokio-tungstenite`` for
    ``tungstenite`` and ``foo_kube_client`` for ``kube-client``. ``families``
    defaults to the module list at call time so the controls can be run against
    a weakened list to prove they fail.
    """
    normal = normalise_crate(name)
    if families is None:
        families = DENIED_FAMILIES
    canonical = [normalise_crate(family) for family in families]
    if normal in canonical:
        return normal
    for family in canonical:
        if normal.endswith(f"-{family}"):
            return family
    return None


def denied_packages(packages: Iterable[str]) -> dict[str, str]:
    """Each denied package in ``packages`` mapped to the family it matched."""
    return {
        package: family
        for package in packages
        if (family := denied_family(package)) is not None
    }
