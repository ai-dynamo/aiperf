# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Helm install must adopt pre-existing chart CRDs into the helm field manager.

The package-scoped operator fixture installs the chart's CRDs with
``kubectl apply`` (field manager ``kubectl-client-side-apply``). Helm 4
applies server-side by default, so ``helm install`` of the same chart then
fails with field conflicts on the CRD objects
(``.metadata.labels.app.kubernetes.io/instance``, ``.spec.versions``).
``install_chart`` re-applies the chart's own rendered CRDs with SSA +
``--force-conflicts`` + ``--field-manager=helm`` before installing, scoped to
CRD objects only, and refuses the takeover when the live CRD spec has drifted
from the chart's.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import orjson
import pytest
import yaml

from tests.kubernetes.helpers import helm as helm_mod
from tests.kubernetes.helpers.helm import HelmDeployer, HelmValues

_RENDERED = """\
apiVersion: apiextensions.k8s.io/v1
kind: CustomResourceDefinition
metadata:
  name: aiperfjobs.aiperf.nvidia.com
  labels:
    app.kubernetes.io/instance: aiperf-operator-helm
spec:
  group: aiperf.nvidia.com
  names:
    kind: AIPerfJob
    plural: aiperfjobs
  scope: Namespaced
  versions:
    - name: v1alpha1
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: aiperf-operator
"""


def _rendered_crd_spec() -> dict:
    return next(
        doc["spec"]
        for doc in yaml.safe_load_all(_RENDERED)
        if doc and doc.get("kind") == "CustomResourceDefinition"
    )


def _make_deployer(
    monkeypatch: pytest.MonkeyPatch,
    *,
    live_crd_spec: dict | Exception | None = None,
    call_order: list[str] | None = None,
    rendered_crd_spec: dict | None = None,
    kind_sized_job_pods: bool = False,
) -> tuple[HelmDeployer, SimpleNamespace, SimpleNamespace]:
    """HelmDeployer over fully mocked kubectl/helm.

    ``live_crd_spec=None`` simulates a fresh cluster (kubectl answers
    NotFound); a dict simulates a pre-existing CRD with that live spec; an
    Exception instance simulates a read failure with that message.
    ``call_order`` records "adopt" / "install" invocation order.
    ``rendered_crd_spec`` replaces the schema-less spec in the mocked
    ``helm template`` output (needed when the live spec carries schema
    content the chart must match).
    """
    kubectl = SimpleNamespace()

    async def _run(*args: str, **kwargs: object) -> SimpleNamespace:
        if args[:2] == ("get", "crd"):
            if live_crd_spec is None:
                return SimpleNamespace(
                    returncode=1,
                    stdout="",
                    stderr='Error from server (NotFound): customresourcedefinitions.apiextensions.k8s.io "x" not found',
                )
            if isinstance(live_crd_spec, Exception):
                return SimpleNamespace(
                    returncode=1, stdout="", stderr=str(live_crd_spec)
                )
            return SimpleNamespace(
                returncode=0,
                stdout=orjson.dumps({"spec": live_crd_spec}).decode(),
                stderr="",
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    async def _adopt(*args: object, **kwargs: object) -> str:
        if call_order is not None:
            call_order.append("adopt")
        return ""

    async def _install(*args: object, **kwargs: object) -> None:
        if call_order is not None:
            call_order.append("install")

    kubectl.run = AsyncMock(side_effect=_run)
    kubectl.apply_server_side_manifest = AsyncMock(side_effect=_adopt)
    kubectl.wait_for_rollout = AsyncMock(return_value=True)

    helm = SimpleNamespace()
    helm.get_release_status = AsyncMock(return_value="not-found")
    rendered = _RENDERED
    if rendered_crd_spec is not None:
        rendered = yaml.safe_dump(
            {
                "apiVersion": "apiextensions.k8s.io/v1",
                "kind": "CustomResourceDefinition",
                "metadata": {"name": "aiperfjobs.aiperf.nvidia.com"},
                "spec": rendered_crd_spec,
            }
        )
    helm.template = AsyncMock(return_value=rendered)
    helm.install = AsyncMock(side_effect=_install)

    monkeypatch.setattr(helm_mod, "wait_for_aiperf_crds_established", AsyncMock())

    deployer = HelmDeployer(
        kubectl=kubectl,  # type: ignore[arg-type]
        helm=helm,  # type: ignore[arg-type]
        project_root=Path("/nonexistent"),
        values=HelmValues(),
        operator_namespace="aiperf-system-test",
        default_job_namespace="jobs-test",
        kind_sized_job_pods=kind_sized_job_pods,
    )
    return deployer, kubectl, helm


@pytest.mark.asyncio
async def test_install_chart_adopts_crds_into_helm_field_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_order: list[str] = []
    deployer, kubectl, helm = _make_deployer(monkeypatch, call_order=call_order)

    await deployer.install_chart(wait=False)

    adopt = kubectl.apply_server_side_manifest
    assert adopt.await_count == 1, "CRDs must be pre-adopted exactly once"
    _, kwargs = adopt.await_args
    assert kwargs["field_manager"] == "helm"
    assert kwargs["force_conflicts"] is True

    adopted_docs = [doc for doc in yaml.safe_load_all(adopt.await_args.args[0]) if doc]
    assert [doc["kind"] for doc in adopted_docs] == ["CustomResourceDefinition"], (
        "SSA force-conflicts adoption must be scoped to CRD objects only"
    )
    assert adopted_docs[0]["metadata"]["name"] == "aiperfjobs.aiperf.nvidia.com"

    assert call_order == ["adopt", "install"], (
        "adoption must precede helm install so the install's SSA finds no "
        "foreign-owned CRD fields"
    )


@pytest.mark.asyncio
async def test_install_chart_adopts_when_live_spec_matches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A live CRD installed from this chart adopts cleanly — including the
    API-server defaulting the live object carries (spec.conversion defaults
    to {"strategy": "None"} server-side even though the chart omits it)."""
    api_defaulted = {
        **_rendered_crd_spec(),
        # What the API actually stores for a chart that omits spec.conversion
        # (apiextensions v1 defaults.go): non-null strategy, no webhook.
        "conversion": {"strategy": "None"},
    }
    deployer, kubectl, helm = _make_deployer(monkeypatch, live_crd_spec=api_defaulted)

    await deployer.install_chart(wait=False)

    assert kubectl.apply_server_side_manifest.await_count == 1
    assert helm.install.await_count == 1


@pytest.mark.asyncio
async def test_install_chart_refuses_schema_property_named_conversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A live CRD with an extra schema property literally named ``conversion``
    (e.g. ``{"type": "string"}`` under openAPIV3Schema.properties) must NOT be
    normalized away — that is user schema content, not API defaulting, and
    adopting over it would silently replace a served schema."""
    live = _rendered_crd_spec()
    live["versions"] = [
        {
            **live["versions"][0],
            "schema": {
                "openAPIV3Schema": {
                    "type": "object",
                    "properties": {
                        "spec": {
                            "type": "object",
                            "properties": {"conversion": {"type": "string"}},
                        }
                    },
                }
            },
        }
    ]
    deployer, kubectl, helm = _make_deployer(monkeypatch, live_crd_spec=live)

    with pytest.raises(RuntimeError, match="Refusing to force-adopt CRD"):
        await deployer.install_chart(wait=False)

    kubectl.apply_server_side_manifest.assert_not_awaited()
    helm.install.assert_not_awaited()


@pytest.mark.asyncio
async def test_install_chart_refuses_semantic_schema_default_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A null/default difference INSIDE the schema (e.g. a property default
    present live, absent in the chart) is real content and must not be
    normalized away."""
    live = _rendered_crd_spec()
    live["versions"] = [
        {
            **live["versions"][0],
            "schema": {
                "openAPIV3Schema": {
                    "type": "object",
                    "properties": {"spec": {"type": "object", "default": None}},
                }
            },
        }
    ]
    deployer, kubectl, helm = _make_deployer(monkeypatch, live_crd_spec=live)

    with pytest.raises(RuntimeError, match="Refusing to force-adopt CRD"):
        await deployer.install_chart(wait=False)

    helm.install.assert_not_awaited()


@pytest.mark.asyncio
async def test_install_chart_fails_closed_on_crd_read_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed CRD read (RBAC, API error) is not proof of absence: the
    takeover must refuse rather than force-adopt an unverified live schema."""
    deployer, kubectl, helm = _make_deployer(
        monkeypatch,
        live_crd_spec=RuntimeError(
            'Error from server (Forbidden): customresourcedefinitions.apiextensions.k8s.io "x" is forbidden'
        ),
    )

    with pytest.raises(RuntimeError, match="Cannot verify CRD"):
        await deployer.install_chart(wait=False)

    kubectl.apply_server_side_manifest.assert_not_awaited()
    helm.install.assert_not_awaited()


@pytest.mark.asyncio
async def test_install_chart_refuses_drifted_live_crd_spec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A live CRD whose spec differs from the chart's was not produced by this
    chart's CRD install; the takeover must fail with a diff, not overwrite."""
    drifted = {**_rendered_crd_spec(), "group": "other.example.com"}
    deployer, kubectl, helm = _make_deployer(monkeypatch, live_crd_spec=drifted)

    with pytest.raises(RuntimeError, match="Refusing to force-adopt CRD") as exc:
        await deployer.install_chart(wait=False)

    assert "other.example.com" in str(exc.value), "the failure must show the drift"
    kubectl.apply_server_side_manifest.assert_not_awaited()
    helm.install.assert_not_awaited()


@pytest.mark.asyncio
async def test_install_chart_skips_adoption_when_render_has_no_crds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployer, kubectl, helm = _make_deployer(monkeypatch)
    helm.template = AsyncMock(
        return_value="apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: x\n"
    )

    await deployer.install_chart(wait=False)

    kubectl.apply_server_side_manifest.assert_not_awaited()
    assert helm.install.await_count == 1


def _spec_with_schema(schema_properties: dict) -> dict:
    """A rendered CRD spec carrying the given openAPIV3Schema properties."""
    spec = _rendered_crd_spec()
    spec["versions"] = [
        {
            **spec["versions"][0],
            "schema": {
                "openAPIV3Schema": {
                    "type": "object",
                    "properties": {
                        "spec": {"type": "object", "properties": schema_properties}
                    },
                }
            },
        }
    ]
    return spec


@pytest.mark.asyncio
async def test_install_chart_adopts_despite_json_numeric_representation_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The API server round-trips the float64 schema fields
    (JSONSchemaProps.Maximum/Minimum), so the live CRD differs from the chart
    in REPRESENTATION only: u64-max comes back as 1.8446744073709552e+19 (the
    float64 value 2^64 — 2^64-1 is not representable) and integral floats come
    back without the decimal point. This is the drift a live cluster
    produces; it must adopt cleanly."""
    rendered = _spec_with_schema(
        {
            "retries": {
                "type": "integer",
                "minimum": 1,
                "maximum": 18446744073709551615,
            },
            "interval": {"type": "number", "minimum": 0.0, "maximum": 1000.0},
            "ratio": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        }
    )
    live = {
        **_spec_with_schema(
            {
                "retries": {
                    "type": "integer",
                    "minimum": 1,
                    # orjson (like Go) parses this literal as a float:
                    "maximum": orjson.loads("1.8446744073709552e+19"),
                },
                "interval": {"type": "number", "minimum": 0, "maximum": 1000},
                "ratio": {"type": "number", "minimum": 0, "maximum": 1},
            }
        ),
        "conversion": {"strategy": "None"},
    }
    live_properties = live["versions"][0]["schema"]["openAPIV3Schema"]["properties"]
    live_max = live_properties["spec"]["properties"]["retries"]["maximum"]
    assert isinstance(live_max, float), "the u64-max drift must arrive as a float"

    deployer, kubectl, helm = _make_deployer(
        monkeypatch, live_crd_spec=live, rendered_crd_spec=rendered
    )

    await deployer.install_chart(wait=False)

    assert kubectl.apply_server_side_manifest.await_count == 1
    assert helm.install.await_count == 1


@pytest.mark.asyncio
async def test_install_chart_refuses_genuine_numeric_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Numeric tolerance covers representation ONLY: a value that the
    float64 round-trip could never produce from the chart's number (1000 vs
    1001) is real drift and must fail closed."""
    rendered = _spec_with_schema(
        {"interval": {"type": "number", "minimum": 0.0, "maximum": 1000.0}}
    )
    live = _spec_with_schema(
        {"interval": {"type": "number", "minimum": 0, "maximum": 1001}}
    )
    deployer, kubectl, helm = _make_deployer(
        monkeypatch, live_crd_spec=live, rendered_crd_spec=rendered
    )

    with pytest.raises(RuntimeError, match="Refusing to force-adopt CRD"):
        await deployer.install_chart(wait=False)

    kubectl.apply_server_side_manifest.assert_not_awaited()
    helm.install.assert_not_awaited()


@pytest.mark.asyncio
async def test_install_chart_refuses_bool_vs_number_substitution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Python's bool subclasses int (True == 1): a boolean default must never
    compare equal to a number, or a schema type change would slip past. The
    declared type is held identical so ONLY the bool/int default differs."""
    rendered = _spec_with_schema({"flag": {"type": "boolean", "default": True}})
    live = _spec_with_schema({"flag": {"type": "boolean", "default": 1}})
    deployer, kubectl, helm = _make_deployer(
        monkeypatch, live_crd_spec=live, rendered_crd_spec=rendered
    )

    with pytest.raises(RuntimeError, match="Refusing to force-adopt CRD"):
        await deployer.install_chart(wait=False)

    helm.install.assert_not_awaited()


def test_crd_spec_values_equal_large_int_exactness() -> None:
    """int-vs-int compares exactly: two ints that merely share a float64
    rounding (2^53 and 2^53+1) are drift, while int-vs-float under a float64
    schema key accepts only the API server's own float64 conversion of that
    int."""
    assert helm_mod._crd_spec_values_equal(2**53, 2**53 + 1) is False
    u64_max = 18446744073709551615
    float64_u64_max = float(u64_max)  # 2^64: what the API server serves back
    assert (
        helm_mod._crd_spec_values_equal(u64_max, float64_u64_max, key="maximum") is True
    )
    assert (
        helm_mod._crd_spec_values_equal(u64_max - 1, float64_u64_max, key="minimum")
        is True
    )
    assert helm_mod._crd_spec_values_equal(1000, 1000.5, key="maximum") is False
    assert helm_mod._crd_spec_values_equal(0.1 + 0.2, 0.3) is False
    assert helm_mod._crd_spec_values_equal(True, 1) is False
    assert helm_mod._crd_spec_values_equal(["a", "b"], ["b", "a"]) is False
    assert helm_mod._crd_spec_values_equal({"a": 1}, {"a": 1, "b": 2}) is False


def test_crd_spec_values_equal_numeric_tolerance_is_scoped_to_float64_keys() -> None:
    """Outside maximum/minimum/multipleOf the API server preserves raw-JSON
    fields (default/enum/example) VERBATIM, so an int/float split there is
    genuine drift — the tolerance must not reach it (2^53+1 as a live int
    default vs 2^53 as a chart float default is a real schema change)."""
    assert helm_mod._crd_spec_values_equal(1000, 1000.0) is False
    assert helm_mod._crd_spec_values_equal(1000, 1000.0, key="default") is False
    assert helm_mod._crd_spec_values_equal(1000, 1000.0, key="maximum") is True
    assert helm_mod._crd_spec_values_equal(1000, 1000.0, key="multipleOf") is True
    assert (
        helm_mod._crd_spec_values_equal(2**53 + 1, float(2**53 + 1), key="default")
        is False
    )
    # enum lists are raw JSON: element-wise strict, order significant
    assert helm_mod._crd_spec_values_equal([1, 2], [1.0, 2.0]) is False
    # An int too large for float64 compares unequal instead of raising
    # OverflowError, so the guard still fails closed with a readable diff.
    assert helm_mod._crd_spec_values_equal(10**400, 1.0, key="maximum") is False


def test_crd_spec_values_equal_raw_json_subtrees_compare_strictly() -> None:
    """The float64 tolerance is scoped by schema POSITION, not by key name:
    inside a raw-JSON field (default/enum/example — stored byte-verbatim by
    the API server) a nested key that merely shares a float64 field's name is
    still verbatim content, so an int/float split there is genuine drift."""
    assert (
        helm_mod._crd_spec_values_equal(
            {"default": {"maximum": 1000}}, {"default": {"maximum": 1000.0}}
        )
        is False
    )
    assert (
        helm_mod._crd_spec_values_equal(
            {"example": {"minimum": 1}}, {"example": {"minimum": 1.0}}
        )
        is False
    )
    assert (
        helm_mod._crd_spec_values_equal(
            {"enum": [{"multipleOf": 2}]}, {"enum": [{"multipleOf": 2.0}]}
        )
        is False
    )
    # Un-nested float64 keys still tolerate the apiserver's routing.
    assert (
        helm_mod._crd_spec_values_equal({"maximum": 1000}, {"maximum": 1000.0}) is True
    )


def test_crd_spec_diff_pair_scopes_rendering_like_the_guard() -> None:
    """The drift diff renders exactly what the guard weighs: a tolerated
    mixed int/float pair under a float64 key collapses to the apiserver's
    float64 form (no noise), while the same split in a raw-JSON field — or
    under a key nested inside one — renders verbatim so it shows as a change
    (float-canonicalizing every number would render a genuine
    ``default: 1000`` vs ``1000.0`` refusal as an EMPTY diff)."""
    live_display, rendered_display = helm_mod._crd_spec_diff_pair(
        {"maximum": 1000, "default": 1000, "nested": {"default": {"maximum": 2}}},
        {
            "maximum": 1000.0,
            "default": 1000.0,
            "nested": {"default": {"maximum": 2.0}},
        },
    )
    assert live_display == {
        "maximum": 1000.0,
        "default": 1000,
        "nested": {"default": {"maximum": 2}},
    }
    assert rendered_display == {
        "maximum": 1000.0,
        "default": 1000.0,
        "nested": {"default": {"maximum": 2.0}},
    }


def test_crd_spec_diff_pair_never_raises_on_unrepresentable_int() -> None:
    """An int beyond float64 — and beyond orjson's 64-bit range — must not
    crash the failure diff: under a float64 key ``float()`` overflows so it
    is not a tolerated pair, and it renders as its decimal string instead."""
    live_display, rendered_display = helm_mod._crd_spec_diff_pair(
        {"maximum": 10**400}, {"maximum": 1.0}
    )
    assert live_display == {"maximum": str(10**400)}
    assert rendered_display == {"maximum": 1.0}
    orjson.dumps(live_display)
    orjson.dumps(rendered_display)
    # Same guarantee outside the float64 keys (raw-JSON field, verbatim).
    live_display, rendered_display = helm_mod._crd_spec_diff_pair(
        {"default": 10**400}, {"default": 0}
    )
    assert live_display == {"default": str(10**400)}
    orjson.dumps(live_display)


@pytest.mark.asyncio
async def test_install_chart_drift_diff_shows_raw_json_number_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A live int ``default`` vs the chart's float ``default`` is genuine
    drift (raw-JSON fields are verbatim), and the refusal diff must SAY so:
    the change lines show the exact int/float split, while the tolerated
    ``maximum`` representation split in the same schema renders identically
    on both sides and never appears as a change line."""
    rendered = _spec_with_schema(
        {"interval": {"type": "number", "maximum": 1000.0, "default": 1000.0}}
    )
    live = _spec_with_schema(
        {"interval": {"type": "number", "maximum": 1000, "default": 1000}}
    )
    deployer, kubectl, helm = _make_deployer(
        monkeypatch, live_crd_spec=live, rendered_crd_spec=rendered
    )

    with pytest.raises(RuntimeError, match="Refusing to force-adopt CRD") as exc:
        await deployer.install_chart(wait=False)

    drift = str(exc.value).split("Spec drift:", 1)[1]
    assert drift.strip(), "a genuine drift must never render an empty diff"
    changed_lines = [
        line
        for line in drift.splitlines()
        if line[:1] in ("-", "+") and line[:3] not in ("---", "+++")
    ]
    assert any(
        '"default": 1000' in line for line in changed_lines if line.startswith("-")
    ), "the live int default must appear as a removed line"
    assert any(
        '"default": 1000.0' in line for line in changed_lines if line.startswith("+")
    ), "the chart float default must appear as an added line"
    assert all('"maximum"' not in line for line in changed_lines), (
        "the tolerated maximum 1000 vs 1000.0 split must not render as a change"
    )
    helm.install.assert_not_awaited()


@pytest.mark.asyncio
async def test_install_chart_drift_diff_survives_unrepresentable_int(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A chart-side int beyond 64 bits (PyYAML is arbitrary-precision) must
    not crash the failure diff — the guard still refuses, with a readable
    diff, instead of raising OverflowError/TypeError out of the rendering."""
    rendered = _spec_with_schema({"big": {"type": "integer", "default": 10**400}})
    live = _spec_with_schema({})
    deployer, kubectl, helm = _make_deployer(
        monkeypatch, live_crd_spec=live, rendered_crd_spec=rendered
    )

    with pytest.raises(RuntimeError, match="Refusing to force-adopt CRD") as exc:
        await deployer.install_chart(wait=False)

    assert "Spec drift:" in str(exc.value)
    assert '"big"' in str(exc.value)
    helm.install.assert_not_awaited()


@pytest.mark.asyncio
async def test_install_chart_targets_chart_rendered_deployment_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Kind-sized env must land on the Deployment the CHART renders.

    The chart's fullname helper appends ``-aiperf-operator`` unless the
    release name already contains it — chaos releases (``chaos-h1-<hex6>``)
    therefore deploy ``chaos-h1-<hex6>-aiperf-operator``, and targeting the
    bare release name 404s (verified against ``helm template``)."""
    deployer, kubectl, helm = _make_deployer(monkeypatch, kind_sized_job_pods=True)
    deployer.RELEASE_NAME = "chaos-h1-abc123"

    await deployer.install_chart(wait=False)

    set_env_calls = [
        call for call in kubectl.run.await_args_list if call.args[:2] == ("set", "env")
    ]
    assert len(set_env_calls) == 1
    assert set_env_calls[0].args[2] == "deployment/chaos-h1-abc123-aiperf-operator"
    kubectl.wait_for_rollout.assert_awaited_once_with(
        "deployment",
        "chaos-h1-abc123-aiperf-operator",
        namespace=deployer.OPERATOR_NAMESPACE,
        timeout=360,
    )


def test_operator_deployment_name_matches_chart_fullname_rule() -> None:
    """Pin _helpers.tpl's fullname rule: release name verbatim when it
    contains the chart name, '<release>-aiperf-operator' otherwise.

    All inputs are VALID Helm release names — Helm rejects anything longer
    than 53 characters (``must not be longer than 53``), so a 60-char name
    would test a case that can never reach the helper. The truncation case
    therefore uses a 53-char release name, whose suffixed fullname overflows
    the 63-char object-name budget; the expected value is cross-checked
    against a real render (``helm template <53 x 'a'>
    deploy/helm/aiperf-operator`` renders exactly this Deployment name).

    The helper's ``trimSuffix "-"`` half is intentionally not exercised: a
    valid release name ends alphanumeric and is at most 53 chars, so the
    truncation boundary can only land inside the appended
    ``-aiperf-operator`` suffix, whose dashes sit at offsets that would
    require an invalid >53-char release name. It stays as defensive parity
    with the chart helper.
    """
    assert (
        helm_mod._operator_deployment_name("aiperf-operator-helm")
        == "aiperf-operator-helm"
    )
    assert helm_mod._operator_deployment_name("aiperf-operator") == "aiperf-operator"
    assert (
        helm_mod._operator_deployment_name("chaos-h1-abc123")
        == "chaos-h1-abc123-aiperf-operator"
    )
    max_release = "a" * 53
    expected = "a" * 53 + "-aiperf-op"  # verified against `helm template`
    assert len(expected) == 63
    assert helm_mod._operator_deployment_name(max_release) == expected
