# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The c3 double-delete hold finalizer turns a race into a deterministic assert.

The c3 chaos tests (``tests/kubernetes/chaos/test_chaos_cancellation.py``
and its unified port) delete the CR twice and require ``second_rc == 0``.
That is only a meaningful assertion because the test first pins the CR
with its own finalizer, so the duplicate delete is GUARANTEED to land on
the terminating, finalizer-held object instead of racing the operator's
finalizer release.

These tests drive both injector implementations (direct
``ChaosInjector.delete_cr_twice`` and unified
``CRDInjector._inject_crd_delete_twice``) against an in-memory kubectl
that honors real deletionTimestamp/finalizer/resourceVersion semantics --
including the apiserver rejecting finalizer ADDS on a terminating object
and rejecting a ``test`` op against a stale resourceVersion -- and prove:

1. pinned + healthy operator: the second delete returns rc=0 even though
   the operator released its own finalizer before the duplicate landed
   (the timing-dependent NotFound branch cannot occur);
2. unpinned + healthy operator: the same operator timing DOES produce
   the NotFound branch -- documenting why the pin exists;
3. pinned + regressed operator (strips foreign finalizers / reaps the
   object early): the recorded ``second_rc`` is non-zero AND the strip
   provably hit the test's pin, so the cluster test's strict
   ``assert second_rc == 0`` fails the run loudly instead of passing
   invisibly -- and the unit test itself only passes while the pin
   exists to be stripped;
4. pin removal racing the operator's own finalizer release (the ~50 ms
   window after the first delete): the resourceVersion-guarded patch
   loses the race loudly, retries against a fresh read, and the drain
   completes -- instead of a swallowed whole-list merge failure that
   would leave the pin stuck and read as a 60 s "operator wedged"
   timeout.

No cluster access is required.
"""

from __future__ import annotations

import subprocess
from typing import Any

import orjson
import pytest

from aiperf.kubernetes.constants import DEFAULT_OPERATOR_NAMESPACE
from tests.kubernetes.chaos.chaos_injector import (
    ChaosInjector,
    assert_second_delete_landed_on_pinned_cr,
)
from tests.kubernetes.chaos_common.base import FaultSpec
from tests.kubernetes.chaos_common.injectors.crd import CRDInjector
from tests.kubernetes.helpers.kubectl import (
    _FINALIZER_PATCH_ATTEMPTS,
    _is_patch_conflict,
    add_cr_finalizer,
    remove_cr_finalizer,
)

_OPERATOR_FINALIZER = "aiperf.nvidia.com/operator"
_HOLD_FINALIZER = "chaos.aiperf.nvidia.com/c3-double-delete-hold"
_OTHER_FINALIZER = "other.example.com/controller"


class _FinalizerAwareKubectl:
    """In-memory kubectl stand-in honoring deletionTimestamp/finalizers.

    Models exactly the verbs the double-delete flow uses:

    * ``get <kind> <name> -o jsonpath={.metadata.resourceVersion}|{.metadata.finalizers}``
      (the single-read finalizer+version fetch behind the guarded pin
      add/remove),
    * ``patch <kind> <name> --type=json -p [ops]`` (the guarded finalizer
      writes; a ``test`` op against a stale resourceVersion FAILS like
      the apiserver's 422, so a helper without the concurrency guard
      loses the race instead of detecting it),
    * ``patch <kind> <name> --type=merge -p {...}`` (whole-list replace,
      no guard -- kept so an unguarded merge patch is modeled
      faithfully rather than silently accepted),
    * ``delete <kind> <name> --wait=false`` (the two deletes),
    * ``get <kind> <name> --ignore-not-found -o name`` (the drain poll).

    The apiserver rule is enforced for every patch: no NEW finalizer may
    be added to a terminating object (the 422 "no new finalizers can be
    added if the object is being deleted" rejection).

    ``operator_mode`` decides what the "operator" does once the object is
    terminating:

    * ``healthy``: on the duplicate delete and on each drain poll it
      finishes its drain, releasing ONLY its own finalizer. Whether the
      duplicate delete then sees the object depends entirely on the
      test's pin -- which is exactly the race the pin eliminates.
    * ``regressed``: strips EVERY finalizer (including a foreign,
      test-owned one) when the duplicate delete arrives, so the apiserver
      reaps the object early and the duplicate hits NotFound -- the
      regression the c3 tests must fail on. Stripped foreign finalizers
      are recorded in ``stripped_foreign`` so a test can prove the
      regression hit THE PIN, not some unpinned object.

    Race modeling hooks (off by default):

    * ``defer_operator_release_to_next_patch``: the healthy operator's
      release does NOT land on the duplicate delete but inside the NEXT
      finalizer patch on the terminating object -- i.e. between the
      helper's read of the finalizer list and its write, the window in
      which an unguarded merge patch would re-add the operator's finalizer
      and leave the pin stuck.
    * ``interleave_concurrent_add``: a concurrent actor appends this
      finalizer inside the next patch on a NON-terminating object -- the
      lost-update race on the add side.
    * ``conflicted_patches`` counts rejected ``test`` ops so a test can
      prove the race actually happened.
    * ``force_patch_error`` makes every patch fail with that stderr:
      non-conflict failures must raise, never be swallowed.
    """

    def __init__(self, name: str, *, operator_mode: str) -> None:
        assert operator_mode in ("healthy", "regressed")
        self._name = name
        self._mode = operator_mode
        self._finalizers: list[str] | None = [_OPERATOR_FINALIZER]  # None = reaped
        self._resource_version = 1
        self._terminating = False
        self.calls: list[tuple[str, ...]] = []
        self.defer_operator_release_to_next_patch = False
        self.interleave_concurrent_add: str | None = None
        self.force_patch_error: str | None = None
        self.conflicted_patches = 0
        self.stripped_foreign: list[str] = []
        self.finalizer_history: list[list[str]] = []

    @property
    def reaped(self) -> bool:
        return self._finalizers is None

    @property
    def finalizers(self) -> list[str] | None:
        return self._finalizers

    def _notfound(self) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=["kubectl"],
            returncode=1,
            stdout="",
            stderr=(
                "Error from server (NotFound): "
                f'aiperfjobs.aiperf.nvidia.com "{self._name}" not found'
            ),
        )

    def _invalid_test_op(self) -> subprocess.CompletedProcess[str]:
        """kubectl's real stderr when a JSON-patch ``test`` op fails.

        The apiserver answers 422 reason=Invalid with the fixed message
        ``the server rejected our request due to an error in our request``
        (``NewGenericServerResponse(http.StatusUnprocessableEntity, ...)``
        in apiserver ``endpoints/handlers/patch.go``), and kubectl's
        dedicated reason-Invalid branch (``checkErr`` in
        ``pkg/cmd/util/helpers.go``) prints it WITHOUT any
        ``Error from server (Invalid)`` wrapper -- that branch runs before
        the generic ``Error from server (%s)`` format. Verified
        byte-for-byte against kubectl v1.37.1 replaying that exact
        apiserver body.
        """
        return subprocess.CompletedProcess(
            args=["kubectl"],
            returncode=1,
            stdout="",
            stderr=(
                "The request is invalid: the server rejected our request "
                "due to an error in our request\n"
            ),
        )

    def _invalid_finalizer_add(self) -> subprocess.CompletedProcess[str]:
        """kubectl's real stderr for a finalizer ADD on a terminating object.

        The apiserver answers 422 reason=Invalid from ``NewInvalid`` with
        the object's kind/name in the details and the ``Forbidden`` cause,
        which the same ``checkErr`` reason-Invalid branch renders as
        ``The <Kind> "<name>" is invalid: <field>: <cause>``. The line
        shape and field/cause prefix are verified against kubectl v1.37.1
        replaying that apiserver body; the apiserver's trailing ``, found
        new finalizers []string{...}`` enumeration is omitted here -- it
        does not change the line-anchored classification.
        """
        return subprocess.CompletedProcess(
            args=["kubectl"],
            returncode=1,
            stdout="",
            stderr=(
                f'The AIPerfJob "{self._name}" is invalid: '
                "metadata.finalizers: Forbidden: no new finalizers can be "
                "added if the object is being deleted\n"
            ),
        )

    @staticmethod
    def _ok(stdout: str = "") -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=["kubectl"], returncode=0, stdout=stdout, stderr=""
        )

    def _reap_if_unpinned(self) -> None:
        if self._terminating and self._finalizers == []:
            self._finalizers = None
            self._resource_version += 1

    def _operator_releases_own_finalizer(self) -> None:
        """Healthy operator: releases ONLY its own finalizer, never foreign ones."""
        if self._finalizers is not None and _OPERATOR_FINALIZER in self._finalizers:
            self._finalizers = [f for f in self._finalizers if f != _OPERATOR_FINALIZER]
            self._resource_version += 1
            self._reap_if_unpinned()

    async def run(self, *args: str, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(args)
        verb = args[0]
        if verb == "delete":
            return self._delete()
        if verb == "patch":
            return self._patch(args)
        if verb == "get":
            return self._get(args)
        raise AssertionError(f"fake kubectl does not model: {args!r}")

    def _delete(self) -> subprocess.CompletedProcess[str]:
        if self._finalizers is None:
            return self._notfound()
        if self._terminating:
            if self._mode == "regressed":
                # Regressed operator: strips EVERY finalizer from the
                # terminating object -- including foreign, test-owned
                # ones, which is the regression the c3 tests guard
                # against -- and the apiserver reaps it before this
                # duplicate delete is processed.
                self.stripped_foreign.extend(
                    f for f in self._finalizers if f != _OPERATOR_FINALIZER
                )
                self._finalizers = None
                self._resource_version += 1
                return self._notfound()
            # Healthy operator: the duplicate delete arrives after the
            # operator finished its drain and released its own finalizer
            # -- unless the test deferred that release into the next
            # finalizer patch to reproduce the pin-removal race.
            if not self.defer_operator_release_to_next_patch:
                self._operator_releases_own_finalizer()
            if self._finalizers is None:
                # Unpinned: the object is already gone -- the
                # timing-dependent NotFound branch an unpinned test would accept.
                return self._notfound()
        else:
            self._terminating = True
            self._resource_version += 1
        return self._ok()

    def _patch(self, args: tuple[str, ...]) -> subprocess.CompletedProcess[str]:
        if self._finalizers is None:
            return self._notfound()
        if self.force_patch_error is not None:
            return subprocess.CompletedProcess(
                args=["kubectl"],
                returncode=1,
                stdout="",
                stderr=self.force_patch_error,
            )
        if self.defer_operator_release_to_next_patch and self._terminating:
            # The operator's drain finishes HERE -- after the helper read
            # the finalizer list, before its patch is evaluated.
            self.defer_operator_release_to_next_patch = False
            self._operator_releases_own_finalizer()
        if self.interleave_concurrent_add is not None and not self._terminating:
            # A concurrent actor attaches its own finalizer between the
            # helper's read and its patch.
            self._finalizers = [*self._finalizers, self.interleave_concurrent_add]
            self._resource_version += 1
            self.interleave_concurrent_add = None
        payload = orjson.loads(args[args.index("-p") + 1])
        if "--type=json" in args:
            new = self._apply_json_ops(payload)
            if new is None:
                return self._invalid_test_op()
        else:
            # Whole-list merge, no concurrency guard: the stale list
            # overwrites whatever the operator wrote in between.
            new = list(payload["metadata"]["finalizers"])
        # The apiserver forbids ADDING finalizers to a terminating object.
        if self._terminating and any(f not in self._finalizers for f in new):
            return self._invalid_finalizer_add()
        self._finalizers = new
        self._resource_version += 1
        self.finalizer_history.append(list(new))
        self._reap_if_unpinned()
        return self._ok()

    def _apply_json_ops(self, ops: list[dict[str, Any]]) -> list[str] | None:
        """Evaluate guarded JSON-patch ops; None when a ``test`` op fails."""
        assert self._finalizers is not None
        new = list(self._finalizers)
        for op in ops:
            path = op["path"]
            if op["op"] == "test":
                if path == "/metadata/resourceVersion":
                    actual: Any = str(self._resource_version)
                elif path.startswith("/metadata/finalizers/"):
                    idx = int(path.rsplit("/", 1)[1])
                    finalizers = self._finalizers
                    actual = finalizers[idx] if idx < len(finalizers) else None
                else:
                    raise AssertionError(
                        f"fake kubectl does not model test path: {path!r}"
                    )
                if actual != op["value"]:
                    self.conflicted_patches += 1
                    return None
            elif op["op"] == "add" and path == "/metadata/finalizers":
                new = list(op["value"])
            elif op["op"] == "remove" and path.startswith("/metadata/finalizers/"):
                del new[int(path.rsplit("/", 1)[1])]
            else:
                raise AssertionError(f"fake kubectl does not model patch op: {op!r}")
        return new

    def _get(self, args: tuple[str, ...]) -> subprocess.CompletedProcess[str]:
        if "--ignore-not-found" in args:
            # Drain poll. The healthy operator completes its drain while
            # the poll loop runs.
            if self._mode == "healthy":
                self._operator_releases_own_finalizer()
            if self._finalizers is None:
                return self._ok("")
            return self._ok(f"aiperfjob/{self._name}")
        if self._finalizers is None:
            return self._notfound()
        # The answer matches the requested jsonpath: the guarded helpers
        # ask for resourceVersion and finalizers in one read; a bare
        # finalizers read gets just the list.
        if any("resourceVersion" in a for a in args):
            return self._ok(
                f"{self._resource_version}|{orjson.dumps(self._finalizers).decode()}"
            )
        return self._ok(orjson.dumps(self._finalizers).decode())


def _make_unified_injector(kubectl: _FinalizerAwareKubectl) -> CRDInjector:
    return CRDInjector(
        kubectl=kubectl,  # type: ignore[arg-type]
        cr_kind="aiperfjob",
        cr_api_group="aiperf.nvidia.com",
        operator_namespace=DEFAULT_OPERATOR_NAMESPACE,
        operator_selector="app.kubernetes.io/name=aiperf-operator",
    )


def _patch_ops(call: tuple[str, ...]) -> list[dict[str, Any]]:
    """Decode the JSON-patch op list a recorded patch call carried."""
    return orjson.loads(call[call.index("-p") + 1])


async def test_chaos_injector_hold_finalizer_makes_second_delete_deterministic() -> (
    None
):
    """Pinned CR: the duplicate delete lands on the terminating object (rc=0)
    even though the healthy operator released its own finalizer first."""
    kubectl = _FinalizerAwareKubectl("chaos-c3", operator_mode="healthy")
    injector = ChaosInjector(kubectl)  # type: ignore[arg-type]

    first_rc, second_rc, _ = await injector.delete_cr_twice(
        "ns", "chaos-c3", hold_finalizer=_HOLD_FINALIZER
    )

    assert (first_rc, second_rc) == (0, 0)
    assert kubectl.reaped
    # Pin added before the first delete, released after the second, and the
    # drain poll only runs once the pin is gone (otherwise it would hang).
    verbs = [c[0] for c in kubectl.calls]
    assert verbs == ["get", "patch", "delete", "delete", "get", "patch", "get"]
    # Both finalizer writes are guarded: the first op tests the read
    # resourceVersion, so a concurrent operator write fails the patch
    # instead of being silently overwritten.
    assert _patch_ops(kubectl.calls[1]) == [
        {"op": "test", "path": "/metadata/resourceVersion", "value": "1"},
        {
            "op": "add",
            "path": "/metadata/finalizers",
            "value": [_OPERATOR_FINALIZER, _HOLD_FINALIZER],
        },
    ]
    assert _patch_ops(kubectl.calls[5]) == [
        {"op": "test", "path": "/metadata/resourceVersion", "value": "4"},
        {"op": "remove", "path": "/metadata/finalizers/0"},
    ]
    assert kubectl.finalizer_history == [[_OPERATOR_FINALIZER, _HOLD_FINALIZER], []]


async def test_chaos_injector_without_hold_finalizer_the_second_delete_loses_the_race() -> (
    None
):
    """Unpinned, the SAME healthy operator timing beats the second delete:
    the timing-dependent NotFound branch -- which, if accepted, would hide an
    operator that always answers NotFound."""
    kubectl = _FinalizerAwareKubectl("chaos-c3", operator_mode="healthy")
    injector = ChaosInjector(kubectl)  # type: ignore[arg-type]

    first_rc, second_rc, second_stderr = await injector.delete_cr_twice(
        "ns", "chaos-c3"
    )

    assert first_rc == 0
    assert second_rc == 1
    assert "(NotFound)" in second_stderr


async def test_chaos_injector_regressed_operator_surfaces_nonzero_second_rc() -> None:
    """The regression the c3 test guards against: the operator strips the
    test's foreign finalizer and the object is reaped before the duplicate
    delete. The recorded second_rc is non-zero, so the cluster test's
    strict ``assert second_rc == 0`` fails the run -- proven here by
    driving the REAL shared assertion and requiring it to raise."""
    kubectl = _FinalizerAwareKubectl("chaos-c3", operator_mode="regressed")
    injector = ChaosInjector(kubectl)  # type: ignore[arg-type]

    first_rc, second_rc, second_stderr = await injector.delete_cr_twice(
        "ns", "chaos-c3", hold_finalizer=_HOLD_FINALIZER
    )

    assert first_rc == 0
    assert second_rc == 1
    assert "(NotFound)" in second_stderr and '"chaos-c3"' in second_stderr
    # The regression hit THE PIN: the operator stripped a finalizer it did
    # not own. If the injector never installed the pin there is nothing
    # foreign to strip and this assertion fails -- the test only passes
    # while the pin exists to be stripped.
    assert kubectl.stripped_foreign == [_HOLD_FINALIZER]
    # The drain does not hang on the regressed path: the removal get sees
    # the object gone and the gone-poll confirms immediately.
    verbs = [c[0] for c in kubectl.calls]
    assert verbs == ["get", "patch", "delete", "delete", "get", "get"]
    # The exact assertion the cluster test runs, not a local paraphrase.
    with pytest.raises(AssertionError, match="Second delete rc=1"):
        assert_second_delete_landed_on_pinned_cr(
            second_rc, second_stderr, _HOLD_FINALIZER
        )


async def test_unified_hold_finalizer_makes_second_delete_deterministic() -> None:
    """Unified CRDInjector path: ``params['hold_finalizer']`` pins the CR so
    the duplicate delete deterministically lands on the terminating object."""
    kubectl = _FinalizerAwareKubectl("chaos-c3-unified", operator_mode="healthy")
    injector = _make_unified_injector(kubectl)
    spec = FaultSpec(
        fault_id="crd.delete_twice",
        params={"hold_finalizer": _HOLD_FINALIZER},
        target={"ns": "ns", "name": "chaos-c3-unified"},
    )

    async with await injector.inject(spec) as applied:
        assert applied.metadata["first_rc"] == 0
        assert applied.metadata["second_rc"] == 0

    assert kubectl.reaped
    verbs = [c[0] for c in kubectl.calls]
    assert verbs == ["get", "patch", "delete", "delete", "get", "patch", "get"]
    assert _patch_ops(kubectl.calls[1]) == [
        {"op": "test", "path": "/metadata/resourceVersion", "value": "1"},
        {
            "op": "add",
            "path": "/metadata/finalizers",
            "value": [_OPERATOR_FINALIZER, _HOLD_FINALIZER],
        },
    ]
    assert _patch_ops(kubectl.calls[5]) == [
        {"op": "test", "path": "/metadata/resourceVersion", "value": "4"},
        {"op": "remove", "path": "/metadata/finalizers/0"},
    ]


async def test_unified_regressed_operator_surfaces_nonzero_second_rc() -> None:
    """Unified path: the pinned CR disappearing before the duplicate delete
    is recorded as a non-zero ``second_rc`` -- and the strip provably hit
    the test's pin, so this test cannot pass with the pin logic removed."""
    kubectl = _FinalizerAwareKubectl("chaos-c3-unified", operator_mode="regressed")
    injector = _make_unified_injector(kubectl)
    spec = FaultSpec(
        fault_id="crd.delete_twice",
        params={"hold_finalizer": _HOLD_FINALIZER},
        target={"ns": "ns", "name": "chaos-c3-unified"},
    )

    async with await injector.inject(spec) as applied:
        assert applied.metadata["first_rc"] == 0
        assert applied.metadata["second_rc"] == 1
        assert "(NotFound)" in applied.metadata["second_stderr"]

    # The regression stripped the TEST'S finalizer. Without the pin there
    # is nothing foreign to strip, so this fails if the injector's
    # hold_finalizer handling is dropped.
    assert kubectl.stripped_foreign == [_HOLD_FINALIZER]
    # The pin add/remove calls are part of the contract, as on the
    # ChaosInjector path: drop them and the verb sequence does not match.
    verbs = [c[0] for c in kubectl.calls]
    assert verbs == ["get", "patch", "delete", "delete", "get", "get"]
    # The exact assertion the cluster test runs, not a local paraphrase.
    with pytest.raises(AssertionError, match="Second delete rc=1"):
        assert_second_delete_landed_on_pinned_cr(
            applied.metadata["second_rc"],
            applied.metadata["second_stderr"],
            _HOLD_FINALIZER,
        )


async def test_remove_finalizer_survives_the_operator_release_race() -> None:
    """The operator releases its own finalizer BETWEEN the removal helper's
    read and its patch -- the ~50 ms window after the first delete in
    ``delete_cr_twice``.

    A whole-list merge patch would re-add the operator's finalizer to the
    terminating object; the apiserver would reject the write and a
    swallowed check=False failure would leave the pin on the object
    forever, so the drain wait below would report a 60 s "operator wedged"
    timeout whose cause was the helper. The resourceVersion-guarded patch
    instead loses the race loudly, retries against a fresh read, and the
    drain completes.
    """
    kubectl = _FinalizerAwareKubectl("chaos-c3", operator_mode="healthy")
    kubectl.defer_operator_release_to_next_patch = True
    injector = ChaosInjector(kubectl)  # type: ignore[arg-type]

    first_rc, second_rc, _ = await injector.delete_cr_twice(
        "ns", "chaos-c3", hold_finalizer=_HOLD_FINALIZER
    )

    assert (first_rc, second_rc) == (0, 0)
    # The race REALLY happened -- exactly one guarded patch lost it -- and
    # the retry converged: the pin is gone and the CR drained, no timeout.
    assert kubectl.conflicted_patches == 1
    assert kubectl.reaped
    verbs = [c[0] for c in kubectl.calls]
    assert verbs == [
        "get",
        "patch",
        "delete",
        "delete",
        "get",
        "patch",  # rejected: the operator's release landed first
        "get",  # retry re-reads
        "patch",  # retry succeeds
        "get",
    ]


async def test_add_finalizer_retries_instead_of_clobbering_a_concurrent_write() -> None:
    """The same guard on the ADD side: a concurrent write between the read
    and the patch (another controller attaching its own finalizer) fails
    the precondition instead of being silently overwritten by a stale
    whole-list merge, and the retry preserves BOTH finalizers."""
    kubectl = _FinalizerAwareKubectl("chaos-c3", operator_mode="healthy")
    kubectl.interleave_concurrent_add = _OTHER_FINALIZER

    await add_cr_finalizer(kubectl, "aiperfjob", "ns", "chaos-c3", _HOLD_FINALIZER)

    assert kubectl.finalizers == [
        _OPERATOR_FINALIZER,
        _OTHER_FINALIZER,
        _HOLD_FINALIZER,
    ]
    assert kubectl.conflicted_patches == 1


async def test_add_finalizer_retries_the_terminating_object_rejection() -> None:
    """The other reason-Invalid shape: the object's first delete lands
    between the helper's read and its patch, so the apiserver rejects the
    finalizer ADD on the now-terminating object. Real kubectl renders that
    422 as ``The <Kind> "<name>" is invalid: metadata.finalizers:
    Forbidden: ...`` -- again with NO ``(Invalid)`` marker -- and the
    helper must classify it as a lost-race conflict and use its bounded
    retry budget instead of raising on the first attempt. The rejection is
    deterministic for a terminating object (a re-read changes nothing), so
    the budget exhausts and the raise still names the real stderr."""
    kubectl = _FinalizerAwareKubectl("chaos-c3", operator_mode="healthy")
    await kubectl.run("delete", "aiperfjob", "chaos-c3", "--wait=false")

    with pytest.raises(RuntimeError, match="after .* guarded attempts"):
        await add_cr_finalizer(kubectl, "aiperfjob", "ns", "chaos-c3", _HOLD_FINALIZER)

    # The Forbidden 422 was retried through the whole budget, not raised
    # on the first attempt -- proof the `` is invalid: `` shape classifies
    # as a conflict with real kubectl output.
    patches = [c for c in kubectl.calls if c[0] == "patch"]
    assert len(patches) == _FINALIZER_PATCH_ATTEMPTS


async def test_remove_finalizer_raises_on_non_conflict_failure() -> None:
    """A patch failure that is NOT a conflict (RBAC revoked, apiserver
    erroring) raises immediately -- swallowing it (check=False) would leave
    the pin stuck, which reads as a 60 s drain timeout."""
    kubectl = _FinalizerAwareKubectl("chaos-c3", operator_mode="healthy")
    kubectl.force_patch_error = (
        "Error from server (Forbidden): aiperfjobs.aiperf.nvidia.com "
        '"chaos-c3" is forbidden: User "ci" cannot patch resource'
    )

    with pytest.raises(RuntimeError, match="removing finalizer"):
        await remove_cr_finalizer(
            kubectl,  # type: ignore[arg-type]
            "aiperfjob",
            "ns",
            "chaos-c3",
            _OPERATOR_FINALIZER,
        )


def test_is_patch_conflict_rejects_forbidden_lookalikes() -> None:
    """Negative pin for the LINE ANCHOR in ``_KUBECTL_INVALID_422_RE``.

    kubectl's dedicated reason-Invalid branch prints ``The request is
    invalid`` / ``The <Kind> "<name>" is invalid`` as their OWN line, so
    ``_is_patch_conflict`` matches them anchored at a line start. The
    same ``The <Kind> "<name>" is invalid:`` text also appears EMBEDDED
    in an admission webhook's denial, which kubectl renders through the
    generic branch as a single ``Error from server (Forbidden): ...``
    line -- a deterministic refusal, not a lost race, and retrying it
    would burn the whole retry budget before raising. Dropping the ``^``
    anchor (an unanchored `` is invalid`` substring) misclassifies that
    webhook line as retryable, so this test FAILS under that mutation
    even though every injector-driven test above still passes.

    Both inputs are real kubectl v1.37.1 stderr shapes with rc=1: the
    webhook Forbidden embedding the 422 shape, and a plain RBAC
    Forbidden. Neither may classify as a retryable conflict. The two
    positive controls prove the pin is the ANCHOR, not an over-correction
    that stopped matching the genuine 422 shapes.
    """
    webhook_forbidden = subprocess.CompletedProcess(
        args=["kubectl"],
        returncode=1,
        stdout="",
        stderr=(
            'Error from server (Forbidden): admission webhook "x.example.com" '
            'denied the request: The AIPerfJob "chaos-c3" is invalid: nope\n'
        ),
    )
    rbac_forbidden = subprocess.CompletedProcess(
        args=["kubectl"],
        returncode=1,
        stdout="",
        stderr=(
            "Error from server (Forbidden): aiperfjobs.aiperf.nvidia.com "
            '"chaos-c3" is forbidden: User "ci" cannot patch resource\n'
        ),
    )
    assert not _is_patch_conflict(webhook_forbidden)
    assert not _is_patch_conflict(rbac_forbidden)

    # Positive controls: the two genuine line-anchored 422 shapes and a
    # 409 still classify as retryable conflicts.
    invalid_test_op = subprocess.CompletedProcess(
        args=["kubectl"],
        returncode=1,
        stdout="",
        stderr=(
            "The request is invalid: the server rejected our request "
            "due to an error in our request\n"
        ),
    )
    invalid_finalizer_add = subprocess.CompletedProcess(
        args=["kubectl"],
        returncode=1,
        stdout="",
        stderr=(
            'The AIPerfJob "chaos-c3" is invalid: metadata.finalizers: '
            "Forbidden: no new finalizers can be added if the object is "
            "being deleted\n"
        ),
    )
    conflict_409 = subprocess.CompletedProcess(
        args=["kubectl"],
        returncode=1,
        stdout="",
        stderr=(
            "Error from server (Conflict): Operation cannot be fulfilled on "
            'aiperfjobs.aiperf.nvidia.com "chaos-c3": the object has been '
            "modified; please apply your changes to the latest version and "
            "try again\n"
        ),
    )
    assert _is_patch_conflict(invalid_test_op)
    assert _is_patch_conflict(invalid_finalizer_add)
    assert _is_patch_conflict(conflict_409)
