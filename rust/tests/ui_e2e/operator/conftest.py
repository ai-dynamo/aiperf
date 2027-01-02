# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared Playwright + native results-server harness for operator-UI e2e tests.

Goals:
  * One Chromium browser per test, so sync Playwright's private event loop
    closes before the worker picks up unrelated pytest-asyncio tests.
  * One native ``aiperf --kube-direct-results-server <lifecycle-root>``
    subprocess (session-scoped) serving the operator UI at ``/`` and the
    ``/api/v1/*`` results routes from a per-session results directory. The
    role reads the results directory from ``AIPERF_RESULTS_DIR``. A local
    empty Kubernetes API supplies genuine absent-resource responses, so the
    archived (on-disk) projection needs no real cluster.
  * Per-test isolation through unique namespaces — tests seed their data at
    ``<results_dir>/<ns>/...`` and never collide.

The harness drives the real native binary. The empty API fixture
does not model live CRs with Running/Pending phases or
``source="live"``/``"both"``; see ``COVERAGE_GAPS.md`` for those scenarios
and their coverage gaps.

Each test receives a single ``harness`` fixture exposing the moving parts:

    def test_X(harness):
        harness.seed_run(ns=harness.ns, name="j", epoch="1714069323",
                         summary=good_summary())
        page = harness.goto_job_detail(harness.ns, "j", epoch="1714069323")
        assert page.locator('[data-testid=...]').is_visible()

Skips when Playwright or Chromium is unavailable, and when no native
``aiperf`` binary that supports the direct-results role can be found.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from tests.ui_e2e.conftest import PLAYWRIGHT_AVAILABLE as _PLAYWRIGHT_AVAILABLE
from tests.ui_e2e.conftest import PLAYWRIGHT_REASON as _PLAYWRIGHT_REASON

# An inherited HTTP_PROXY / HTTPS_PROXY may point at a proxy that rejects
# localhost URLs, which would corrupt every urllib call the harness makes
# against its own server. Build a proxyless opener once and route all internal
# HTTP through it.
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _urlopen_local(url: str, *, timeout: float = 5.0):
    """``urllib.request.urlopen`` that ignores HTTP_PROXY for localhost reads."""
    return _NO_PROXY_OPENER.open(url, timeout=timeout)


# Re-exported so test files only need to import from this conftest module.
from tests.ui_e2e.operator._seeds import (  # noqa: F401, E402  (re-export; intentional late import)
    good_summary,
    seed_results_ready,
    seed_run,
    seed_sweep_aggregate,
)

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Page


_REPO_ROOT = Path(__file__).resolve().parents[3]


class _EmptyClusterApi:
    """A reachable API with no live resources; outages remain distinct from absence."""

    _CUSTOM_READ = re.compile(
        r"/apis/aiperf[.]nvidia[.]com/v1alpha1(?:/namespaces/([^/]+))?/"
        r"(aiperfjobs|aiperfsweeps)(?:/([^/]+))?"
    )
    _CORE_READ = re.compile(
        r"/api/v1(?:/namespaces/([^/]+))?/"
        r"(pods|events|nodes|namespaces|configmaps)(?:/([^/]+))?"
    )
    _KINDS = {
        "aiperfjobs": "AIPerfJobList",
        "aiperfsweeps": "AIPerfSweepList",
        "pods": "PodList",
        "events": "EventList",
        "nodes": "NodeList",
        "namespaces": "NamespaceList",
        "configmaps": "ConfigMapList",
    }

    def __init__(self) -> None:
        self.port = 0
        self.unexpected_requests: list[str] = []
        self._outages: set[str] = set()
        self._lock = threading.Lock()

    @contextlib.contextmanager
    def outage(self, namespace: str) -> Iterator[None]:
        with self._lock:
            self._outages.add(namespace)
        try:
            yield
        finally:
            with self._lock:
                self._outages.remove(namespace)

    def response(self, method: str, target: str) -> tuple[int, dict[str, Any]]:
        path = urllib.parse.urlsplit(target).path
        if method == "GET" and path == "/version":
            return 200, {"major": "1", "minor": "30", "gitVersion": "v1.30.0"}
        match = self._CUSTOM_READ.fullmatch(path) or self._CORE_READ.fullmatch(path)
        if method != "GET" or match is None:
            with self._lock:
                self.unexpected_requests.append(f"{method} {target}")
            return 500, self._status(500, "UnexpectedFixtureRequest")
        namespace, resource, name = match.groups()
        cluster_scoped = resource in {"nodes", "namespaces"}
        if (namespace is not None and cluster_scoped) or (
            name is not None and namespace is None and not cluster_scoped
        ):
            with self._lock:
                self.unexpected_requests.append(f"{method} {target}")
            return 500, self._status(500, "UnexpectedFixtureRequest")
        with self._lock:
            unavailable = namespace is not None and namespace in self._outages
        if unavailable:
            return 503, self._status(503, "ServiceUnavailable")
        if name is not None:
            return 404, self._status(404, "NotFound")
        return 200, {
            "apiVersion": (
                "aiperf.nvidia.com/v1alpha1" if resource.startswith("aiperf") else "v1"
            ),
            "kind": self._KINDS[resource],
            "metadata": {"resourceVersion": "1"},
            "items": [],
        }

    @staticmethod
    def _status(code: int, reason: str) -> dict[str, Any]:
        return {
            "apiVersion": "v1",
            "kind": "Status",
            "status": "Failure",
            "reason": reason,
            "message": f"empty-cluster fixture: {reason}",
            "code": code,
        }


@pytest.fixture(scope="session")
def _empty_cluster_api() -> Iterator[_EmptyClusterApi]:
    state = _EmptyClusterApi()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            status, body = state.response(self.command, self.path)
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        do_HEAD = do_GET
        do_POST = do_GET
        do_PUT = do_GET
        do_PATCH = do_GET
        do_DELETE = do_GET
        do_OPTIONS = do_GET

        def log_message(self, format: str, *args: object) -> None:
            pass

    with patch("socket.getfqdn", return_value="localhost"):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    state.port = server.server_port
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}
    )
    thread.start()
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive(), "empty Kubernetes API thread did not stop"
        assert not state.unexpected_requests, state.unexpected_requests


def _resolve_aiperf_binary() -> Path | None:
    """Locate a native ``aiperf`` binary that supports the direct-results role.

    Order: the ``AIPERF_BIN`` override, then the newest repo-local Cargo build,
    then ``PATH``. Returns ``None`` when nothing suitable is found so the caller
    can skip with an actionable reason.

    The repo-local candidates are ranked by mtime rather than by a fixed
    debug-then-release order: a stale ``target/debug/aiperf`` would otherwise
    shadow a freshly built ``target/release/aiperf`` and the suite would
    silently exercise code that is not what the branch contains. The chosen
    binary is logged so a surprising result can be traced to it.
    """
    candidates: list[Path] = []
    override = os.environ.get("AIPERF_BIN")
    if override:
        candidates.append(Path(override))
    repo_builds = [
        _REPO_ROOT / "target" / "debug" / "aiperf",
        _REPO_ROOT / "target" / "release" / "aiperf",
    ]
    existing = [path for path in repo_builds if path.is_file()]
    candidates.extend(
        sorted(existing, key=lambda path: path.stat().st_mtime, reverse=True)
    )
    on_path = shutil.which("aiperf")
    if on_path:
        candidates.append(Path(on_path))
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            mtime = datetime.fromtimestamp(
                candidate.stat().st_mtime, tz=UTC
            ).isoformat()
            logging.getLogger(__name__).info(
                "ui_e2e operator suite uses %s (built %s)", candidate, mtime
            )
            return candidate
    return None


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@dataclass(slots=True)
class _ServerHandle:
    base_url: str
    results_dir: Path
    process: subprocess.Popen
    lifecycle_root: Path
    log_path: Path
    cluster_api: _EmptyClusterApi


@pytest.fixture(scope="session")
def _operator_server(
    tmp_path_factory: pytest.TempPathFactory,
    _empty_cluster_api: _EmptyClusterApi,
) -> Iterator[_ServerHandle]:
    """Run the native direct-results server for the whole session."""
    if not _PLAYWRIGHT_AVAILABLE:
        pytest.skip(_PLAYWRIGHT_REASON)

    binary = _resolve_aiperf_binary()
    if binary is None:
        pytest.skip(
            "no native `aiperf` binary found for the operator UI e2e suite; "
            "build one (`cargo build -p aiperf --bin aiperf`) or set "
            "AIPERF_BIN to its path"
        )

    results_dir = tmp_path_factory.mktemp("ui_e2e_results")
    lifecycle_root = tmp_path_factory.mktemp("ui_e2e_lifecycle")
    config_dir = tmp_path_factory.mktemp("ui_e2e_kubeconfig")
    kubeconfig = config_dir / "config"
    kubeconfig.write_text(
        json.dumps(
            {
                "apiVersion": "v1",
                "kind": "Config",
                "clusters": [
                    {
                        "name": "fixture",
                        "cluster": {
                            "server": f"http://127.0.0.1:{_empty_cluster_api.port}"
                        },
                    }
                ],
                "contexts": [
                    {
                        "name": "fixture",
                        "context": {"cluster": "fixture", "user": "fixture"},
                    }
                ],
                "current-context": "fixture",
                "users": [{"name": "fixture", "user": {"token": "fixture-token"}}],
            }
        )
    )
    log_path = tmp_path_factory.mktemp("ui_e2e_logs") / "results-server.log"

    port = _free_port()
    env = dict(os.environ)
    # Keep fake-cluster traffic on loopback regardless of inherited proxies.
    for name in (
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
        "ALL_PROXY",
        "all_proxy",
    ):
        env.pop(name, None)
    env.update(
        {
            "AIPERF_RESULTS_DIR": str(results_dir),
            "AIPERF_PRIVATE_ROLE_PORT": str(port),
            "KUBECONFIG": str(kubeconfig),
            # Loopback traffic must not be routed through any proxy.
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
        }
    )
    # The direct-results lifecycle root must be an absolute non-symlink
    # directory; ``tmp_path_factory`` already guarantees both.
    log_file = log_path.open("wb")
    process = subprocess.Popen(
        [str(binary), "--kube-direct-results-server", str(lifecycle_root)],
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )

    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 20.0
        while True:
            if process.poll() is not None:
                raise RuntimeError(
                    f"native direct-results server exited early "
                    f"(rc={process.returncode}); see {log_path}"
                )
            try:
                _urlopen_local(f"{base}/healthz", timeout=0.5).read()
                break
            except (urllib.error.URLError, OSError) as exc:
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        f"native direct-results server /healthz did not respond "
                        f"at {base} within 20 s; see {log_path}"
                    ) from exc
                time.sleep(0.05)
        yield _ServerHandle(
            base_url=base,
            results_dir=results_dir,
            process=process,
            lifecycle_root=lifecycle_root,
            log_path=log_path,
            cluster_api=_empty_cluster_api,
        )
    finally:
        # The role watches for this marker and exits cleanly; fall back to a
        # signal if it does not observe it promptly.
        with contextlib.suppress(OSError):
            (lifecycle_root / ".aiperf_direct_results_shutdown").write_bytes(b"")
        try:
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5.0)
        log_file.close()


# ---------------------------------------------------------------------------
# Browser fixture: function-scoped so sync Playwright does not leave a
# running event loop active for unrelated async tests on the same xdist worker.
# ---------------------------------------------------------------------------


@pytest.fixture
def _browser() -> Iterator[Browser]:
    if not _PLAYWRIGHT_AVAILABLE:
        pytest.skip(_PLAYWRIGHT_REASON)
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            yield browser
        finally:
            try:
                browser.close()
            except RuntimeError as exc:
                if "no running event loop" not in str(exc):
                    raise


# ---------------------------------------------------------------------------
# Per-test harness — bundles seeds, page, base url, helpers.
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Harness:
    """Per-test handle giving access to seeds, the live SPA page, and helpers.

    Attributes:
        page: Fresh Playwright page (new browser context per test).
        results_dir: Session-shared base dir; tests scope writes under
            ``<results_dir>/<ns>``.
        ns: Unique namespace generated for this test. Use as the ``ns=`` arg
            of seed helpers and routes to avoid collisions across tests.
        base_url: ``http://127.0.0.1:<port>`` of the session results server.
        console_errors: Browser console errors observed since page setup.
        bad_responses: HTTP 4xx/5xx responses observed since page setup. Each
            entry is ``f"{status} {method} {url}"``.
    """

    page: Page
    results_dir: Path
    ns: str
    base_url: str
    console_errors: list[str]
    bad_responses: list[str]
    cluster_api: _EmptyClusterApi

    @contextlib.contextmanager
    def api_outage(self) -> Iterator[None]:
        """Fail only this test namespace's Kubernetes reads, then restore them."""
        with self.cluster_api.outage(self.ns):
            yield

    # ---- seeds -------------------------------------------------------------

    def seed_run(self, **kwargs) -> Path:
        """Thin wrapper over :func:`seed_run` with a default ``ns``."""
        kwargs.setdefault("ns", self.ns)
        return seed_run(self.results_dir, **kwargs)

    def seed_sweep_aggregate(self, **kwargs) -> Path:
        kwargs.setdefault("ns", self.ns)
        return seed_sweep_aggregate(self.results_dir, **kwargs)

    def seed_results_ready(self, run: Path) -> None:
        seed_results_ready(run)

    def clear_all_seeded_data(self) -> None:
        """Remove every namespace directory under ``results_dir``.

        Use this before a Dashboard / list-page test that needs a clean slate —
        ``results_dir`` is session-scoped, so seeded data from earlier tests
        leaks into list-endpoint responses by default. The runs-index SQLite
        and any non-namespace top-level files are left alone.
        """
        if not self.results_dir.exists():
            return
        for child in self.results_dir.iterdir():
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)

    # ---- navigation helpers ------------------------------------------------

    def goto(self, hash_path: str, *, timeout_ms: int = 15_000) -> Page:
        """Navigate to ``<base_url>/#<hash_path>`` and wait for networkidle."""
        url = f"{self.base_url}/#{hash_path}"
        self.page.goto(url, wait_until="networkidle", timeout=timeout_ms)
        return self.page

    def goto_job_detail(self, ns: str, name: str, *, epoch: str | None = None) -> Page:
        from urllib.parse import quote

        path = f"/jobs/{quote(ns)}/{quote(name)}"
        if epoch is not None:
            path += f"/runs/{quote(epoch)}"
        return self.goto(path)

    def goto_sweep_detail(
        self, ns: str, name: str, *, epoch: str | None = None
    ) -> Page:
        from urllib.parse import quote

        path = f"/sweeps/{quote(ns)}/{quote(name)}"
        if epoch is not None:
            path += f"/runs/{quote(epoch)}"
        return self.goto(path)

    def goto_jobs_list(self) -> Page:
        return self.goto("/jobs")

    def goto_sweeps_list(self) -> Page:
        return self.goto("/sweeps")

    def goto_dashboard(self) -> Page:
        return self.goto("/")

    # ---- API helpers (synchronous so tests don't await) --------------------

    def api_get(self, path: str, *, timeout: float = 5.0) -> tuple[int, bytes]:
        """Issue a GET against the live results server and return (status, body)."""
        url = f"{self.base_url}{path}"
        try:
            with _urlopen_local(url, timeout=timeout) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    # ---- assertion shortcuts ----------------------------------------------

    def assert_no_unreachable_banner(self) -> None:
        """Fail loudly if the SPA shows 'Operator API unreachable'."""
        body = self.page.locator("body").inner_text(timeout=5_000)
        assert "Operator API unreachable" not in body, (
            f"SPA stalled on 'Operator API unreachable' banner.\n\n"
            f"--- body text ---\n{body[:2000]}"
        )

    def assert_no_console_errors(
        self, *, allow_substrings: tuple[str, ...] = ()
    ) -> None:
        """Fail if the browser logged any console.error since page setup.

        ``allow_substrings`` filters out known-noisy errors per test (e.g.
        "Failed to load resource: ... 404" when a test intentionally seeds
        only partial data and the UI requests an optional endpoint).
        """
        unexpected = [
            e for e in self.console_errors if not any(s in e for s in allow_substrings)
        ]
        assert not unexpected, "Unexpected console errors:\n  " + "\n  ".join(
            unexpected
        )


@pytest.fixture
def harness(
    _operator_server: _ServerHandle, _browser: Browser, request: pytest.FixtureRequest
) -> Iterator[Harness]:
    """Per-test Playwright + native results-server handle. See :class:`Harness`."""
    context = _browser.new_context(viewport={"width": 1600, "height": 1000})
    page = context.new_page()

    console_errors: list[str] = []
    bad_responses: list[str] = []

    page.on(
        "console",
        lambda msg: (
            console_errors.append(f"[{msg.type}] {msg.text}")
            if msg.type in ("error",)
            else None
        ),
    )
    page.on(
        "pageerror",
        lambda exc: console_errors.append(f"[pageerror] {exc}"),
    )

    def _on_response(resp):
        if resp.status >= 400:
            bad_responses.append(f"{resp.status} {resp.request.method} {resp.url}")

    page.on("response", _on_response)

    # Unique ns per test — node-id has good entropy + reproducibility.
    test_tag = uuid.uuid5(uuid.NAMESPACE_URL, request.node.nodeid).hex[:12]
    ns = f"ns-{test_tag}"

    h = Harness(
        page=page,
        results_dir=_operator_server.results_dir,
        ns=ns,
        base_url=_operator_server.base_url,
        console_errors=console_errors,
        bad_responses=bad_responses,
        cluster_api=_operator_server.cluster_api,
    )
    try:
        yield h
    finally:
        context.close()
