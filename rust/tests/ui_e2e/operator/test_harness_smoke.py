# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Smoke tests proving the operator-UI Playwright harness works.

These cover the happy paths so harness breakage shows up here, separate
from the adversarial files that intentionally break things.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tests.ui_e2e.operator.conftest import Harness


def test_api_outage_does_not_hide_behind_existing_archive(harness: Harness) -> None:
    """A Kubernetes error must not turn an existing archive into false success."""
    from tests.ui_e2e.operator.conftest import good_summary

    harness.seed_run(
        name="api-outage", epoch="1714069323", summary=good_summary(), is_latest=True
    )
    path = f"/api/v1/jobs/{harness.ns}/api-outage"
    status, raw = harness.api_get(path)
    assert status == 200, (status, raw)
    assert json.loads(raw)["job"]["source"] == "archived"

    with harness.api_outage():
        status, raw = harness.api_get(path)
        assert status == 503, (status, raw)
        assert "job" not in json.loads(raw)

    status, raw = harness.api_get(path)
    assert status == 200, (status, raw)
    assert json.loads(raw)["job"]["source"] == "archived"


def test_smoke_dashboard_renders(harness):
    """Bare dashboard route loads without 'Operator API unreachable'."""
    page = harness.goto_dashboard()
    body = page.locator("body").inner_text()
    assert "AIPerf" in body and "OPERATOR" in body, body[:500]
    harness.assert_no_unreachable_banner()


def test_smoke_startup_respects_strict_csp(harness):
    """The native policy permits startup without remote fonts or inline code."""
    page = harness.page
    response = page.goto(f"{harness.base_url}/#/", wait_until="networkidle")
    assert response is not None
    csp = response.header_value("content-security-policy")
    assert csp is not None
    directives = {
        parts[0]: parts[1:]
        for directive in csp.split(";")
        if (parts := directive.split())
    }
    assert directives["default-src"] == ["'self'"]
    assert directives["style-src"] == ["'self'", "'unsafe-inline'"]
    assert "'self'" in directives["script-src"]
    assert all(
        source == "'self'" or source.startswith("'sha256-")
        for source in directives["script-src"]
    )
    page.wait_for_selector("[data-testid=page-dashboard]")
    assert page.locator("html").get_attribute("data-theme") == "dark"
    harness.assert_no_console_errors()


def test_smoke_jobs_list_renders_empty(harness):
    """Jobs list with no seeded data renders an empty state, not an error."""
    page = harness.goto_jobs_list()
    body = page.locator("body").inner_text()
    assert "Jobs" in body
    harness.assert_no_unreachable_banner()


def test_smoke_archived_run_renders(harness):
    """Seeded successful run shows up at /jobs/<ns>/<name>/runs/<epoch>."""
    from tests.ui_e2e.operator.conftest import good_summary

    harness.seed_run(
        name="happy-job",
        epoch="1714069323",
        summary=good_summary(throughput_rps=42.5, model="m"),
        is_latest=True,
    )
    page = harness.goto_job_detail(harness.ns, "happy-job", epoch="1714069323")
    harness.assert_no_unreachable_banner()
    body = page.locator("body").inner_text()
    assert "happy-job" in body
    assert "1714069323" in body


def test_smoke_no_summary_epoch_renders_archived_stub(harness):
    """An epoch dir with no summary must NOT 404 the run-detail page."""
    harness.seed_run(name="partial-job", epoch="1714069323", summary=None)
    page = harness.goto_job_detail(harness.ns, "partial-job", epoch="1714069323")
    harness.assert_no_unreachable_banner()
    body = page.locator("body").inner_text()
    assert "partial-job" in body
    # The ``archived_stub`` phase is ``Unknown``, not ``Archived``:
    # ``Archived`` is the placeholder for a run WITH a summary, and a
    # summary-less epoch is a stub.
    assert "Unknown" in body  # archived stub phase


def test_smoke_api_get_works(harness):
    """``harness.api_get`` round-trips against the live results server."""
    status, body = harness.api_get(
        f"/api/v1/jobs/{harness.ns}/does-not-exist?epoch=1714069323"
    )
    assert status == 404, (status, body[:200])


def test_smoke_native_server_serves_seeded_jobs_from_disk(harness):
    """The native direct-results server serves ``/api/v1/jobs`` from the
    seeded results directory against a reachable empty API.

    This is the harness's core contract: a run written to
    ``<results_dir>/<ns>/<name>/<epoch>/`` (plus the ready marker) shows up in
    the list as an archived row, and its detail projection resolves.
    """
    import json

    from tests.ui_e2e.operator.conftest import good_summary

    harness.seed_run(
        name="disk-job",
        epoch="1714069323",
        summary=good_summary(throughput_rps=7.5),
        is_latest=True,
    )
    status, raw = harness.api_get("/api/v1/jobs")
    assert status == 200, (status, raw[:200])
    jobs = json.loads(raw)["jobs"]
    entry = next(
        (j for j in jobs if j["namespace"] == harness.ns and j["name"] == "disk-job"),
        None,
    )
    assert entry is not None, jobs
    assert entry["source"] == "archived", entry

    status, raw = harness.api_get(
        f"/api/v1/jobs/{harness.ns}/disk-job?epoch=1714069323"
    )
    assert status == 200, (status, raw[:200])
    assert json.loads(raw)["job"]["source"] == "archived"
