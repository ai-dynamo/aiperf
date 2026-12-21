# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

HELPERS_PATH = (
    Path(__file__).resolve().parents[2]
    / "crates"
    / "kube"
    / "assets"
    / "operator-ui"
    / "components"
    / "server-metrics"
    / "helpers.js"
)


def _run_node(script: str) -> str:
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise AssertionError(result.stderr or result.stdout)
    return result.stdout.strip()


def test_normalize_server_metrics_flattens_live_cr_endpoint_summaries() -> None:
    script = f"""
        import {{ normalizeServerMetrics }} from {HELPERS_PATH.as_uri()!r};
        const normalized = normalizeServerMetrics({{
          endpoint_summaries: {{
            '192.0.2.1:9090': {{
              endpoint_url: 'http://192.0.2.1:9090/metrics',
              metrics: {{
                dynamo_frontend_requests: {{
                  type: 'counter',
                  series: [{{ labels: {{ component: 'frontend-a' }}, stats: {{ rate: 7 }} }}],
                }},
              }},
            }},
            '192.0.2.2:9090': {{
              endpoint_url: 'http://192.0.2.2:9090/metrics',
              metrics: {{
                dynamo_frontend_requests: {{
                  type: 'counter',
                  series: [{{ labels: {{ component: 'frontend-b' }}, stats: {{ rate: 11 }} }}],
                }},
              }},
            }},
          }},
        }});
        console.log(JSON.stringify({{
          configured: normalized.summary.endpoints_configured.length,
          successful: normalized.summary.endpoints_successful.length,
          series: normalized.metrics.dynamo_frontend_requests.series.map(s => [s.endpoint_url, s.stats.rate]),
        }}));
    """
    assert _run_node(script) == (
        '{"configured":2,"successful":2,'
        '"series":[["http://192.0.2.1:9090/metrics",7],'
        '["http://192.0.2.2:9090/metrics",11]]}'
    )


@pytest.mark.parametrize(
    "metric_name",
    ["__proto__", "constructor", "toString", "valueOf"],
)  # fmt: skip
def test_normalize_server_metrics_keeps_inherited_name_as_own_row(
    metric_name: str,
) -> None:
    # Peer JSON carries the name as an ordinary own key; parse it from text so
    # the test does not rely on the object-literal ``__proto__`` setter. The
    # last three names are inherited *functions*, so a truthiness guard skips
    # row creation and the next write throws.
    peer_json = (
        '{"endpoint_summaries":{"192.0.2.1:9090":{"endpoint_url":'
        '"http://192.0.2.1:9090/metrics","metrics":{'
        + json.dumps(metric_name)
        + ':{"type":"counter","series":[{"labels":{},"stats":{"rate":7}}]}}}}}'
    )
    script = f"""
        import {{ normalizeServerMetrics }} from {HELPERS_PATH.as_uri()!r};
        const peer = JSON.parse({peer_json!r});
        const normalized = normalizeServerMetrics(peer);
        const name = {metric_name!r};
        console.log(JSON.stringify({{
          keys: Object.keys(normalized.metrics),
          own: Object.hasOwn(normalized.metrics, name),
          series: normalized.metrics[name].series.map(
            s => [s.endpoint_url, s.stats.rate]
          ),
        }}));
    """
    assert _run_node(script) == (
        '{"keys":[' + json.dumps(metric_name) + '],"own":true,'
        '"series":[["http://192.0.2.1:9090/metrics",7]]}'
    )
