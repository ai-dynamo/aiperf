// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The in-cluster AIPerf operator's results-browser SPA bundle.
//!
//! The results server serves this SPA at `/` after every API router, so `/`
//! serves the entry page and every bundle asset resolves by exact path. The
//! native `--kube-results-server` role serves the bundle from this map.
//! Like the dashboard asset map, this is an explicit compile-time
//! list: the server must never derive a filesystem path from a browser
//! request.
//!
//! The bundle source of truth is the `kube` crate's `assets/operator-ui/` —
//! the same tree the local development proxy serves —
//! so the served bundle and the checked-in sources can never drift into two
//! different SPAs.
//!
//! Maintenance: when `assets/operator-ui/` gains or loses a
//! file, add or remove the matching entry here. The
//! `asset_map_matches_the_operator_ui_directory` test below walks the
//! directory and fails on drift, and `include_bytes!` fails the build for a
//! listed-but-missing file, so the map can never point at an absent file.

/// One embedded operator UI asset.
pub struct OperatorUiAsset {
    /// Request path below the serving root (for example `lib/api.js`).
    pub path: &'static str,
    /// The exact `Content-Type` the asset is served with.
    pub content_type: &'static str,
    /// The embedded bytes.
    pub bytes: &'static [u8],
}

/// The JavaScript content type used by every script asset.
const JAVASCRIPT: &str = "application/javascript; charset=utf-8";

// Keep this list sorted by path: app.js, components/*, index.html, lib/*,
// pages/*, style.css, vendor/*.
pub const OPERATOR_UI_ASSETS: &[OperatorUiAsset] = &[
    OperatorUiAsset {
        path: "app.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/app.js"),
    },
    OperatorUiAsset {
        path: "components/artifacts-card.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/artifacts-card.js"),
    },
    OperatorUiAsset {
        path: "components/breadcrumb.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/breadcrumb.js"),
    },
    OperatorUiAsset {
        path: "components/cells-chart.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/cells-chart.js"),
    },
    OperatorUiAsset {
        path: "components/cells-table.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/cells-table.js"),
    },
    OperatorUiAsset {
        path: "components/chart-wrapper.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/chart-wrapper.js"),
    },
    OperatorUiAsset {
        path: "components/cluster-stats-banner.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/cluster-stats-banner.js"),
    },
    OperatorUiAsset {
        path: "components/command-palette.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/command-palette.js"),
    },
    OperatorUiAsset {
        path: "components/conditions-helpers.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/conditions-helpers.js"),
    },
    OperatorUiAsset {
        path: "components/conditions.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/conditions.js"),
    },
    OperatorUiAsset {
        path: "components/diagnostics-conditions-tab.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/diagnostics-conditions-tab.js"),
    },
    OperatorUiAsset {
        path: "components/diagnostics-events-tab.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/diagnostics-events-tab.js"),
    },
    OperatorUiAsset {
        path: "components/diagnostics-logs-tab.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/diagnostics-logs-tab.js"),
    },
    OperatorUiAsset {
        path: "components/diagnostics-panel.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/diagnostics-panel.js"),
    },
    OperatorUiAsset {
        path: "components/diagnostics-pods-tab.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/diagnostics-pods-tab.js"),
    },
    OperatorUiAsset {
        path: "components/epoch-selector.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/epoch-selector.js"),
    },
    OperatorUiAsset {
        path: "components/freshness.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/freshness.js"),
    },
    OperatorUiAsset {
        path: "components/job-table.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/job-table.js"),
    },
    OperatorUiAsset {
        path: "components/kpi-card-tone.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/kpi-card-tone.js"),
    },
    OperatorUiAsset {
        path: "components/kpi-card.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/kpi-card.js"),
    },
    OperatorUiAsset {
        path: "components/latency-timeline-chart.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/latency-timeline-chart.js"),
    },
    OperatorUiAsset {
        path: "components/live-variations-card.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/live-variations-card.js"),
    },
    OperatorUiAsset {
        path: "components/live-variations-helpers.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/live-variations-helpers.js"),
    },
    OperatorUiAsset {
        path: "components/log-strip.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/log-strip.js"),
    },
    OperatorUiAsset {
        path: "components/metric-selector.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/metric-selector.js"),
    },
    OperatorUiAsset {
        path: "components/panel.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/panel.js"),
    },
    OperatorUiAsset {
        path: "components/phase-bar.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/phase-bar.js"),
    },
    OperatorUiAsset {
        path: "components/pills.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/pills.js"),
    },
    OperatorUiAsset {
        path: "components/pods-bar.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/pods-bar.js"),
    },
    OperatorUiAsset {
        path: "components/realtime-kpi-grid.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/realtime-kpi-grid.js"),
    },
    OperatorUiAsset {
        path: "components/record-processing.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/record-processing.js"),
    },
    OperatorUiAsset {
        path: "components/server-metrics/helpers.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/server-metrics/helpers.js"),
    },
    OperatorUiAsset {
        path: "components/server-metrics/index.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/server-metrics/index.js"),
    },
    OperatorUiAsset {
        path: "components/sparkline.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/sparkline.js"),
    },
    OperatorUiAsset {
        path: "components/spinner.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/spinner.js"),
    },
    OperatorUiAsset {
        path: "components/sweep-live-trial-board.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/sweep-live-trial-board.js"),
    },
    OperatorUiAsset {
        path: "components/sweep-winner-summary-helpers.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!(
            "../../assets/operator-ui/components/sweep-winner-summary-helpers.js"
        ),
    },
    OperatorUiAsset {
        path: "components/sweep-winner-summary.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/sweep-winner-summary.js"),
    },
    OperatorUiAsset {
        path: "components/time.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/time.js"),
    },
    OperatorUiAsset {
        path: "components/token-modal.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/token-modal.js"),
    },
    OperatorUiAsset {
        path: "components/top-nav.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/top-nav.js"),
    },
    OperatorUiAsset {
        path: "components/variations-chart.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/variations-chart.js"),
    },
    OperatorUiAsset {
        path: "components/variations-pareto.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/variations-pareto.js"),
    },
    OperatorUiAsset {
        path: "components/variations-table.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/variations-table.js"),
    },
    OperatorUiAsset {
        path: "components/yaml-editor.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/components/yaml-editor.js"),
    },
    OperatorUiAsset {
        path: "index.html",
        content_type: "text/html; charset=utf-8",
        bytes: include_bytes!("../../assets/operator-ui/index.html"),
    },
    OperatorUiAsset {
        path: "lib/api.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/lib/api.js"),
    },
    OperatorUiAsset {
        path: "lib/base-path.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/lib/base-path.js"),
    },
    OperatorUiAsset {
        path: "lib/config-redaction.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/lib/config-redaction.js"),
    },
    OperatorUiAsset {
        path: "lib/format.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/lib/format.js"),
    },
    OperatorUiAsset {
        path: "lib/job-ws.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/lib/job-ws.js"),
    },
    OperatorUiAsset {
        path: "lib/router.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/lib/router.js"),
    },
    OperatorUiAsset {
        path: "lib/run-selector.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/lib/run-selector.js"),
    },
    OperatorUiAsset {
        path: "lib/state.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/lib/state.js"),
    },
    OperatorUiAsset {
        path: "lib/theme-switch.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/lib/theme-switch.js"),
    },
    OperatorUiAsset {
        path: "lib/theme.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/lib/theme.js"),
    },
    OperatorUiAsset {
        path: "lib/typography.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/lib/typography.js"),
    },
    OperatorUiAsset {
        path: "pages/compare-epochs.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/pages/compare-epochs.js"),
    },
    OperatorUiAsset {
        path: "pages/compare-filters.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/pages/compare-filters.js"),
    },
    OperatorUiAsset {
        path: "pages/compare.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/pages/compare.js"),
    },
    OperatorUiAsset {
        path: "pages/dashboard-helpers.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/pages/dashboard-helpers.js"),
    },
    OperatorUiAsset {
        path: "pages/dashboard.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/pages/dashboard.js"),
    },
    OperatorUiAsset {
        path: "pages/history.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/pages/history.js"),
    },
    OperatorUiAsset {
        path: "pages/job-detail-state.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/pages/job-detail-state.js"),
    },
    OperatorUiAsset {
        path: "pages/job-detail.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/pages/job-detail.js"),
    },
    OperatorUiAsset {
        path: "pages/jobs.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/pages/jobs.js"),
    },
    OperatorUiAsset {
        path: "pages/leaderboard.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/pages/leaderboard.js"),
    },
    OperatorUiAsset {
        path: "pages/sweep-detail-helpers.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/pages/sweep-detail-helpers.js"),
    },
    OperatorUiAsset {
        path: "pages/sweep-detail.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/pages/sweep-detail.js"),
    },
    OperatorUiAsset {
        path: "pages/sweeps.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/pages/sweeps.js"),
    },
    OperatorUiAsset {
        path: "style.css",
        content_type: "text/css; charset=utf-8",
        bytes: include_bytes!("../../assets/operator-ui/style.css"),
    },
    OperatorUiAsset {
        path: "vendor/chart.umd.min.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/vendor/chart.umd.min.js"),
    },
    OperatorUiAsset {
        path: "vendor/htm-preact.mjs",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/vendor/htm-preact.mjs"),
    },
    OperatorUiAsset {
        path: "vendor/htm.mjs",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/vendor/htm.mjs"),
    },
    OperatorUiAsset {
        path: "vendor/preact-hooks.mjs",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/vendor/preact-hooks.mjs"),
    },
    OperatorUiAsset {
        path: "vendor/preact.mjs",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/vendor/preact.mjs"),
    },
    OperatorUiAsset {
        path: "vendor/signals-core.mjs",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/vendor/signals-core.mjs"),
    },
    OperatorUiAsset {
        path: "vendor/signals.mjs",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/operator-ui/vendor/signals.mjs"),
    },
];

/// Finds an asset by its exact request path below the serving root.
#[must_use]
pub fn find_asset(path: &str) -> Option<&'static OperatorUiAsset> {
    OPERATOR_UI_ASSETS.iter().find(|asset| asset.path == path)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::path::{Component, Path};

    use super::*;

    /// Every file under `assets/operator-ui/` is served, and
    /// every served path exists on disk. This test is the drift tripwire that
    /// keeps the compile-time map in step with the bundle.
    #[test]
    fn asset_map_matches_the_operator_ui_directory() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/operator-ui");
        let mut on_disk = BTreeSet::new();
        let mut pending = vec![root.clone()];
        while let Some(directory) = pending.pop() {
            for entry in std::fs::read_dir(&directory)
                .unwrap_or_else(|error| panic!("read {}: {error}", directory.display()))
            {
                let path = entry.expect("directory entry").path();
                if path.is_dir() {
                    pending.push(path);
                } else {
                    let relative = path.strip_prefix(&root).expect("below the asset root");
                    let served = relative
                        .components()
                        .map(|component| match component {
                            Component::Normal(part) => {
                                part.to_str().expect("asset names are UTF-8").to_owned()
                            }
                            other => panic!("unexpected asset path component {other:?}"),
                        })
                        .collect::<Vec<_>>()
                        .join("/");
                    on_disk.insert(served);
                }
            }
        }
        let served: BTreeSet<&str> = OPERATOR_UI_ASSETS.iter().map(|asset| asset.path).collect();
        let missing_from_map: Vec<_> = on_disk
            .iter()
            .filter(|path| !served.contains(path.as_str()))
            .collect();
        let missing_on_disk: Vec<_> = served
            .iter()
            .filter(|path| !on_disk.contains(**path))
            .collect();
        assert!(
            missing_from_map.is_empty() && missing_on_disk.is_empty(),
            "operator UI asset map drift: not served {missing_from_map:?}; listed but absent {missing_on_disk:?}"
        );
    }

    #[test]
    fn every_served_asset_has_a_content_type_and_bytes() {
        for asset in OPERATOR_UI_ASSETS {
            assert!(!asset.path.is_empty() && !asset.path.starts_with('/'));
            assert!(asset.content_type.contains("; charset=utf-8"));
            assert!(!asset.bytes.is_empty(), "{} embeds no bytes", asset.path);
        }
    }

    #[test]
    fn the_entry_page_is_the_operator_ui() {
        let index = find_asset("index.html").expect("index.html is embedded");
        let html = std::str::from_utf8(index.bytes).expect("index.html is UTF-8");
        assert!(
            html.contains("<title>AIPerf Kubernetes Operator</title>"),
            "the embedded entry page is the operator UI, not another SPA"
        );
    }
}
