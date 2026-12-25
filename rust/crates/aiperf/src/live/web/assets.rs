// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The compile-time dashboard asset map shared by every serving component.
//!
//! The dashboard is intentionally an explicit compile-time asset map: a server
//! must never derive a filesystem path from a browser request. Both the local
//! live web server (`crate::live::web`) and the in-cluster dashboard role
//! (`crate::kube::roles`) serve these exact bytes, so the two surfaces cannot
//! drift apart.
//!
//! Maintenance: when the dashboard asset directory gains or loses a file, add
//! or remove the matching entry here. The `asset_map_matches_the_dashboard
//! _directory` test below walks the directory and fails on drift, and
//! `include_bytes!` fails the build for a listed-but-missing file, so the map
//! can never point at an absent file.

/// One embedded dashboard asset.
pub(crate) struct DashboardAsset {
    /// Request path below the serving root (for example `lib/ws.js`).
    pub(crate) path: &'static str,
    /// The exact `Content-Type` the asset is served with.
    pub(crate) content_type: &'static str,
    /// The embedded bytes.
    pub(crate) bytes: &'static [u8],
}

/// The JavaScript content type used by every script asset.
const JAVASCRIPT: &str = "application/javascript; charset=utf-8";

// Keep this list sorted by path: components/*, index.html, lib/*, style.css,
// vendor/*.
pub(crate) const DASHBOARD_ASSETS: &[DashboardAsset] = &[
    DashboardAsset {
        path: "app.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/app.js"),
    },
    DashboardAsset {
        path: "components/cells-chart.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/cells-chart.js"),
    },
    DashboardAsset {
        path: "components/cells-table.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/cells-table.js"),
    },
    DashboardAsset {
        path: "components/chart-wrapper.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/chart-wrapper.js"),
    },
    DashboardAsset {
        path: "components/config-bar.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/config-bar.js"),
    },
    DashboardAsset {
        path: "components/full-metrics-table.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/full-metrics-table.js"),
    },
    DashboardAsset {
        path: "components/gpu-telemetry.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/gpu-telemetry.js"),
    },
    DashboardAsset {
        path: "components/hero-strip.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/hero-strip.js"),
    },
    DashboardAsset {
        path: "components/kpi-card-tone.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/kpi-card-tone.js"),
    },
    DashboardAsset {
        path: "components/kpi-card.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/kpi-card.js"),
    },
    DashboardAsset {
        path: "components/live-variations-card.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/live-variations-card.js"),
    },
    DashboardAsset {
        path: "components/live-variations-helpers.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/live-variations-helpers.js"),
    },
    DashboardAsset {
        path: "components/log-pane.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/log-pane.js"),
    },
    DashboardAsset {
        path: "components/phase-cards.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/phase-cards.js"),
    },
    DashboardAsset {
        path: "components/pills.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/pills.js"),
    },
    DashboardAsset {
        path: "components/realtime-metrics.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/realtime-metrics.js"),
    },
    DashboardAsset {
        path: "components/server-metrics.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/server-metrics.js"),
    },
    DashboardAsset {
        path: "components/sparkline.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/sparkline.js"),
    },
    DashboardAsset {
        path: "components/spinner.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/spinner.js"),
    },
    DashboardAsset {
        path: "components/status-bar.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/status-bar.js"),
    },
    DashboardAsset {
        path: "components/sweep-format.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/sweep-format.js"),
    },
    DashboardAsset {
        path: "components/sweep-live-trial-board.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/sweep-live-trial-board.js"),
    },
    DashboardAsset {
        path: "components/sweep-trial-table.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/sweep-trial-table.js"),
    },
    DashboardAsset {
        path: "components/sweep-winner-summary-helpers.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!(
            "../../../assets/dashboard/components/sweep-winner-summary-helpers.js"
        ),
    },
    DashboardAsset {
        path: "components/sweep-winner-summary.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/sweep-winner-summary.js"),
    },
    DashboardAsset {
        path: "components/theme.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/theme.js"),
    },
    DashboardAsset {
        path: "components/throughput-latency-chart.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/throughput-latency-chart.js"),
    },
    DashboardAsset {
        path: "components/time.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/time.js"),
    },
    DashboardAsset {
        path: "components/typography.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/typography.js"),
    },
    DashboardAsset {
        path: "components/variations-chart.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/variations-chart.js"),
    },
    DashboardAsset {
        path: "components/variations-pareto.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/variations-pareto.js"),
    },
    DashboardAsset {
        path: "components/variations-table.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/variations-table.js"),
    },
    DashboardAsset {
        path: "components/worker-table.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/components/worker-table.js"),
    },
    DashboardAsset {
        path: "index.html",
        content_type: "text/html; charset=utf-8",
        bytes: include_bytes!("../../../assets/dashboard/index.html"),
    },
    DashboardAsset {
        path: "lib/api.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/lib/api.js"),
    },
    DashboardAsset {
        path: "lib/format.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/lib/format.js"),
    },
    DashboardAsset {
        path: "lib/state.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/lib/state.js"),
    },
    DashboardAsset {
        path: "lib/timeseries.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/lib/timeseries.js"),
    },
    DashboardAsset {
        path: "lib/ws-dispatch.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/lib/ws-dispatch.js"),
    },
    DashboardAsset {
        path: "lib/ws.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/lib/ws.js"),
    },
    DashboardAsset {
        path: "pages/subject-picker.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/pages/subject-picker.js"),
    },
    DashboardAsset {
        path: "pages/sweep-detail-helpers.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/pages/sweep-detail-helpers.js"),
    },
    DashboardAsset {
        path: "pages/sweep-detail-pure.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/pages/sweep-detail-pure.js"),
    },
    DashboardAsset {
        path: "pages/sweep-detail.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/pages/sweep-detail.js"),
    },
    DashboardAsset {
        path: "pages/sweep-projection.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/pages/sweep-projection.js"),
    },
    DashboardAsset {
        path: "style.css",
        content_type: "text/css; charset=utf-8",
        bytes: include_bytes!("../../../assets/dashboard/style.css"),
    },
    DashboardAsset {
        path: "vendor/chart.umd.min.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/vendor/chart.umd.min.js"),
    },
    DashboardAsset {
        path: "vendor/htm-preact.mjs",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/vendor/htm-preact.mjs"),
    },
    DashboardAsset {
        path: "vendor/htm.mjs",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/vendor/htm.mjs"),
    },
    DashboardAsset {
        path: "vendor/preact-hooks.mjs",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/vendor/preact-hooks.mjs"),
    },
    DashboardAsset {
        path: "vendor/preact.mjs",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/vendor/preact.mjs"),
    },
    DashboardAsset {
        path: "vendor/signals-core.mjs",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/vendor/signals-core.mjs"),
    },
    DashboardAsset {
        path: "vendor/signals.mjs",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../../assets/dashboard/vendor/signals.mjs"),
    },
];

/// Finds an asset by its exact request path below the serving root.
#[must_use]
pub(crate) fn find_asset(path: &str) -> Option<&'static DashboardAsset> {
    DASHBOARD_ASSETS.iter().find(|asset| asset.path == path)
}

/// The embedded SPA entry page.
#[must_use]
pub(crate) fn index_html() -> &'static [u8] {
    find_asset("index.html")
        .map(|asset| asset.bytes)
        .unwrap_or(b"<!DOCTYPE html><title>aiperf</title>index.html is not embedded")
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::path::{Component, Path};

    use super::*;

    /// Every file under `assets/dashboard/` is served, and every served path
    /// exists on disk. The browser owner may add or drop files while rewriting
    /// the projection client; this test is the drift tripwire that keeps the
    /// compile-time map in step.
    #[test]
    fn asset_map_matches_the_dashboard_directory() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/dashboard");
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
        let served: BTreeSet<&str> = DASHBOARD_ASSETS.iter().map(|asset| asset.path).collect();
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
            "dashboard asset map drift: not served {missing_from_map:?}; listed but absent {missing_on_disk:?}"
        );
    }

    #[test]
    fn every_served_asset_has_a_content_type_and_bytes() {
        for asset in DASHBOARD_ASSETS {
            assert!(!asset.path.is_empty() && !asset.path.starts_with('/'));
            assert!(asset.content_type.contains("; charset=utf-8"));
            assert!(!asset.bytes.is_empty(), "{} embeds no bytes", asset.path);
        }
    }
}
