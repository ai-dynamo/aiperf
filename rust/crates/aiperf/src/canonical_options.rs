// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Command-surface canonical option owners: the leaf commands outside
//! `profile` (`commands`, `config_leaves`, `kube_leaves`) and the surfaces
//! layered over the profile one (`kube`).
//!
//! These owners declare their options in `canonical_options!` blocks exactly
//! like the profile-surface owners in `aiperf_workloads::resolve::options::canonical_options`,
//! but their value parsers belong to the commands that consume them, so they
//! stay with those commands.

pub(crate) mod commands;
pub(crate) mod config_leaves;
#[cfg(feature = "kube")]
pub(crate) mod kube;
#[cfg(feature = "kube")]
pub(crate) mod kube_leaves;

/// Every declared command surface outside `profile` (the `kube`/`config`
/// leaves and the standalone commands) with its invocation path, in the
/// order the CLI reference documents them.
pub(crate) fn command_leaf_surfaces() -> Vec<(&'static str, clap::Command)> {
    macro_rules! surfaces {
        ($($path:literal => $args:ty),* $(,)?) => {
            vec![$((
                $path,
                $crate::command_line::build_command(
                    clap::Command::new($path),
                    &<$args as aiperf_core::config::authoring::cli::CanonicalCliArgs>::FRAGMENT,
                ),
            )),*]
        };
    }
    // Only a `kube` build declares the kube leaves; the order is unchanged.
    let mut declared = Vec::new();
    #[cfg(feature = "kube")]
    declared.extend(surfaces![
        "aiperf kube init" => kube_leaves::CanonicalKubeInitArgs,
        "aiperf kube validate" => kube_leaves::CanonicalKubeValidateArgs,
        "aiperf kube show" => kube_leaves::CanonicalKubeShowArgs,
        "aiperf kube sweep" => kube_leaves::CanonicalKubeSweepArgs,
        "aiperf kube list" => kube_leaves::CanonicalKubeListArgs,
        "aiperf kube cancel" => kube_leaves::CanonicalKubeCancelArgs,
        "aiperf kube delete" => kube_leaves::CanonicalKubeDeleteArgs,
        "aiperf kube cleanup" => kube_leaves::CanonicalKubeCleanupArgs,
        "aiperf kube shutdown" => kube_leaves::CanonicalKubeShutdownArgs,
        "aiperf kube logs" => kube_leaves::CanonicalKubeLogsArgs,
        "aiperf kube attach" => kube_leaves::CanonicalKubeAttachArgs,
        "aiperf kube results" => kube_leaves::CanonicalKubeResultsArgs,
        "aiperf kube results list-runs" => kube_leaves::CanonicalKubeResultsListRunsArgs,
        "aiperf kube preflight" => kube_leaves::CanonicalKubePreflightArgs,
        "aiperf kube debug" => kube_leaves::CanonicalKubeDebugArgs,
        "aiperf kube dashboard" => kube_leaves::CanonicalKubeDashboardArgs,
    ]);
    declared.extend(surfaces![
        "aiperf config init" => config_leaves::CanonicalConfigInitArgs,
        "aiperf config validate" => config_leaves::CanonicalConfigValidateArgs,
        "aiperf config expand" => config_leaves::CanonicalConfigExpandArgs,
        "aiperf chat" => commands::CanonicalChatArgs,
        "aiperf synthesize" => crate::tools::canonical_options::CanonicalSynthesizeArgs,
        "aiperf speed-bench-report" => commands::CanonicalSpeedBenchReportArgs,
        "aiperf analyze-trace" => commands::CanonicalAnalyzeTraceArgs,
        "aiperf compare" => commands::CanonicalCompareArgs,
        "aiperf validate" => crate::tools::canonical_options::CanonicalValidateArgs,
        "aiperf metrics list" => commands::CanonicalMetricsListArgs,
        "aiperf metrics describe" => commands::CanonicalMetricsDescribeArgs,
        "aiperf plugins list" => commands::CanonicalPluginsListArgs,
    ]);
    #[cfg(feature = "eval-kubernetes")]
    declared.extend(crate::kube::eval_command_surfaces());
    declared
}

#[cfg(all(test, feature = "kube"))]
mod tests {
    /// Every dispatched `aiperf kube` leaf except the profile-surface leaves
    /// and the leaves this build refuses by name parses a declared surface.
    #[test]
    fn every_kube_leaf_has_a_declared_surface() {
        let declared: Vec<&str> = super::command_leaf_surfaces()
            .into_iter()
            .map(|(path, _)| path)
            .collect();
        for (leaf, _) in crate::kube::LEAVES {
            if matches!(*leaf, "profile" | "generate")
                || crate::kube::BUILD_UNAVAILABLE_LEAVES.contains(leaf)
            {
                continue;
            }
            let path = format!("aiperf kube {leaf}");
            assert!(
                declared.contains(&path.as_str()),
                "kube leaf `{leaf}` has no declared surface"
            );
        }
    }
}
