// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Official installer proof over actual Docker and public package egress.

use crate::capture::{run_config::ExternalAgentProvider, shell::shell_quote};
use aiperf_eval::execution::environment::provider_setup::installer_probe::{
    executable, parse_version,
};
use aiperf_eval::execution::environment::provider_setup::{dependencies, installer, path_setup};

#[test]
#[ignore = "requires Docker, stock Alpine/Debian images and public installer egress"]
fn official_provider_installers_work_on_stock_images() {
    struct Container(String);
    impl Drop for Container {
        fn drop(&mut self) {
            let _ = std::process::Command::new("docker")
                .args(["rm", "-f", &self.0])
                .output();
        }
    }
    for image in ["alpine:3.20", "debian:bookworm-slim"] {
        for provider in [
            ExternalAgentProvider::ClaudeCode,
            ExternalAgentProvider::Codex,
        ] {
            let name = format!(
                "provider-install-{}-{}-{}",
                std::process::id(),
                provider.name(),
                image.split(':').next().unwrap()
            );
            let _container = Container(name.clone());
            let install = installer(provider, None, false);
            let probe = format!("{}{} --version", path_setup(provider), executable(provider));
            let script = format!(
                "sh -c {} && bash -c {} && printf '\\nAIPERF_INSTALLED_VERSION\\n' && /bin/sh -c {}",
                shell_quote(&dependencies(provider)),
                shell_quote(&install),
                shell_quote(&probe)
            );
            let started = std::time::Instant::now();
            let output = std::process::Command::new("docker")
                .args([
                    "run",
                    "--rm",
                    "--name",
                    &name,
                    "--network",
                    "bridge",
                    "--entrypoint",
                    "/bin/sh",
                    image,
                    "-c",
                    &script,
                ])
                .output()
                .expect("Docker installer smoke");
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            eprintln!(
                "{image} {}: stdout={stdout}\nstderr={stderr}",
                provider.name()
            );
            assert!(
                output.status.success(),
                "{image} {} installer failed",
                provider.name()
            );
            let version = stdout
                .rsplit_once("AIPERF_INSTALLED_VERSION\n")
                .and_then(|(_, value)| parse_version(provider, value));
            assert!(version.is_some(), "fresh-shell version probe failed");
            eprintln!(
                "AIPERF-INSTALL-SMOKE image={image} provider={} version={} wall_seconds={:.3}",
                provider.name(),
                version.unwrap(),
                started.elapsed().as_secs_f64()
            );
        }
    }
}
