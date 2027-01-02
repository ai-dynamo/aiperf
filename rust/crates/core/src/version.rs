// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native build identity shared by every artifact producer.

/// The native AIPerf release version. Nightly builds stamp
/// `AIPERF_BUILD_VERSION`; ordinary Cargo builds use the package version.
pub const VERSION: &str = match option_env!("AIPERF_BUILD_VERSION") {
    Some(version) => version,
    None => env!("CARGO_PKG_VERSION"),
};

#[cfg(test)]
mod tests {
    #[test]
    fn version_is_nonempty() {
        assert!(!super::VERSION.is_empty());
    }
}
