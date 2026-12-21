// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Shared, statically linked task command authority used by container providers.

/// Static Linux command supervisor, or an empty marker on unsupported builds.
/// Providers must refuse command admission when the helper is unavailable.
pub const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/command-authority"));

/// Compiler selected by Cargo for source-level helper regression tests.
#[cfg(any(test, feature = "test-util"))]
pub const BUILD_RUSTC: &str = env!("AIPERF_EVAL_BUILD_RUSTC");

/// Source location for compiling the standalone helper's unit tests.
#[cfg(any(test, feature = "test-util"))]
pub const SOURCE_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/command-authority/main.rs");

#[cfg(all(test, aiperf_command_authority_native))]
mod tests {
    /// The build-time requirement is preserved in the library's embedded bytes.
    #[test]
    fn native_linux_build_embeds_the_command_authority() {
        assert!(
            !super::BYTES.is_empty(),
            "this native Linux build embeds no command authority; read the build \
             script's `static command-authority helper unavailable` diagnostic and \
             install the static C runtime (for example glibc-static) it needs"
        );
        assert_eq!(&super::BYTES[..4], b"\x7fELF");
    }
}
