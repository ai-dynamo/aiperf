// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rayon's shared-pool width, resolved exactly as `rayon-core` resolves it.
//!
//! Two modules need the same answer: the load-timing recorder's thread census
//! ([`crate::dataset::dataset_timing`]) and the SPEED-Bench prepass cap
//! (`crate::dataset::public_formats`). `rayon-core` 1.13.0's
//! `Registry::get_num_threads` is the contract, and this module is its one
//! implementation, so a second caller cannot drift from it.
//!
//! The census must not *build* the pool to learn its width:
//! [`rayon::current_num_threads`] lazily constructs the global pool on first
//! call, which spawns one OS thread per core. Calling it from a measurement
//! path charges that thread-spawn cost to the thing being measured. Reading the
//! same inputs the default builder reads gives the same width without the
//! spawn.

use std::str::FromStr;

/// Rayon's process-wide worker cap.
///
/// @env type: usize
/// @env default: null
/// @env description: Third-party rayon cap on the shared worker pool's width. AIPerf reads it to report the pool width without building the pool, and the SPEED-Bench prepass folds it into its own pool ceiling so a dedicated pool never exceeds it. Parsed exactly as rayon parses it: a positive value wins, `0` selects the host CPU width without consulting `RAYON_RS_NUM_CPUS`, and an absent, non-numeric, non-Unicode, or not-the-whole-string value falls through to that deprecated variable.
pub const RAYON_NUM_THREADS_ENV: &str = "RAYON_NUM_THREADS";
/// Rayon's deprecated predecessor of [`RAYON_NUM_THREADS_ENV`]. Rayon still
/// honours it as a fallback, so every reader must resolve it the same way.
///
/// @env type: usize
/// @env default: null
/// @env description: Deprecated third-party predecessor of `RAYON_NUM_THREADS` that rayon still honours. AIPerf consults it only when `RAYON_NUM_THREADS` is absent, unparsable, or non-Unicode; an explicit `RAYON_NUM_THREADS=0` selects the host CPU width and ignores this variable, exactly as rayon does.
pub const RAYON_RS_NUM_CPUS_ENV: &str = "RAYON_RS_NUM_CPUS";

/// How `rayon-core` interprets one worker-width variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RayonEnvWidth {
    /// A positive width: rayon pins its shared pool to it.
    Pinned(usize),
    /// An explicit zero: rayon ignores the pin and uses the host default.
    Zero,
    /// Absent, unparsable, or not valid Unicode: rayon falls through.
    Unset,
}

/// Parse one width variable exactly as `rayon-core` does (`usize::from_str`
/// over the whole value, with no trimming).
#[must_use]
pub(crate) fn rayon_env_width(value: Option<&str>) -> RayonEnvWidth {
    match value.map(usize::from_str) {
        Some(Ok(0)) => RayonEnvWidth::Zero,
        Some(Ok(width)) => RayonEnvWidth::Pinned(width),
        Some(Err(_)) | None => RayonEnvWidth::Unset,
    }
}

/// The width rayon's shared pool actually uses, before this process's CPU
/// ceiling narrows it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RayonSharedWidth {
    /// The shared pool is pinned to this many workers.
    Pinned(usize),
    /// Rayon uses the host's CPU width.
    HostDefault,
}

/// Resolve rayon's shared-pool width with `rayon-core`'s exact precedence.
///
/// `rayon-core` (`Registry::get_num_threads`) reads `RAYON_NUM_THREADS` first:
/// a positive value wins; an explicit `0` selects the host default and returns
/// immediately, so it never consults the deprecated variable; an absent,
/// unparsable, or non-Unicode value falls through to `RAYON_RS_NUM_CPUS`, where
/// again only a positive value wins. Collapsing zero into "unset" would let a
/// deprecated pin override `RAYON_NUM_THREADS=0` and reverse the operator's
/// intent, so the three cases stay distinct.
#[must_use]
pub fn rayon_shared_width(primary: Option<&str>, deprecated: Option<&str>) -> RayonSharedWidth {
    match rayon_env_width(primary) {
        RayonEnvWidth::Pinned(width) => RayonSharedWidth::Pinned(width),
        // Rayon returns the host default here without reading the deprecated
        // variable at all, so a zero pin must not be narrowed by one.
        RayonEnvWidth::Zero => RayonSharedWidth::HostDefault,
        RayonEnvWidth::Unset => match rayon_env_width(deprecated) {
            RayonEnvWidth::Pinned(width) => RayonSharedWidth::Pinned(width),
            RayonEnvWidth::Zero | RayonEnvWidth::Unset => RayonSharedWidth::HostDefault,
        },
    }
}

/// [`rayon_shared_width`] over the process environment.
///
/// A non-Unicode value reads as unset here (`read_raw` reports it as an error),
/// which matches rayon: `env::var(...).ok()` discards it and falls through.
#[must_use]
pub fn rayon_shared_width_from_env() -> RayonSharedWidth {
    let primary = aiperf_core::env::read_raw(RAYON_NUM_THREADS_ENV)
        .ok()
        .flatten();
    let deprecated = aiperf_core::env::read_raw(RAYON_RS_NUM_CPUS_ENV)
        .ok()
        .flatten();
    rayon_shared_width(primary.as_deref(), deprecated.as_deref())
}

/// The host CPU width rayon falls back to.
fn host_default() -> usize {
    std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
}

/// `Registry::new` caps the resolved width at [`rayon::max_num_threads`].
fn capped(width: usize) -> usize {
    width.min(rayon::max_num_threads())
}

/// The width rayon's shared pool will have, read without building the pool.
///
/// This is the value [`rayon::current_num_threads`] would return once the pool
/// exists: the resolved pin (or the host default), capped at
/// [`rayon::max_num_threads`] exactly as `Registry::new` caps it. Product code
/// never installs a custom global pool, so this is the width the first real
/// parallel section will build.
#[must_use]
pub fn rayon_threads_observed() -> usize {
    let resolved = match rayon_shared_width_from_env() {
        RayonSharedWidth::Pinned(width) => width,
        RayonSharedWidth::HostDefault => host_default(),
    };
    capped(resolved)
}

#[cfg(test)]
mod tests {
    use super::{
        RayonEnvWidth, RayonSharedWidth, capped, rayon_env_width, rayon_shared_width,
        rayon_threads_observed,
    };

    #[test]
    fn a_positive_primary_pin_wins() {
        assert_eq!(
            rayon_shared_width(Some("8"), None),
            RayonSharedWidth::Pinned(8)
        );
    }

    #[test]
    fn whitespace_is_not_trimmed() {
        // `rayon-core` parses the whole value with `usize::from_str`, so a
        // padded value is unparsable and rayon uses the host default.
        assert_eq!(rayon_env_width(Some(" 8 ")), RayonEnvWidth::Unset);
        assert_eq!(
            rayon_shared_width(Some(" 8 "), None),
            RayonSharedWidth::HostDefault
        );
    }

    #[test]
    fn unset_and_unparsable_fall_through_to_the_host_default() {
        assert_eq!(
            rayon_shared_width(None, None),
            RayonSharedWidth::HostDefault
        );
        assert_eq!(
            rayon_shared_width(Some(""), None),
            RayonSharedWidth::HostDefault
        );
        assert_eq!(
            rayon_shared_width(Some("many"), None),
            RayonSharedWidth::HostDefault
        );
    }

    #[test]
    fn zero_primary_selects_the_host_default() {
        assert_eq!(
            rayon_shared_width(Some("0"), None),
            RayonSharedWidth::HostDefault
        );
    }

    #[test]
    fn zero_primary_ignores_the_deprecated_pin() {
        // The operator's explicit `0` must not be reversed by a stale
        // deprecated variable.
        assert_eq!(
            rayon_shared_width(Some("0"), Some("8")),
            RayonSharedWidth::HostDefault
        );
    }

    #[test]
    fn the_deprecated_variable_is_a_fallback_only() {
        assert_eq!(
            rayon_shared_width(None, Some("8")),
            RayonSharedWidth::Pinned(8)
        );
        assert_eq!(
            rayon_shared_width(Some("many"), Some("8")),
            RayonSharedWidth::Pinned(8)
        );
        assert_eq!(
            rayon_shared_width(Some("12"), Some("8")),
            RayonSharedWidth::Pinned(12)
        );
        assert_eq!(
            rayon_shared_width(None, Some("0")),
            RayonSharedWidth::HostDefault
        );
        assert_eq!(
            rayon_shared_width(None, Some("many")),
            RayonSharedWidth::HostDefault
        );
    }

    #[test]
    fn the_observed_width_is_capped_at_rayons_maximum() {
        // `Registry::new` caps the resolved width, so a pin above the cap must
        // report the width the pool will actually have.
        let over = rayon::max_num_threads().saturating_add(1);
        assert_eq!(capped(over), rayon::max_num_threads());
        assert_eq!(capped(8), 8);
    }

    // The contract this module implements is `rayon-core`'s own resolution.
    //
    // Every other test here asserts a hand-written expectation of what rayon
    // does. These are differential: they compare the width resolved without
    // building the pool against the width rayon's own
    // [`rayon::current_num_threads`] reports once the pool exists. A
    // `rayon-core` bump that changed precedence — started trimming, stopped
    // honouring `RAYON_RS_NUM_CPUS`, or changed the `0` case — would fail here
    // while the hand-written expectations kept passing.
    //
    // The environment is process-global, so each case runs in a fresh child.
    //
    // What these do not cover: reading the observed width before calling
    // `current_num_threads` cannot detect a resolver that builds the pool — the
    // assertion passes either way. Nothing here proves the recorder avoids the
    // spawn; that is a structural property of the resolver reading the
    // environment instead of calling rayon.

    #[test]
    fn rayon_num_threads_pin_matches_rayons_own_resolution() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::rayon_num_threads_pin_matches_rayons_own_resolution"
            ),
            &[
                ("RAYON_NUM_THREADS", Some("3")),
                ("RAYON_RS_NUM_CPUS", None),
            ],
        ) {
            return;
        }
        let observed = rayon_threads_observed();
        assert_eq!(observed, rayon::current_num_threads());
        assert_eq!(observed, 3);
    }

    #[test]
    fn deprecated_num_cpus_pin_matches_rayons_own_resolution() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::deprecated_num_cpus_pin_matches_rayons_own_resolution"
            ),
            &[
                ("RAYON_NUM_THREADS", None),
                ("RAYON_RS_NUM_CPUS", Some("3")),
            ],
        ) {
            return;
        }
        let observed = rayon_threads_observed();
        assert_eq!(observed, rayon::current_num_threads());
        assert_eq!(observed, 3);
    }

    #[test]
    fn zero_primary_ignores_the_deprecated_pin_in_rayon() {
        // The most consequential precedence: an explicit `0` must select the
        // host default even when the deprecated variable is set, and rayon's
        // own resolution is the oracle for it.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::zero_primary_ignores_the_deprecated_pin_in_rayon"
            ),
            &[
                ("RAYON_NUM_THREADS", Some("0")),
                ("RAYON_RS_NUM_CPUS", Some("3")),
            ],
        ) {
            return;
        }
        let observed = rayon_threads_observed();
        assert_eq!(observed, rayon::current_num_threads());
    }

    #[test]
    fn padded_primary_is_unparsable_in_rayon() {
        // `rayon-core` does not trim, so `" 3 "` falls through to the host
        // default rather than pinning three workers.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(module_path!(), "::padded_primary_is_unparsable_in_rayon"),
            &[
                ("RAYON_NUM_THREADS", Some(" 3 ")),
                ("RAYON_RS_NUM_CPUS", None),
            ],
        ) {
            return;
        }
        let observed = rayon_threads_observed();
        assert_eq!(observed, rayon::current_num_threads());
    }

    #[test]
    fn unset_width_matches_rayons_own_resolution() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::unset_width_matches_rayons_own_resolution"
            ),
            &[("RAYON_NUM_THREADS", None), ("RAYON_RS_NUM_CPUS", None)],
        ) {
            return;
        }
        let observed = rayon_threads_observed();
        assert_eq!(observed, rayon::current_num_threads());
    }
}
