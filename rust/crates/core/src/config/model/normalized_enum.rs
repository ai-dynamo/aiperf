// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Oracle-compatible case/separator-insensitive enum decoding for the
//! Config-v2 authoring surface.
//!
//! The Python oracle's closed-set enums derive from `CaseInsensitiveStrEnum`
//! or the plugin registry's
//! `ExtensibleStrEnum`. Both
//! resolve an authored token through `_missing_`, which normalizes with
//! `_normalize_name`:
//!
//! ```text
//! value.lower().replace("-", "_")
//! ```
//!
//! Lowercasing runs first, then every `-` becomes `_`. Nothing else is folded
//! and no whitespace is trimmed, so `POOLED`, `Pooled`, `sticky_user_sessions`,
//! and `STICKY-USER-SESSIONS` all resolve while `" pooled "` does not.
//!
//! The native authoring surface reproduces that lookup exactly. It is applied
//! at decode time on the authoring fragments only: the strict protocol-v2 wire
//! keeps its single canonical spelling per variant, so the shared enum types
//! are untouched.
//!
//! This uses [`crate::registry::registry_id::normalize_ident`], the shared
//! registry-key and discriminant-enum seam, which has the same no-trimming
//! Unicode-lowercase contract.

use crate::registry::registry_id::normalize_ident;
use serde::{Deserialize, Deserializer};

/// Resolve an authored token to the canonical spelling of a closed-set enum
/// whose members the run wire stores as plain strings (the oracle's
/// `CaseInsensitiveStrEnum` member values).
///
/// The token matches case-insensitively and dash/underscore-insensitively
/// (through [`normalize_ident`]); the canonical member spelling in
/// `valid` is returned when one matches, and `None` when the token names no
/// member. This is the string-valued companion to [`OracleLaxEnum`]: the
/// media enums (`images.format`, `images.source_sampling`, `audio.format`,
/// `video.format`, `video.synth_type`) are `String`s on the wire, so the
/// canonical spelling — not the normalized token — is what the engine's strict
/// decode accepts.
pub fn canonical_enum_spelling(value: &str, valid: &[&str]) -> Option<String> {
    let normalized = normalize_ident(value);
    valid
        .iter()
        .find(|candidate| normalize_ident(candidate) == normalized)
        .map(|candidate| (*candidate).to_owned())
}

/// A closed-set enum whose authored spellings resolve case-insensitively and
/// dash/underscore-insensitively, matching the oracle's enum lookup.
pub trait OracleLaxEnum: Sized {
    /// The canonical spellings named in a rejection message.
    const VALID: &'static str;
    /// Resolve a token already normalized by [`normalize_ident`].
    fn from_normalized(normalized: &str) -> Option<Self>;
}

/// `deserialize_with` helper for an `Option<T>` authoring fragment field whose
/// `T` is an [`OracleLaxEnum`].
///
/// A present `null` decodes to `None` (the `Option`-declared leaf's
/// null-as-omission); an absent key never reaches this function. A token that
/// resolves to no variant is rejected with the valid set named.
pub fn deserialize_lax_enum<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: OracleLaxEnum,
{
    let authored = Option::<String>::deserialize(deserializer)?;
    let Some(raw) = authored else {
        return Ok(None);
    };
    let normalized = normalize_ident(&raw);
    T::from_normalized(&normalized).map(Some).ok_or_else(|| {
        serde::de::Error::custom(format!(
            "invalid value {raw:?}; expected one of: {}",
            T::VALID
        ))
    })
}

/// `deserialize_with` helper for an authoring fragment field declared
/// `Option<T>` (so the fragment field itself is `Option<Option<T>>`). The
/// outer `Option` is presence; a present `null` maps to `Some(None)`, exactly
/// as the plain `Option<T>` decode would.
pub fn deserialize_lax_enum_optional<'de, D, T>(
    deserializer: D,
) -> Result<Option<Option<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: OracleLaxEnum,
{
    let authored = Option::<String>::deserialize(deserializer)?;
    let Some(raw) = authored else {
        return Ok(Some(None));
    };
    let normalized = normalize_ident(&raw);
    T::from_normalized(&normalized)
        .map(|value| Some(Some(value)))
        .ok_or_else(|| {
            serde::de::Error::custom(format!(
                "invalid value {raw:?}; expected one of: {}",
                T::VALID
            ))
        })
}

/// `deserialize_with` helper for a required (non-`Option`) field whose `T` is
/// an [`OracleLaxEnum`]. An explicit `null` stays a decode error, exactly as
/// the enum's own direct decode.
pub fn deserialize_lax_enum_required<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: OracleLaxEnum,
{
    let raw = String::deserialize(deserializer)?;
    let normalized = normalize_ident(&raw);
    T::from_normalized(&normalized).ok_or_else(|| {
        serde::de::Error::custom(format!(
            "invalid value {raw:?}; expected one of: {}",
            T::VALID
        ))
    })
}

/// `deserialize_with` helper for a `String`-typed authoring fragment field
/// whose oracle counterpart is a closed-set enum: the authored token is stored
/// in its canonical normalized form, exactly as the oracle's enum parse would
/// store the member value.
pub fn deserialize_normalized_string<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let authored = Option::<String>::deserialize(deserializer)?;
    Ok(authored.map(|raw| normalize_ident(&raw)))
}

/// Implement [`OracleLaxEnum`] for a closed-set enum from its canonical wire
/// spellings. Every spelling is normalized once at match time, so a caller may
/// list both a kebab and a snake alias for one variant.
macro_rules! oracle_lax_enum {
    ($ty:ty, valid = $valid:literal, [$($wire:literal => $variant:expr),+ $(,)?]) => {
        impl $crate::config::model::normalized_enum::OracleLaxEnum for $ty {
            const VALID: &'static str = $valid;
            fn from_normalized(normalized: &str) -> Option<Self> {
                $(
                    if normalized
                        == $crate::registry::registry_id::normalize_ident($wire)
                    {
                        return Some($variant);
                    }
                )+
                None
            }
        }
    };
}

use crate::config::model::dataset::CacheBustTarget;
use crate::config::model::endpoint::UrlSelectionStrategy;
use crate::config::model::models::ModelStrategy;
use crate::config::model::random_range::RandomCorpusStyle;
use crate::config::model::runtime::UiType;

oracle_lax_enum!(
    crate::model::exchange::measure::ConnectionReuseStrategy,
    valid = "pooled, never, or sticky-user-sessions",
    [
        "pooled" => crate::model::exchange::measure::ConnectionReuseStrategy::Pooled,
        "never" => crate::model::exchange::measure::ConnectionReuseStrategy::Never,
        "sticky-user-sessions" => crate::model::exchange::measure::ConnectionReuseStrategy::StickyUserSessions,
    ]
);

oracle_lax_enum!(
    crate::model::exchange::endpoint::EndpointAuthType,
    valid = "sigv4",
    ["sigv4" => crate::model::exchange::endpoint::EndpointAuthType::Sigv4]
);

oracle_lax_enum!(
    UrlSelectionStrategy,
    valid = "round_robin",
    ["round_robin" => UrlSelectionStrategy::RoundRobin]
);

oracle_lax_enum!(
    UiType,
    valid = "simple, none, or dashboard",
    [
        "simple" => UiType::Simple,
        "none" => UiType::None,
        "dashboard" => UiType::Dashboard,
    ]
);

oracle_lax_enum!(
    ModelStrategy,
    valid = "round_robin, random, or weighted",
    [
        "round_robin" => ModelStrategy::RoundRobin,
        "random" => ModelStrategy::Random,
        "weighted" => ModelStrategy::Weighted,
    ]
);

oracle_lax_enum!(
    RandomCorpusStyle,
    valid = "vllm or sglang",
    [
        "vllm" => RandomCorpusStyle::Vllm,
        "sglang" => RandomCorpusStyle::Sglang,
    ]
);

oracle_lax_enum!(
    CacheBustTarget,
    valid = "none, system_prefix, system_suffix, first_turn_prefix, first_turn_suffix, \
             warmup_isolation_system, or warmup_isolation_first_turn",
    [
        "none" => CacheBustTarget::None,
        "system_prefix" => CacheBustTarget::SystemPrefix,
        "system_suffix" => CacheBustTarget::SystemSuffix,
        "first_turn_prefix" => CacheBustTarget::FirstTurnPrefix,
        "first_turn_suffix" => CacheBustTarget::FirstTurnSuffix,
        "warmup_isolation_system" => CacheBustTarget::WarmupIsolationSystem,
        "warmup_isolation_first_turn" => CacheBustTarget::WarmupIsolationFirstTurn,
    ]
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::exchange::endpoint::EndpointAuthType;
    use crate::model::exchange::measure::ConnectionReuseStrategy;

    /// The oracle's `_normalize_name`: lowercase first,
    /// then `-` -> `_`, and nothing else — no trim, no space folding.
    #[test]
    fn normalization_matches_the_oracle_rule() {
        assert_eq!(normalize_ident("POOLED"), "pooled");
        assert_eq!(
            normalize_ident("Sticky-User-Sessions"),
            "sticky_user_sessions"
        );
        assert_eq!(
            normalize_ident("sticky-user-sessions"),
            "sticky_user_sessions"
        );
        assert_eq!(
            normalize_ident(" sticky_user_sessions "),
            " sticky_user_sessions "
        );
        assert_eq!(
            normalize_ident("sticky user sessions"),
            "sticky user sessions"
        );
    }

    #[test]
    fn every_variant_resolves_from_its_canonical_spelling() {
        assert_eq!(
            ConnectionReuseStrategy::from_normalized("sticky_user_sessions"),
            Some(ConnectionReuseStrategy::StickyUserSessions)
        );
        assert_eq!(
            ConnectionReuseStrategy::from_normalized(&normalize_ident("sticky-user-sessions")),
            Some(ConnectionReuseStrategy::StickyUserSessions)
        );
        assert_eq!(
            UrlSelectionStrategy::from_normalized("round_robin"),
            Some(UrlSelectionStrategy::RoundRobin)
        );
        assert_eq!(UiType::from_normalized("none"), Some(UiType::None));
        assert_eq!(
            ModelStrategy::from_normalized("random"),
            Some(ModelStrategy::Random)
        );
        assert_eq!(
            RandomCorpusStyle::from_normalized("vllm"),
            Some(RandomCorpusStyle::Vllm)
        );
        assert_eq!(
            CacheBustTarget::from_normalized("system_prefix"),
            Some(CacheBustTarget::SystemPrefix)
        );
        assert_eq!(
            EndpointAuthType::from_normalized("sigv4"),
            Some(EndpointAuthType::Sigv4)
        );
    }

    #[test]
    fn unknown_tokens_do_not_resolve() {
        assert_eq!(ConnectionReuseStrategy::from_normalized("bogus"), None);
        assert_eq!(UiType::from_normalized("pooled"), None);
        // `bearer` is wire authentication, not a Python request-signer plugin.
        assert_eq!(EndpointAuthType::from_normalized("bearer"), None);
        assert_eq!(EndpointAuthType::from_normalized(""), None);
        // A space is not folded, so a spaced token stays unknown.
        assert_eq!(UiType::from_normalized(" none "), None);
    }

    /// The string-valued companion stores the canonical member spelling, not
    /// the normalized token: a kebab-case member stays kebab-case even though
    /// the lookup folds it to underscores.
    #[test]
    fn canonical_spelling_returns_the_member_value() {
        assert_eq!(
            canonical_enum_spelling("PNG", &["png", "jpeg", "random"]).as_deref(),
            Some("png")
        );
        assert_eq!(
            canonical_enum_spelling(
                "RANDOM_WITH_REPLACEMENT",
                &[
                    "random-with-replacement",
                    "shuffle-cycle",
                    "sequential-cycle"
                ],
            )
            .as_deref(),
            Some("random-with-replacement")
        );
        assert_eq!(
            canonical_enum_spelling("Random-With-Replacement", &["random-with-replacement"])
                .as_deref(),
            Some("random-with-replacement")
        );
        assert_eq!(
            canonical_enum_spelling("MOVING-SHAPES", &["moving_shapes", "grid_clock", "noise"])
                .as_deref(),
            Some("moving_shapes")
        );
        assert_eq!(canonical_enum_spelling("bogus", &["png"]), None);
        // A space is not folded, so a spaced token stays unknown.
        assert_eq!(canonical_enum_spelling(" png ", &["png"]), None);
    }
}
