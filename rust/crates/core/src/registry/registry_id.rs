// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared string-newtype key for open, dynamically extensible registries.
//!
//! Datasets, samplers, transports, workloads, exporters, and actuators are all
//! registered under a case/hyphen-insensitive name coming from a static Rust
//! trait method or descriptor field, never directly off wire config. This type
//! centralizes the normalization and non-empty validation every registry would
//! otherwise duplicate, behind one comparable, hashable key type instead of a
//! bare `String`. `EndpointId` is an alias of this same type, so endpoint
//! binding shares its normalization and validation.

use std::borrow::Borrow;
use std::fmt::{self, Display};
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize};

/// Normalize an identifier for case/separator-insensitive matching:
/// Unicode-lowercase and fold `-` to `_`, without trimming whitespace. This is
/// the one shared seam for every registry key and discriminant enum, mirroring
/// Python's `ExtensibleStrEnum._normalize_name` (`value.lower().replace("-",
/// "_")`; note it does *not* strip separators, so `ab-c` normalizes to `ab_c`,
/// never to `abc`).
pub fn normalize_ident(value: &str) -> String {
    value.to_lowercase().replace('-', "_")
}

/// Normalized registry identifier: Unicode-lowercased, `-` folded to `_`,
/// with whitespace preserved.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct RegistryId(Box<str>);

impl RegistryId {
    /// Normalize and validate a registry identifier.
    pub fn new(value: impl AsRef<str>) -> Result<Self, RegistryIdError> {
        let normalized = normalize_ident(value.as_ref());
        // The seam deliberately does not trim, so only the empty string is
        // rejected: a whitespace-only id is accepted verbatim.
        if normalized.is_empty() {
            return Err(RegistryIdError {
                value: value.as_ref().to_string(),
            });
        }
        Ok(Self(normalized.into()))
    }

    /// Borrow the normalized identifier.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Borrow<str> for RegistryId {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl Display for RegistryId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for RegistryId {
    type Err = RegistryIdError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::new(value)
    }
}

impl TryFrom<&str> for RegistryId {
    type Error = RegistryIdError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl TryFrom<String> for RegistryId {
    type Error = RegistryIdError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl<'de> Deserialize<'de> for RegistryId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Self::new(&value).map_err(serde::de::Error::custom)
    }
}

/// Invalid or empty registry identifier.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[error("invalid registry ID {value:?}")]
pub struct RegistryIdError {
    value: String,
}

impl RegistryIdError {
    /// Return the rejected spelling.
    pub fn value(&self) -> &str {
        &self.value
    }
}

/// A name was registered twice in one registry.
///
/// Registries in every category reject duplicate identifiers, so the error is
/// boundary-owned here rather than in whichever host-side registry raised it
/// first. It carries the offending normalized identifier verbatim.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[error("duplicate registry name {0:?}")]
pub struct DuplicateName(pub String);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_case_and_hyphens_without_trimming() {
        let id = RegistryId::new(" Random-Pool ").unwrap();
        assert_eq!(id.as_str(), " random_pool ");
        assert_eq!(normalize_ident(" chat "), " chat ");
    }

    #[test]
    fn normalizes_non_ascii_uppercase_like_python() {
        assert_eq!(normalize_ident("CHÄT"), "chät");
        assert_eq!(normalize_ident("\u{130}"), "i\u{307}");
    }

    #[test]
    fn normalized_ids_keep_equality_and_inequality_complementary() {
        let canonical = RegistryId::new("foo-bar").unwrap();
        let equivalent = RegistryId::new("FOO_BAR").unwrap();
        let different = RegistryId::new("other").unwrap();

        assert_eq!(canonical, equivalent);
        assert!(!(canonical != equivalent));
        assert_ne!(canonical, different);
    }

    #[test]
    fn rejects_only_the_empty_string() {
        assert!(RegistryId::new("").is_err());
        assert_eq!(RegistryId::new("   ").unwrap().as_str(), "   ");
    }

    #[test]
    fn borrow_str_matches_map_lookup() {
        use std::collections::HashMap;

        let mut map: HashMap<RegistryId, u32> = HashMap::new();
        map.insert(RegistryId::new("Random").unwrap(), 1);
        assert_eq!(map.get("random"), Some(&1));
    }
}
