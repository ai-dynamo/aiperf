// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Endpoint-owned request URL query parameters in insertion order.
//!
//! The oracle's endpoint parameter mapping keeps authored order and applies
//! Python `dict` assignment within that mapping (`BaseTransport.build_url`).
//! [`QueryParams`] has those semantics: names compare exactly, assigning an
//! existing name replaces its value in place, and a new name appends. The URL
//! builder separately preserves every base-query pair and appends these
//! endpoint values after removing all base pairs with the same names.

use std::fmt;

/// An insertion-ordered `name -> value` parameter map with Python-`dict`
/// update semantics.
#[derive(Clone, Default, PartialEq, Eq, Hash)]
pub struct QueryParams(Vec<(String, String)>);

impl fmt::Debug for QueryParams {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let redacted =
            self.redacted_with_inventory(&crate::model::exchange::redact::SecretValues::new([]));
        formatter.debug_map().entries(redacted.0).finish()
    }
}

impl crate::host_probe::memory_footprint::MemoryFootprintSource for QueryParams {
    fn record_memory(&self, tracker: &mut crate::host_probe::memory_footprint::MemoryTracker) {
        tracker.vector("query.parameters", &self.0);
        for (key, value) in &self.0 {
            tracker.string("query.parameter.key", key);
            tracker.string("query.parameter.value", value);
        }
    }
}

#[cfg(test)]
mod memory_tests {
    use super::*;
    use crate::host_probe::memory_footprint::MemoryFootprintSource;

    #[test]
    fn query_inventory_reports_reserved_capacity_and_strings() {
        let mut entries = Vec::with_capacity(16);
        entries.push(("name".to_owned(), "value".to_owned()));
        let params = QueryParams(entries);
        let report = params.memory_footprint();
        let row = report
            .components
            .iter()
            .find(|row| row.name == "query.parameters")
            .unwrap();
        assert_eq!(row.elements, 1);
        assert!(row.capacity >= 16);
        assert!(
            report
                .components
                .iter()
                .any(|row| row.name == "query.parameter.value")
        );
        assert!(report.untracked_owners.is_empty());
        assert_eq!(params.get("name").map(String::as_str), Some("value"));
    }
}

impl QueryParams {
    /// An empty map.
    pub const fn new() -> Self {
        Self(Vec::new())
    }

    /// Set `name` to `value`, keeping the position of an existing entry, and
    /// return the replaced value.
    pub fn insert(&mut self, name: String, value: String) -> Option<String> {
        match self.0.iter_mut().find(|(existing, _)| *existing == name) {
            Some((_, slot)) => Some(std::mem::replace(slot, value)),
            None => {
                self.0.push((name, value));
                None
            }
        }
    }

    /// The value for exactly `name`.
    pub fn get(&self, name: &str) -> Option<&String> {
        self.0
            .iter()
            .find(|(existing, _)| existing == name)
            .map(|(_, value)| value)
    }

    /// Whether exactly `name` is present.
    pub fn contains_key(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    /// Entries in insertion order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&String, &String)> + DoubleEndedIterator {
        self.0.iter().map(|(name, value)| (name, value))
    }

    /// Names in insertion order.
    pub fn keys(&self) -> impl ExactSizeIterator<Item = &String> + DoubleEndedIterator {
        self.0.iter().map(|(name, _)| name)
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether there are no entries.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Redact sensitive names wholesale and exact secret-inventory matches on
    /// benign names, without retaining provenance in the returned container.
    pub fn redacted_with_inventory(
        &self,
        secrets: &crate::model::exchange::redact::SecretValues,
    ) -> Self {
        Self(
            self.0
                .iter()
                .map(|(name, value)| {
                    let value =
                        if crate::model::exchange::redact::is_sensitive_query_parameter_name(name) {
                            crate::model::exchange::redact::REDACTED_VALUE.to_owned()
                        } else {
                            secrets.redact_url_component(value, true)
                        };
                    (name.clone(), value)
                })
                .collect(),
        )
    }
}

impl<K: Into<String>, V: Into<String>> Extend<(K, V)> for QueryParams {
    fn extend<I: IntoIterator<Item = (K, V)>>(&mut self, entries: I) {
        for (name, value) in entries {
            self.insert(name.into(), value.into());
        }
    }
}

impl<K: Into<String>, V: Into<String>> FromIterator<(K, V)> for QueryParams {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(entries: I) -> Self {
        let mut params = Self::new();
        params.extend(entries);
        params
    }
}

impl<K: Into<String>, V: Into<String>, const N: usize> From<[(K, V); N]> for QueryParams {
    fn from(entries: [(K, V); N]) -> Self {
        entries.into_iter().collect()
    }
}

impl std::ops::Index<&str> for QueryParams {
    type Output = String;

    /// The value for exactly `name`; panics when absent, like `BTreeMap`.
    #[expect(
        clippy::panic,
        reason = "Index contract: like BTreeMap, indexing an absent name panics; use get for a fallible lookup"
    )]
    fn index(&self, name: &str) -> &String {
        self.get(name)
            .unwrap_or_else(|| panic!("query parameter {name:?} is absent"))
    }
}

impl IntoIterator for QueryParams {
    type Item = (String, String);
    type IntoIter = std::vec::IntoIter<(String, String)>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<'a> IntoIterator for &'a QueryParams {
    type Item = (&'a String, &'a String);
    type IntoIter = std::iter::Map<
        std::slice::Iter<'a, (String, String)>,
        fn(&'a (String, String)) -> (&'a String, &'a String),
    >;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter().map(|(name, value)| (name, value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_keeps_first_position_like_a_python_dict() {
        let mut params = QueryParams::from([("z", "1"), ("a", "2")]);
        assert_eq!(params.insert("z".into(), "3".into()), Some("1".to_owned()));
        params.insert("m".into(), "4".into());
        let order: Vec<_> = params.iter().map(|(k, v)| format!("{k}={v}")).collect();
        assert_eq!(order, ["z=3", "a=2", "m=4"]);
        assert_eq!(params["a"], "2");
        assert!(!params.contains_key("A"));
    }

    #[test]
    fn debug_and_inventory_redaction_cover_benign_and_sensitive_names() {
        let params = QueryParams::from([
            ("benign", "tenant%2Fsecret+value"),
            ("X-Amz-Signature", "independent-secret"),
        ]);
        let redacted =
            params.redacted_with_inventory(&crate::model::exchange::redact::SecretValues::new([
                "tenant/secret value".to_owned(),
            ]));
        let debug = format!("{redacted:?}");
        assert!(!debug.contains("tenant/secret value"), "{debug}");
        assert!(!debug.contains("tenant%2Fsecret+value"), "{debug}");
        assert!(!debug.contains("independent-secret"), "{debug}");
        assert!(debug.contains("benign"), "{debug}");
        assert!(debug.contains("<redacted>"), "{debug}");
    }
}
