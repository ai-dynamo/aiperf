// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Authored request headers in insertion order.
//!
//! The oracle keeps endpoint and per-turn headers in Python `dict`s and sends
//! them in that order, so a sorted map reorders `-H` headers on the wire.
//! [`HeaderList`] has the same semantics as a `dict[str, str]`: names compare
//! exactly (case-sensitive, like the dict keys), inserting an existing name
//! replaces its value in place, and removal keeps the order of the rest. It
//! serializes as a JSON object in that order.

use std::fmt;

use serde::de::{MapAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// An insertion-ordered `name -> value` header map with Python-`dict` update
/// semantics.
#[derive(Clone, Default, PartialEq, Eq, Hash)]
pub struct HeaderList(Vec<(String, String)>);

impl fmt::Debug for HeaderList {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut map = formatter.debug_map();
        for (name, value) in &self.0 {
            let value: &dyn fmt::Debug =
                if crate::model::exchange::redact::is_sensitive_header_name(&name.to_lowercase()) {
                    &crate::model::exchange::redact::REDACTED_VALUE
                } else {
                    value
                };
            map.entry(name, value);
        }
        map.finish()
    }
}

impl HeaderList {
    /// An empty list.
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

    /// Remove exactly `name`, keeping the order of the remaining entries.
    pub fn remove(&mut self, name: &str) -> Option<String> {
        let index = self.0.iter().position(|(existing, _)| existing == name)?;
        Some(self.0.remove(index).1)
    }

    /// Keep only the entries `keep` accepts, in order.
    pub fn retain(&mut self, mut keep: impl FnMut(&String, &mut String) -> bool) {
        self.0.retain_mut(|(name, value)| keep(name, value));
    }

    /// Entries in insertion order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&String, &String)> + DoubleEndedIterator {
        self.0.iter().map(|(name, value)| (name, value))
    }

    /// Entries in insertion order with mutable values.
    pub fn iter_mut(
        &mut self,
    ) -> impl ExactSizeIterator<Item = (&String, &mut String)> + DoubleEndedIterator {
        self.0.iter_mut().map(|(name, value)| (&*name, value))
    }

    /// Names in insertion order.
    pub fn keys(&self) -> impl ExactSizeIterator<Item = &String> + DoubleEndedIterator {
        self.0.iter().map(|(name, _)| name)
    }

    /// Values in insertion order.
    pub fn values(&self) -> impl ExactSizeIterator<Item = &String> + DoubleEndedIterator {
        self.0.iter().map(|(_, value)| value)
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether there are no entries.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Remove every entry.
    pub fn clear(&mut self) {
        self.0.clear();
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
                    let value = if crate::model::exchange::redact::is_sensitive_header_name(
                        &name.to_lowercase(),
                    ) {
                        crate::model::exchange::redact::REDACTED_VALUE.to_owned()
                    } else {
                        secrets.redact_text(value)
                    };
                    (name.clone(), value)
                })
                .collect(),
        )
    }
}

impl<K: Into<String>, V: Into<String>> Extend<(K, V)> for HeaderList {
    fn extend<I: IntoIterator<Item = (K, V)>>(&mut self, entries: I) {
        for (name, value) in entries {
            self.insert(name.into(), value.into());
        }
    }
}

impl<K: Into<String>, V: Into<String>> FromIterator<(K, V)> for HeaderList {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(entries: I) -> Self {
        let mut list = Self::new();
        list.extend(entries);
        list
    }
}

impl<K: Into<String>, V: Into<String>, const N: usize> From<[(K, V); N]> for HeaderList {
    fn from(entries: [(K, V); N]) -> Self {
        entries.into_iter().collect()
    }
}

impl std::ops::Index<&str> for HeaderList {
    type Output = String;

    /// The value for exactly `name`; panics when absent, like `BTreeMap`.
    #[expect(
        clippy::panic,
        reason = "Index contract: like BTreeMap, indexing an absent name panics; use get for a fallible lookup"
    )]
    fn index(&self, name: &str) -> &String {
        self.get(name)
            .unwrap_or_else(|| panic!("header {name:?} is absent"))
    }
}

impl IntoIterator for HeaderList {
    type Item = (String, String);
    type IntoIter = std::vec::IntoIter<(String, String)>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<'a> IntoIterator for &'a HeaderList {
    type Item = (&'a String, &'a String);
    type IntoIter = std::iter::Map<
        std::slice::Iter<'a, (String, String)>,
        fn(&'a (String, String)) -> (&'a String, &'a String),
    >;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter().map(|(name, value)| (name, value))
    }
}

impl Serialize for HeaderList {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (name, value) in &self.0 {
            map.serialize_entry(name, value)?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for HeaderList {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ListVisitor;

        impl<'de> Visitor<'de> for ListVisitor {
            type Value = HeaderList;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a map of header names to string values")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<HeaderList, A::Error> {
                let mut list = HeaderList::new();
                while let Some((name, value)) = access.next_entry::<String, String>()? {
                    list.insert(name, value);
                }
                Ok(list)
            }
        }

        deserializer.deserialize_map(ListVisitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_keeps_first_position_like_a_python_dict() {
        let mut headers = HeaderList::from([("X-B", "1"), ("X-A", "2")]);
        assert_eq!(
            headers.insert("X-B".into(), "3".into()),
            Some("1".to_string())
        );
        headers.insert("x-b".into(), "4".into());
        let order: Vec<_> = headers.iter().map(|(k, v)| format!("{k}={v}")).collect();
        assert_eq!(order, ["X-B=3", "X-A=2", "x-b=4"]);
        headers.remove("X-B");
        assert_eq!(headers.keys().collect::<Vec<_>>(), ["X-A", "x-b"]);
    }

    #[test]
    fn debug_redacts_authorization_and_preserves_benign_values() {
        let headers = HeaderList::from([
            ("Authorization", "Bearer fake-token"),
            ("X-API-\u{212A}EY", "unicode-secret"),
            ("X-Benign", "visible"),
        ]);
        let debug = format!("{headers:?}");
        assert!(!debug.contains("fake-token"), "{debug}");
        assert!(!debug.contains("unicode-secret"), "{debug}");
        assert!(debug.contains("<redacted>"), "{debug}");
        assert!(debug.contains("X-Benign"), "{debug}");
        assert!(debug.contains("visible"), "{debug}");
    }

    #[test]
    fn inventory_redaction_covers_benign_names_and_adjacent_values() {
        let headers = HeaderList::from([
            ("X-Tenant", "prefix fake-canaryfake-canary suffix"),
            ("Authorization", "Bearer independent-secret"),
        ]);
        let redacted =
            headers.redacted_with_inventory(&crate::model::exchange::redact::SecretValues::new([
                "fake-canary".to_owned(),
            ]));
        let debug = format!("{redacted:?}");
        assert!(!debug.contains("fake-canary"), "{debug}");
        assert!(!debug.contains("independent-secret"), "{debug}");
        assert!(debug.contains("prefix"), "{debug}");
        assert!(debug.contains("suffix"), "{debug}");
        assert!(debug.contains("X-Tenant"), "{debug}");
    }

    #[test]
    fn serde_round_trips_as_an_ordered_object() {
        let headers: HeaderList = serde_json::from_str(r#"{"Z":"1","A":"2","Z":"3"}"#).unwrap();
        assert_eq!(
            serde_json::to_string(&headers).unwrap(),
            r#"{"Z":"3","A":"2"}"#
        );
    }
}
