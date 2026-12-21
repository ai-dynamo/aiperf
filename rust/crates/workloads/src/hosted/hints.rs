// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Authored routing hints and the time-free engine-build inventory.

use crate::hosted::{EmbedError, HintInventory, RequestHints};

/// An authored coordinate, not a request id; dispatch assigns submission identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HintAuthor {
    /// Zero-based turn ordinal in prepared dataset insertion order.
    pub ordinal: usize,
}

impl HintInventory {
    pub fn record(&mut self, ordinal: usize, hints: &RequestHints) {
        let id = HintAuthor { ordinal };
        if let Some(rank) = hints.preferred_dp_rank {
            self.preferred_ranks.entry(rank).or_insert(id);
        }
        if let Some(rank) = hints.preferred_prefill_dp_rank.or(hints.preferred_dp_rank) {
            self.effective_prefill_ranks.entry(rank).or_insert(id);
        }
        if let Some(hint) = hints.kv_hints {
            self.kv_source_ranks
                .entry(hint.source_dp_rank)
                .or_insert(id);
            self.kv_hint_requests += 1;
        }
        self.priorities.insert(hints.priority);
        self.strict_priorities.insert(hints.strict_priority);
        if let Some(class) = &hints.policy_class {
            self.policy_classes.insert(class.clone());
        }
    }

    /// Refuse a submission carrying any hint not inventoried at preparation.
    pub fn validate(&self, hints: &RequestHints) -> Result<(), EmbedError> {
        let valid = hints
            .preferred_dp_rank
            .is_none_or(|rank| self.preferred_ranks.contains_key(&rank))
            && hints
                .preferred_prefill_dp_rank
                .or(hints.preferred_dp_rank)
                .is_none_or(|rank| self.effective_prefill_ranks.contains_key(&rank))
            && hints
                .kv_hints
                .is_none_or(|hint| self.kv_source_ranks.contains_key(&hint.source_dp_rank))
            && self.priorities.contains(&hints.priority)
            && self.strict_priorities.contains(&hints.strict_priority)
            && hints
                .policy_class
                .as_ref()
                .is_none_or(|class| self.policy_classes.contains(class));
        if valid {
            Ok(())
        } else {
            Err(EmbedError::Unsupported {
                what: "request hints outside preparation inventory".into(),
                why: "the engine composition did not admit this authored hint".into(),
            })
        }
    }
}

pub fn from_body(
    body: Option<&serde_json::Map<String, serde_json::Value>>,
) -> Result<RequestHints, EmbedError> {
    let Some(body) = body else {
        return Ok(RequestHints::default());
    };
    let rank = |name: &str| optional_u32(body, name);
    let kv_hints = body
        .get("kv_hints")
        .filter(|value| !value.is_null())
        .map(|value| {
            let value = value.as_object().ok_or_else(|| invalid("kv_hints"))?;
            Ok::<_, EmbedError>(crate::hosted::KvHint {
                source_worker: optional_u32(value, "source_worker")?
                    .ok_or_else(|| invalid("kv_hints.source_worker"))?,
                source_dp_rank: optional_u32(value, "source_dp_rank")?
                    .ok_or_else(|| invalid("kv_hints.source_dp_rank"))?,
            })
        })
        .transpose()?;
    let priority = body
        .get("priority")
        .filter(|value| !value.is_null())
        .map(|value| {
            value
                .as_i64()
                .and_then(|value| i32::try_from(value).ok())
                .ok_or_else(|| invalid("priority"))
        })
        .transpose()?
        .unwrap_or(0);
    let policy_class = body
        .get("policy_class")
        .filter(|value| !value.is_null())
        .map(|value| {
            value
                .as_str()
                .filter(|value| !value.is_empty())
                .map(std::sync::Arc::from)
                .ok_or_else(|| invalid("policy_class"))
        })
        .transpose()?;
    Ok(RequestHints {
        preferred_dp_rank: rank("preferred_dp_rank")?,
        preferred_prefill_dp_rank: rank("preferred_prefill_dp_rank")?,
        kv_hints,
        priority,
        strict_priority: rank("strict_priority")?.unwrap_or(0),
        policy_class,
    })
}

pub fn optional_u32(
    body: &serde_json::Map<String, serde_json::Value>,
    name: &str,
) -> Result<Option<u32>, EmbedError> {
    body.get(name)
        .filter(|value| !value.is_null())
        .map(|value| {
            value
                .as_u64()
                .and_then(|value| u32::try_from(value).ok())
                .ok_or_else(|| invalid(name))
        })
        .transpose()
}
pub fn invalid(field: &str) -> EmbedError {
    EmbedError::Unsupported {
        what: format!("request hint {field}"),
        why: "the authored hint has an invalid type, range, or missing source coordinate".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loader_hints_preserve_ranks_and_refuse_malformed_values() {
        let body = serde_json::json!({"preferred_dp_rank": 3, "preferred_prefill_dp_rank": 8, "kv_hints": {"source_worker": 4, "source_dp_rank": 5}, "priority": -2, "strict_priority": 7, "policy_class": "gold"});
        let hints = from_body(body.as_object()).unwrap();
        assert_eq!(hints.preferred_dp_rank, Some(3));
        assert_eq!(hints.preferred_prefill_dp_rank, Some(8));
        assert_eq!(hints.kv_hints.unwrap().source_worker, 4);
        assert_eq!(hints.priority, -2);
        assert_eq!(hints.strict_priority, 7);
        assert_eq!(hints.policy_class.as_deref(), Some("gold"));
        for body in [
            serde_json::json!({"preferred_dp_rank": -1}),
            serde_json::json!({"kv_hints": {"source_worker":0}}),
        ] {
            assert!(from_body(body.as_object()).is_err());
        }
    }

    #[test]
    fn inventory_preserves_first_author_and_prefill_fallback() {
        let first = HintAuthor { ordinal: 1 };
        let second = HintAuthor { ordinal: 2 };
        let hints = RequestHints {
            preferred_dp_rank: Some(3),
            kv_hints: Some(crate::hosted::KvHint {
                source_worker: 4,
                source_dp_rank: 5,
            }),
            priority: -2,
            strict_priority: 7,
            policy_class: Some("gold".into()),
            ..Default::default()
        };
        let mut inventory = HintInventory::default();
        inventory.record(first.ordinal, &hints);
        inventory.record(second.ordinal, &hints);
        assert_eq!(inventory.preferred_ranks[&3], first);
        assert_eq!(inventory.effective_prefill_ranks[&3], first);
        assert_eq!(inventory.kv_source_ranks[&5], first);
        assert_eq!(inventory.kv_hint_requests, 2);
        inventory.validate(&hints).unwrap();
        let changed = RequestHints {
            preferred_prefill_dp_rank: Some(8),
            ..hints
        };
        assert!(inventory.validate(&changed).is_err());
    }

    #[test]
    fn inventory_rejects_unprepared_rank_and_kv_source_and_priority() {
        let mut inventory = HintInventory::default();
        inventory.record(0, &RequestHints::default());
        for hints in [
            RequestHints {
                preferred_dp_rank: Some(99),
                ..Default::default()
            },
            RequestHints {
                kv_hints: Some(crate::hosted::KvHint {
                    source_worker: 0,
                    source_dp_rank: 9,
                }),
                ..Default::default()
            },
            RequestHints {
                priority: 1,
                ..Default::default()
            },
            RequestHints {
                strict_priority: 1,
                ..Default::default()
            },
            RequestHints {
                policy_class: Some("other".into()),
                ..Default::default()
            },
        ] {
            assert!(inventory.validate(&hints).is_err());
        }
    }
}
