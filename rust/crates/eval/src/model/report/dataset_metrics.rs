// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Harbor dataset reducers over complete reward objects, not pass fractions.

use std::collections::{BTreeMap, BTreeSet};

/// One verifier's complete finite numeric reward object.
pub type Reward = BTreeMap<String, f64>;

/// A dataset aggregate cannot be represented by finite numeric metrics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ReducerError {
    /// Mean, minimum, and maximum require an observation.
    #[error("dataset reducer requires at least one trial")]
    Empty,
    /// A verifier supplied a nonfinite value.
    #[error("nonfinite dataset reward")]
    NonFiniteReward,
    /// Finite inputs overflowed the aggregate.
    #[error("nonfinite dataset aggregate")]
    NonFiniteAggregate,
}

/// Harbor's built-in reward reducer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reducer {
    /// Sum all observations, treating missing rewards as zero.
    Sum,
    /// Minimum observation, including zero for missing rewards.
    Min,
    /// Maximum observation, including zero for missing rewards.
    Max,
    /// Arithmetic mean over all trials, including missing rewards.
    Mean,
}
impl Reducer {
    /// The exact Harbor metric identifier.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Min => "min",
            Self::Max => "max",
            Self::Mean => "mean",
        }
    }

    /// Resolve a built-in identifier; script metrics have a separate execution owner.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "sum" => Some(Self::Sum),
            "min" => Some(Self::Min),
            "max" => Some(Self::Max),
            "mean" => Some(Self::Mean),
            _ => None,
        }
    }

    fn reduce(self, values: impl Iterator<Item = f64>) -> Result<f64, ReducerError> {
        let values = values.collect::<Vec<_>>();
        if values.iter().any(|value| !value.is_finite()) {
            return Err(ReducerError::NonFiniteReward);
        }
        let value = match self {
            Self::Sum => values.iter().sum(),
            Self::Mean if !values.is_empty() => values.iter().sum::<f64>() / values.len() as f64,
            Self::Min | Self::Max if !values.is_empty() => {
                values
                    .iter()
                    .copied()
                    .skip(1)
                    .fold(values[0], |selected, value| {
                        if (self == Self::Min && value < selected)
                            || (self == Self::Max && value > selected)
                        {
                            value
                        } else {
                            selected
                        }
                    })
            }
            _ => return Err(ReducerError::Empty),
        };
        if value.is_finite() {
            Ok(value)
        } else {
            Err(ReducerError::NonFiniteAggregate)
        }
    }

    /// Match `aggregate_reward_dicts`: a single key takes the reducer name;
    /// multiple keys retain their names, and absent observations contribute zero.
    pub fn aggregate(self, rewards: &[Option<Reward>]) -> Result<Reward, ReducerError> {
        let keys = rewards
            .iter()
            .flatten()
            .flat_map(|reward| reward.keys())
            .collect::<BTreeSet<_>>();
        if keys.len() <= 1 {
            let value = self.reduce(rewards.iter().map(|reward| {
                reward
                    .as_ref()
                    .and_then(|reward| reward.values().next().copied())
                    .unwrap_or(0.0)
            }))?;
            return Ok(BTreeMap::from([(self.name().into(), value)]));
        }
        keys.into_iter()
            .map(|key| {
                self.reduce(rewards.iter().map(|reward| {
                    reward
                        .as_ref()
                        .and_then(|reward| reward.get(key).copied())
                        .unwrap_or(0.0)
                }))
                .map(|value| (key.clone(), value))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_empty_and_single_key_rewards_match_harbor() {
        let rewards = [
            Some(BTreeMap::from([("score".into(), 6.0)])),
            None,
            Some(BTreeMap::new()),
        ];
        for (reducer, expected) in [
            (Reducer::Sum, 6.0),
            (Reducer::Mean, 2.0),
            (Reducer::Min, 0.0),
            (Reducer::Max, 6.0),
        ] {
            assert_eq!(
                reducer.aggregate(&rewards).unwrap(),
                BTreeMap::from([(reducer.name().into(), expected)])
            );
        }
        assert_eq!(Reducer::Sum.aggregate(&[]).unwrap()["sum"], 0.0);
        for reducer in [Reducer::Mean, Reducer::Min, Reducer::Max] {
            assert!(reducer.aggregate(&[]).is_err());
        }
    }

    #[test]
    fn multiple_keys_are_not_reduced_to_scalar_pass_fractions() {
        let rewards = [
            Some(BTreeMap::from([("a".into(), -2.0), ("b".into(), 8.0)])),
            Some(BTreeMap::from([("b".into(), 4.0)])),
            None,
        ];
        assert_eq!(
            Reducer::Sum.aggregate(&rewards).unwrap(),
            BTreeMap::from([("a".into(), -2.0), ("b".into(), 12.0)])
        );
        assert_eq!(
            Reducer::Mean.aggregate(&rewards).unwrap(),
            BTreeMap::from([("a".into(), -2.0 / 3.0), ("b".into(), 4.0)])
        );
    }
}
