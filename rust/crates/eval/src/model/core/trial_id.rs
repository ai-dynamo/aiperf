// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stable identifier for one trial of a resolved repetition.

use serde::{Deserialize, Serialize};

use aiperf_core::digest::artifact_digest::EvalIdentityError;

/// Stable identifier for one trial of a resolved repetition.
#[derive(Clone, Debug, Serialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TrialId(String);

impl TrialId {
    /// Creates a nonempty trial identifier.
    pub fn new(value: impl Into<String>) -> Result<Self, EvalIdentityError> {
        let value = value.into();
        if value.trim().is_empty() {
            return Err(EvalIdentityError::Empty("trial id"));
        }
        Ok(Self(value))
    }

    /// Borrows the trial identifier.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for TrialId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Self::new(String::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}
