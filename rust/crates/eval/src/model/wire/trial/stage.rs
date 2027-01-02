// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The trial stage vocabulary.

use serde::Serialize;

macro_rules! strict_unit_enum {
    ($ty:ty, $desc:literal, $($name:literal => $variant:path),+ $(,)?) => {
        impl<'de> serde::Deserialize<'de> for $ty {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: serde::Deserializer<'de>,
            {
                struct VariantVisitor;

                impl serde::de::Visitor<'_> for VariantVisitor {
                    type Value = $ty;

                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str(concat!("a ", $desc, " variant string"))
                    }

                    fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
                    where
                        E: serde::de::Error,
                    {
                        match value {
                            $($name => Ok($variant),)+
                            _ => Err(E::custom(concat!(
                                "unknown ",
                                $desc,
                                " variant"
                            ))),
                        }
                    }
                }

                deserializer.deserialize_any(VariantVisitor)
            }
        }
    };
}

strict_unit_enum!(TrialStage, "trial stage",
    "provision" => TrialStage::Provision, "agent" => TrialStage::Agent,
    "oracle" => TrialStage::Oracle, "freeze" => TrialStage::Freeze,
    "verify" => TrialStage::Verify, "teardown" => TrialStage::Teardown,
);

/// The trial stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TrialStage {
    /// Image build and agent environment open.
    Provision,
    /// The agent session.
    Agent,
    /// The reference solution in place of the agent (eligibility): its
    /// installation into the agent environment and its run.
    Oracle,
    /// Patch capture from the open agent environment.
    Freeze,
    /// Fresh or in-place verification.
    Verify,
    /// Guard/reaper close of the trial's exact task generations.
    Teardown,
}

impl TrialStage {
    /// The stage's stable snake-case label (its serialized form).
    pub const fn label(self) -> &'static str {
        match self {
            Self::Provision => "provision",
            Self::Agent => "agent",
            Self::Oracle => "oracle",
            Self::Freeze => "freeze",
            Self::Verify => "verify",
            Self::Teardown => "teardown",
        }
    }
}
