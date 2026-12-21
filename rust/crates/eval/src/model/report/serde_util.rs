// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Serde helpers shared by this crate's contract types.

/// Deserialize a unit-only enum from its canonical string form only. Serde's
/// derived form also accepts the `{"variant": null}` object shape; the
/// contract admits only the string. Unknown variants are rejected without
/// echoing the hostile input.
///
/// This is the same admission contract as `aiperf-agent-model`'s
/// `strict_unit_enum!`, written as a direct string visitor over the borrowed
/// input.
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

pub(crate) use strict_unit_enum;
