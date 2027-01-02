// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Serde field helpers shared by the contract types.

use serde::Deserializer;

/// Deserialize a present optional field as `Some(value)`, rejecting an
/// explicit `null`: the trajectory contract has no nullable fields — a field
/// is absent or it holds a value, exactly as the JSON Schema declares. Pair
/// with `#[serde(default)]`, which supplies the absent case.
pub fn some_or_absent<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: serde::Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

/// Deserialize a unit-only externally tagged enum from its canonical string
/// form only. Serde's derived form also accepts a `{"variant": null}`
/// object shape; the contract admits only the string, matching the schema.
/// Unknown variants are rejected without echoing the hostile input.
macro_rules! strict_unit_enum {
    ($ty:ty, $desc:literal, $($name:literal => $variant:path),+ $(,)?) => {
        impl<'de> serde::Deserialize<'de> for $ty {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: serde::Deserializer<'de>,
            {
                struct UnitVisitor;
                impl<'de> serde::de::Visitor<'de> for UnitVisitor {
                    type Value = $ty;

                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str(concat!("a canonical ", $desc, " string"))
                    }

                    fn visit_str<E: serde::de::Error>(self, name: &str) -> Result<$ty, E> {
                        match name {
                            $($name => Ok($variant),)+
                            _ => Err(E::custom(concat!("unknown ", $desc, " variant"))),
                        }
                    }

                    fn visit_string<E: serde::de::Error>(self, name: String) -> Result<$ty, E> {
                        self.visit_str(&name)
                    }
                }
                deserializer.deserialize_str(UnitVisitor)
            }
        }
    };
}

pub(crate) use strict_unit_enum;
