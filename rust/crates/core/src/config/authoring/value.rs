// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Source-neutral authored-value provenance and preparation.

/// Source-neutral provenance for an auto-detectable authoring field.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AuthoredValue<T> {
    /// The field was not authored and receives the canonical default.
    Absent,
    /// The field was authored as automatic and may be detected during preparation.
    Auto,
    /// The field was explicitly authored and must not be replaced.
    Explicit(T),
}

/// One resolved serializable value plus non-serializable preparation evidence.
#[derive(Debug, Eq, PartialEq)]
pub struct PreparedValue<T, D> {
    pub value: T,
    pub detection: Option<D>,
}

impl<T> Default for AuthoredValue<T> {
    /// A field no source authored.
    fn default() -> Self {
        Self::Absent
    }
}

impl<T> AuthoredValue<T> {
    /// The explicitly authored value, if any.
    pub fn explicit(&self) -> Option<&T> {
        match self {
            Self::Explicit(value) => Some(value),
            Self::Absent | Self::Auto => None,
        }
    }

    /// Whether any source authored this value (`Auto` or `Explicit`).
    pub fn is_authored(&self) -> bool {
        !matches!(self, Self::Absent)
    }

    /// Combine source values without allowing unresolved provenance to weaken
    /// an existing explicit authored value.
    pub fn overlay(self, overlay: Self) -> Self {
        match overlay {
            Self::Explicit(_) => overlay,
            Self::Auto if matches!(self, Self::Absent) => Self::Auto,
            Self::Absent | Self::Auto => self,
        }
    }

    /// Resolve this value exactly once during native preparation.
    pub fn prepare<D, E>(
        self,
        default: impl FnOnce() -> T,
        detect: impl FnOnce() -> std::result::Result<(T, D), E>,
    ) -> std::result::Result<PreparedValue<T, D>, E> {
        match self {
            Self::Absent => Ok(PreparedValue {
                value: default(),
                detection: None,
            }),
            Self::Auto => {
                let (value, detection) = detect()?;
                Ok(PreparedValue {
                    value,
                    detection: Some(detection),
                })
            }
            Self::Explicit(value) => Ok(PreparedValue {
                value,
                detection: None,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{AuthoredValue, PreparedValue};

    #[test]
    fn authored_value_has_three_provenance_states() {
        let absent: AuthoredValue<u32> = AuthoredValue::Absent;
        let auto: AuthoredValue<u32> = AuthoredValue::Auto;
        let explicit = AuthoredValue::Explicit(7);

        assert_eq!(absent, AuthoredValue::Absent);
        assert_eq!(auto, AuthoredValue::Auto);
        assert_eq!(explicit, AuthoredValue::Explicit(7));
    }

    #[test]
    fn explicit_overlay_replaces_every_existing_state() {
        assert_eq!(
            AuthoredValue::Absent.overlay(AuthoredValue::Explicit(1)),
            AuthoredValue::Explicit(1)
        );
        assert_eq!(
            AuthoredValue::Auto.overlay(AuthoredValue::Explicit(1)),
            AuthoredValue::Explicit(1)
        );
        assert_eq!(
            AuthoredValue::Explicit(2).overlay(AuthoredValue::Explicit(1)),
            AuthoredValue::Explicit(1)
        );
    }

    #[test]
    fn auto_or_absent_cannot_weaken_an_existing_explicit_value() {
        let explicit = AuthoredValue::Explicit("yaml");

        assert_eq!(explicit.clone().overlay(AuthoredValue::Absent), explicit);
        assert_eq!(
            explicit.overlay(AuthoredValue::Auto),
            AuthoredValue::Explicit("yaml")
        );
    }

    #[test]
    fn auto_overlay_replaces_absent() {
        assert_eq!(
            AuthoredValue::<u32>::Absent.overlay(AuthoredValue::Auto),
            AuthoredValue::Auto
        );
    }

    #[test]
    fn absent_preparation_calls_default_only() {
        let mut defaults = 0;
        let mut detections = 0;
        let prepared: PreparedValue<_, &'static str> = AuthoredValue::Absent
            .prepare(
                || {
                    defaults += 1;
                    11
                },
                || {
                    detections += 1;
                    Ok::<_, &'static str>((22, "detected"))
                },
            )
            .expect("absent preparation cannot fail");

        assert_eq!(prepared.value, 11);
        assert_eq!(prepared.detection, None);
        assert_eq!(defaults, 1);
        assert_eq!(detections, 0);
    }

    #[test]
    fn auto_preparation_calls_detection_only() {
        let mut defaults = 0;
        let mut detections = 0;
        let prepared: PreparedValue<_, &'static str> = AuthoredValue::Auto
            .prepare(
                || {
                    defaults += 1;
                    11
                },
                || {
                    detections += 1;
                    Ok::<_, &'static str>((22, "detected"))
                },
            )
            .expect("detection succeeds");

        assert_eq!(prepared.value, 22);
        assert_eq!(prepared.detection, Some("detected"));
        assert_eq!(defaults, 0);
        assert_eq!(detections, 1);
    }

    #[test]
    fn explicit_preparation_calls_neither_default_nor_detection() {
        let mut defaults = 0;
        let mut detections = 0;
        let prepared: PreparedValue<_, &'static str> = AuthoredValue::Explicit(33)
            .prepare(
                || {
                    defaults += 1;
                    11
                },
                || {
                    detections += 1;
                    Ok::<_, &'static str>((22, "detected"))
                },
            )
            .expect("explicit preparation cannot fail");

        assert_eq!(prepared.value, 33);
        assert_eq!(prepared.detection, None);
        assert_eq!(defaults, 0);
        assert_eq!(detections, 0);
    }

    #[test]
    fn auto_preparation_propagates_detection_failure() {
        let error = AuthoredValue::<u32>::Auto
            .prepare(|| 11, || Err::<(u32, ()), _>("offline"))
            .expect_err("detection failure must be returned");

        assert_eq!(error, "offline");
    }
}
