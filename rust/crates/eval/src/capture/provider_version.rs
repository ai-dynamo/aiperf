// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared installed-provider version/channel admission and release normalization.

/// Maximum authored or observed version token length.
pub const MAX_VERSION_BYTES: usize = 128;

/// Admission diagnostic for a version field or its CLI flag.
pub fn validation_message(field: &str) -> String {
    format!(
        "{field} requires a valid nonempty release or channel token \
         (letters, digits, '.', '-', '+', '_'; at most {MAX_VERSION_BYTES} bytes)"
    )
}

fn is_token(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_VERSION_BYTES
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b".-+_".contains(&byte))
}

/// A release-shaped token with exactly three numeric components and optional
/// nonempty prerelease/build identifiers. Strips one leading `v`, never several.
pub fn release(value: &str) -> Option<&str> {
    let value = value.strip_prefix('v').unwrap_or(value);
    if !is_token(value) {
        return None;
    }
    let mut build = value.split('+');
    let main = build.next()?;
    let suffix = build.next();
    let valid_suffix = |value: &str| {
        value.split('.').all(|part| {
            !part.is_empty()
                && part
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
        })
    };
    if build.next().is_some() || suffix.is_some_and(|value| !valid_suffix(value)) {
        return None;
    }
    let (core, prerelease) = main
        .split_once('-')
        .map_or((main, None), |(core, suffix)| (core, Some(suffix)));
    if prerelease.is_some_and(|value| !valid_suffix(value)) {
        return None;
    }
    let mut parts = core.split('.');
    let valid = (0..3).all(|_| {
        parts
            .next()
            .is_some_and(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()))
    });
    (valid && parts.next().is_none()).then_some(value)
}

/// Admits bounded installer tokens, rejecting malformed release-shaped pins
/// while allowing provider-defined channel names.
pub fn is_valid(value: &str) -> bool {
    if !is_token(value) {
        return false;
    }
    let unprefixed = value.trim_start_matches('v');
    let core = unprefixed.split(['-', '+']).next().unwrap_or("");
    let looks_release = core.split('.').count() == 3
        && core
            .bytes()
            .all(|byte| byte.is_ascii_digit() || byte == b'.');
    !looks_release || release(value).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_pins_normalize_once_and_channels_remain_tokens() {
        assert_eq!(release("v1.2.3-beta.1+build"), Some("1.2.3-beta.1+build"));
        for value in ["vv1.2.3", "1.2.3-", "1.2.3+", "1.2.3-alpha..1"] {
            assert_eq!(release(value), None);
        }
        for value in ["latest", "stable", "custom_channel", "v1.2.3"] {
            assert!(is_valid(value));
        }
        for value in [
            "",
            "vv1.2.3",
            "vv1.2.3-beta",
            "1.2.3-",
            "x; id",
            &"x".repeat(MAX_VERSION_BYTES + 1),
        ] {
            assert!(!is_valid(value));
        }
    }
}
