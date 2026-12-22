// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `:name:` emoji codes (rich's generated emoji-code table).

use std::sync::OnceLock;

// Rich's pattern needs no backtracking, so the infallible `regex` engine
// runs it with Python's leftmost-first semantics.
use regex::{Captures, Regex};

use crate::rich::generated::emoji_codes::EMOJI;

/// Emoji presentation selector (`EmojiVariant`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmojiVariant {
    /// `-text`: U+FE0E.
    Text,
    /// `-emoji`: U+FE0F.
    Emoji,
}

impl EmojiVariant {
    fn selector(self) -> &'static str {
        match self {
            Self::Text => "\u{FE0E}",
            Self::Emoji => "\u{FE0F}",
        }
    }
}

/// Look up an emoji by its lower-case name.
#[must_use]
pub fn emoji(name: &str) -> Option<&'static str> {
    EMOJI
        .binary_search_by(|(key, _)| (*key).cmp(name))
        .ok()
        .map(|index| EMOJI[index].1)
}

fn emoji_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    // Rich's pattern verbatim; a constant exercised by the unit tests.
    REGEX.get_or_init(|| crate::literal_regex::literal_regex(r"(:(\S*?)(?:(?:\-)(emoji|text))?:)"))
}

/// Replace `:name:` / `:name-text:` / `:name-emoji:` codes
/// (`rich._emoji_replace._emoji_replace`); unknown codes stay verbatim.
#[must_use]
pub fn emoji_replace(text: &str, default_variant: Option<EmojiVariant>) -> String {
    if !text.contains(':') {
        return text.to_string();
    }
    let default_code = default_variant.map_or("", EmojiVariant::selector);
    emoji_regex()
        .replace_all(text, |captures: &Captures<'_>| {
            let full = captures.get(1).map_or("", |m| m.as_str());
            let name = captures.get(2).map_or("", |m| m.as_str()).to_lowercase();
            match emoji(&name) {
                Some(found) => {
                    let variant = match captures.get(3).map(|m| m.as_str()) {
                        Some("text") => EmojiVariant::Text.selector(),
                        Some("emoji") => EmojiVariant::Emoji.selector(),
                        _ => default_code,
                    };
                    format!("{found}{variant}")
                }
                None => full.to_string(),
            }
        })
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replaces_known_codes_only() {
        assert_eq!(emoji_replace(":rocket: go", None), "\u{1F680} go");
        assert_eq!(emoji_replace(":b:", None), "\u{1F171}");
        assert_eq!(emoji_replace("12:30:45", None), "12:30:45");
        assert_eq!(emoji_replace(":smile-text:", None), "\u{1F604}\u{FE0E}");
    }
}
