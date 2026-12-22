// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Named styles (rich's theme and default styles).

use std::collections::HashMap;

use crate::rich::generated::default_styles::DEFAULT_STYLES;
use crate::rich::style::Style;

/// A mapping of style names (e.g. `repr.number`, `table.header`) to styles.
#[derive(Debug, Clone, PartialEq)]
pub struct Theme {
    styles: HashMap<String, Style>,
}

impl Theme {
    /// Insert or replace one named style.
    pub fn insert(&mut self, name: impl Into<String>, style: Style) {
        self.styles.insert(name.into(), style);
    }

    /// Look up a named style.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&Style> {
        self.styles.get(name)
    }
}

impl Default for Theme {
    /// Rich's default theme.
    #[expect(
        clippy::panic,
        reason = "invariant: DEFAULT_STYLES is checked-in generated data that \
                  default_theme_parses_every_entry parses entry by entry"
    )]
    fn default() -> Self {
        let styles = DEFAULT_STYLES
            .iter()
            .map(|(name, definition)| {
                // Invariant: `DEFAULT_STYLES` is checked-in generated data
                // that `default_theme_parses_every_entry` parses entry by
                // entry, so this cannot fail at runtime. Rich builds its
                // default theme from parsed `Style` objects; silently
                // substituting the null style would print wrong bytes.
                let style = Style::parse(definition).unwrap_or_else(|error| {
                    panic!("generated default style {name:?} ({definition:?}): {error}")
                });
                ((*name).to_string(), style)
            })
            .collect();
        Self { styles }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_theme_parses_every_entry() {
        for (name, definition) in DEFAULT_STYLES {
            assert!(Style::parse(definition).is_ok(), "{name}: {definition}");
        }
        let theme = Theme::default();
        assert_eq!(
            theme.get("repr.number").unwrap().to_string(),
            "bold not italic cyan"
        );
    }
}
