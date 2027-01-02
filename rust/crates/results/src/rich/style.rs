// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Terminal styles (rich): the attribute bitset with tri-state
//! (unset/on/off) semantics, the style-definition grammar, combination
//! (`style + other`), and SGR rendering.
//!
//! Hyperlinks (`link URL`) parse and combine like Rich but are not emitted as
//! OSC 8 sequences: Rich derives the link id from `random.randint`, so its
//! link bytes are not reproducible and no AIPerf console surface uses links.
//! Markup `@` meta handlers are validated but carry no rendered effect.

use std::fmt;
use std::ops::Add;

use crate::rich::color::{Color, ColorSystem};
use crate::rich::error::RichError;
use aiperf_core::cpython_compat::repr::{is_python_whitespace, python_repr_str};

/// One style attribute, in Rich's bit order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Attribute {
    /// SGR 1.
    Bold,
    /// SGR 2.
    Dim,
    /// SGR 3.
    Italic,
    /// SGR 4.
    Underline,
    /// SGR 5.
    Blink,
    /// SGR 6.
    Blink2,
    /// SGR 7.
    Reverse,
    /// SGR 8.
    Conceal,
    /// SGR 9.
    Strike,
    /// SGR 21.
    Underline2,
    /// SGR 51.
    Frame,
    /// SGR 52.
    Encircle,
    /// SGR 53.
    Overline,
}

/// Attributes in bit order with their definition names and SGR parameters.
const ATTRIBUTES: [(Attribute, &str, &str); 13] = [
    (Attribute::Bold, "bold", "1"),
    (Attribute::Dim, "dim", "2"),
    (Attribute::Italic, "italic", "3"),
    (Attribute::Underline, "underline", "4"),
    (Attribute::Blink, "blink", "5"),
    (Attribute::Blink2, "blink2", "6"),
    (Attribute::Reverse, "reverse", "7"),
    (Attribute::Conceal, "conceal", "8"),
    (Attribute::Strike, "strike", "9"),
    (Attribute::Underline2, "underline2", "21"),
    (Attribute::Frame, "frame", "51"),
    (Attribute::Encircle, "encircle", "52"),
    (Attribute::Overline, "overline", "53"),
];

impl Attribute {
    fn bit(self) -> u16 {
        1 << (self as u16)
    }

    /// `Style.STYLE_ATTRIBUTES`: full names and abbreviations.
    fn from_word(word: &str) -> Option<Self> {
        Some(match word {
            "dim" | "d" => Self::Dim,
            "bold" | "b" => Self::Bold,
            "italic" | "i" => Self::Italic,
            "underline" | "u" => Self::Underline,
            "blink" => Self::Blink,
            "blink2" => Self::Blink2,
            "reverse" | "r" => Self::Reverse,
            "conceal" | "c" => Self::Conceal,
            "strike" | "s" => Self::Strike,
            "underline2" | "uu" => Self::Underline2,
            "frame" => Self::Frame,
            "encircle" => Self::Encircle,
            "overline" | "o" => Self::Overline,
            _ => return None,
        })
    }
}

/// A terminal style (`rich.style.Style`). Equality matches Rich's hash
/// equality — colors (including names), attribute bits, set bits, and link —
/// plus the markup `@` meta flag. Rich's own `_meta` bytes participate in its
/// `__hash__`/`__eq__`; `has_meta` is a coarser stand-in, so two styles with
/// different meta payloads compare equal here but unequal in Rich.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct Style {
    color: Option<Color>,
    bgcolor: Option<Color>,
    attributes: u16,
    set_attributes: u16,
    link: Option<String>,
    has_meta: bool,
}

impl Style {
    /// The null style (`Style.null()`), which renders nothing.
    #[must_use]
    pub fn null() -> Self {
        Self::default()
    }

    /// A style that carries markup `@` meta: non-null but renders nothing.
    pub(crate) fn meta_only() -> Self {
        Self {
            has_meta: true,
            ..Self::default()
        }
    }

    /// Return a copy with `attribute` set on or off.
    #[must_use]
    pub fn with_attribute(mut self, attribute: Attribute, enabled: bool) -> Self {
        let bit = attribute.bit();
        self.set_attributes |= bit;
        if enabled {
            self.attributes |= bit;
        } else {
            self.attributes &= !bit;
        }
        self
    }

    /// Return a copy with the foreground color replaced.
    #[must_use]
    pub fn with_color(mut self, color: Option<Color>) -> Self {
        self.color = color;
        self
    }

    /// Return a copy with the background color replaced.
    #[must_use]
    pub fn with_bgcolor(mut self, bgcolor: Option<Color>) -> Self {
        self.bgcolor = bgcolor;
        self
    }

    /// The tri-state value of an attribute: `None` when unset.
    #[must_use]
    pub fn attribute(&self, attribute: Attribute) -> Option<bool> {
        let bit = attribute.bit();
        (self.set_attributes & bit != 0).then_some(self.attributes & bit != 0)
    }

    /// Foreground color.
    #[must_use]
    pub fn color(&self) -> Option<&Color> {
        self.color.as_ref()
    }

    /// Link URL, if any.
    #[must_use]
    pub fn link(&self) -> Option<&str> {
        self.link.as_deref()
    }

    /// True for a style with no attributes, colors, link, or meta (Rich's
    /// `not bool(style)`).
    #[must_use]
    pub fn is_null(&self) -> bool {
        self.set_attributes == 0
            && self.color.is_none()
            && self.bgcolor.is_none()
            && self.link.is_none()
            && !self.has_meta
    }

    /// A style with only this style's background (`Style.background_style`).
    #[must_use]
    pub fn background_style(&self) -> Self {
        Self {
            bgcolor: self.bgcolor.clone(),
            ..Self::default()
        }
    }

    /// Parse a style definition (`Style.parse`): attribute words and
    /// abbreviations, `not <attribute>`, `<color>`, `on <color>`, and
    /// `link <url>`; `"none"` and `""` are the null style. Theme names are
    /// resolved by [`crate::rich::theme::Theme`], not here.
    pub fn parse(definition: &str) -> Result<Self, RichError> {
        if definition.trim_matches(is_python_whitespace) == "none" || definition.is_empty() {
            return Ok(Self::null());
        }
        let mut style = Self::null();
        let mut words = definition
            .split(is_python_whitespace)
            .filter(|w| !w.is_empty());
        while let Some(original_word) = words.next() {
            let word = original_word.to_lowercase();
            if word == "on" {
                let Some(next) = words.next() else {
                    return Err(RichError::StyleSyntax("color expected after 'on'".into()));
                };
                let next = next.to_lowercase();
                let color = Color::parse(&next).map_err(|error| {
                    RichError::StyleSyntax(format!(
                        "unable to parse {} as background color; {error}",
                        python_repr_str(&next)
                    ))
                })?;
                style.bgcolor = Some(color);
            } else if word == "not" {
                let next = words.next().unwrap_or("");
                let Some(attribute) = Attribute::from_word(next) else {
                    return Err(RichError::StyleSyntax(format!(
                        "expected style attribute after 'not', found {}",
                        python_repr_str(next)
                    )));
                };
                style = style.with_attribute(attribute, false);
            } else if word == "link" {
                let Some(next) = words.next() else {
                    return Err(RichError::StyleSyntax("URL expected after 'link'".into()));
                };
                style.link = Some(next.to_string());
            } else if let Some(attribute) = Attribute::from_word(&word) {
                style = style.with_attribute(attribute, true);
            } else {
                let color = Color::parse(&word).map_err(|error| {
                    RichError::StyleSyntax(format!(
                        "unable to parse {} as color; {error}",
                        python_repr_str(&word)
                    ))
                })?;
                style.color = Some(color);
            }
        }
        Ok(style)
    }

    /// Normal form of a definition (`Style.normalize`): the re-generated
    /// definition, or the stripped lower-cased input when it does not parse.
    #[must_use]
    pub fn normalize(definition: &str) -> String {
        match Self::parse(definition) {
            Ok(style) => style.to_string(),
            Err(_) => definition.trim_matches(is_python_whitespace).to_lowercase(),
        }
    }

    /// Combine `other` on top of this style (`Style._add`): `other`'s colors,
    /// set attributes, and link win.
    #[must_use]
    pub fn combine(&self, other: &Self) -> Self {
        if other.is_null() {
            return self.clone();
        }
        if self.is_null() {
            return other.clone();
        }
        Self {
            color: other.color.clone().or_else(|| self.color.clone()),
            bgcolor: other.bgcolor.clone().or_else(|| self.bgcolor.clone()),
            attributes: (self.attributes & !other.set_attributes)
                | (other.attributes & other.set_attributes),
            set_attributes: self.set_attributes | other.set_attributes,
            link: other.link.clone().or_else(|| self.link.clone()),
            has_meta: self.has_meta || other.has_meta,
        }
    }

    /// Combine a sequence left to right (`Style.combine`); null when empty.
    #[must_use]
    pub fn combine_all<'a>(styles: impl IntoIterator<Item = &'a Style>) -> Self {
        let mut iter = styles.into_iter();
        let Some(first) = iter.next() else {
            return Self::null();
        };
        iter.fold(first.clone(), |acc, style| acc.combine(style))
    }

    /// The SGR parameter list (`Style._make_ansi_codes`), e.g. `"1;31"`.
    #[must_use]
    pub fn ansi_codes(&self, color_system: ColorSystem) -> String {
        let mut sgr: Vec<String> = Vec::new();
        let attributes = self.attributes & self.set_attributes;
        if attributes != 0 {
            for (attribute, _, code) in ATTRIBUTES {
                if attributes & attribute.bit() != 0 {
                    sgr.push(code.to_string());
                }
            }
        }
        if let Some(color) = &self.color {
            sgr.extend(color.downgrade(color_system).ansi_codes(true));
        }
        if let Some(bgcolor) = &self.bgcolor {
            sgr.extend(bgcolor.downgrade(color_system).ansi_codes(false));
        }
        sgr.join(";")
    }

    /// Render `text` with this style (`Style.render`): `\x1b[<codes>m` +
    /// text + `\x1b[0m`, or the bare text when there are no codes, the text
    /// is empty, or there is no color system.
    #[must_use]
    pub fn render(&self, text: &str, color_system: Option<ColorSystem>) -> String {
        let Some(color_system) = color_system else {
            return text.to_string();
        };
        if text.is_empty() {
            return String::new();
        }
        let attrs = self.ansi_codes(color_system);
        if attrs.is_empty() {
            text.to_string()
        } else {
            format!("\x1b[{attrs}m{text}\x1b[0m")
        }
    }
}

impl Add<&Style> for &Style {
    type Output = Style;

    fn add(self, rhs: &Style) -> Style {
        self.combine(rhs)
    }
}

impl fmt::Display for Style {
    /// The re-generated definition (`str(style)`), `"none"` when empty.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut words: Vec<String> = Vec::new();
        for (attribute, name, _) in ATTRIBUTES {
            if let Some(enabled) = self.attribute(attribute) {
                words.push(if enabled {
                    name.to_string()
                } else {
                    format!("not {name}")
                });
            }
        }
        if let Some(color) = &self.color {
            words.push(color.name().to_string());
        }
        if let Some(bgcolor) = &self.bgcolor {
            words.push("on".to_string());
            words.push(bgcolor.name().to_string());
        }
        if let Some(link) = &self.link {
            words.push("link".to_string());
            words.push(link.clone());
        }
        if words.is_empty() {
            f.write_str("none")
        } else {
            f.write_str(&words.join(" "))
        }
    }
}

/// A style reference as Rich accepts it (`StyleType`): a definition or
/// theme name resolved by the console, or a concrete [`Style`].
#[derive(Debug, Clone, PartialEq)]
pub enum StyleRef {
    /// A style definition or theme name, resolved at render time.
    Name(String),
    /// A concrete style.
    Style(Style),
}

impl StyleRef {
    /// The empty definition (`""`), which resolves to the null style.
    #[must_use]
    pub fn none() -> Self {
        Self::Name(String::new())
    }

    /// Python truthiness: a non-empty name or a non-null style.
    #[must_use]
    pub fn is_set(&self) -> bool {
        match self {
            Self::Name(name) => !name.is_empty(),
            Self::Style(style) => !style.is_null(),
        }
    }
}

impl Default for StyleRef {
    fn default() -> Self {
        Self::none()
    }
}

impl From<&str> for StyleRef {
    fn from(value: &str) -> Self {
        Self::Name(value.to_string())
    }
}

impl From<String> for StyleRef {
    fn from(value: String) -> Self {
        Self::Name(value)
    }
}

impl From<Style> for StyleRef {
    fn from(value: Style) -> Self {
        Self::Style(value)
    }
}

impl fmt::Display for StyleRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Name(name) => f.write_str(name),
            Self::Style(style) => style.fmt(f),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sgr(definition: &str, system: ColorSystem) -> String {
        Style::parse(definition).unwrap().render("x", Some(system))
    }

    #[test]
    fn renders_rich_sgr_sequences() {
        // Oracle: Style.parse(d).render("x", color_system=...)
        assert_eq!(sgr("bold red", ColorSystem::Standard), "\x1b[1;31mx\x1b[0m");
        assert_eq!(
            sgr("dim italic on blue", ColorSystem::Standard),
            "\x1b[2;3;44mx\x1b[0m"
        );
        assert_eq!(sgr("not bold", ColorSystem::Standard), "x");
        assert_eq!(
            sgr("b u s #ff0000 on grey23", ColorSystem::TrueColor),
            "\x1b[1;4;9;38;2;255;0;0;48;5;237mx\x1b[0m"
        );
        assert_eq!(
            sgr("bright_cyan", ColorSystem::EightBit),
            "\x1b[96mx\x1b[0m"
        );
        assert_eq!(Style::parse("bold").unwrap().render("x", None), "x");
    }

    #[test]
    fn normalizes_definitions() {
        assert_eq!(Style::normalize("red bold"), "bold red");
        assert_eq!(Style::normalize("b"), "bold");
        assert_eq!(Style::normalize("repr.number"), "repr.number");
        assert_eq!(Style::normalize("none"), "none");
    }

    #[test]
    fn combines_with_later_style_winning() {
        let base = Style::parse("bold red").unwrap();
        let over = Style::parse("not bold blue on white").unwrap();
        assert_eq!(base.combine(&over).to_string(), "not bold blue on white");
        assert_eq!(
            Style::parse("italic").unwrap().combine(&base).to_string(),
            "bold italic red"
        );
    }

    #[test]
    fn rejects_bad_definitions() {
        assert!(Style::parse("on").is_err());
        assert!(Style::parse("not purple").is_err());
        assert!(Style::parse("bold wat").is_err());
    }
}
