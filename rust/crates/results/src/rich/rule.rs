// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! rich's horizontal rule (`Rule`): a full-width divider line
//! with an optional in-line title (`left`/`center`/`right`-aligned).

use crate::rich::align::AlignMethod;
use crate::rich::cells::{cell_len, set_cell_size};
use crate::rich::console::{Console, ConsoleOptions, RenderStrOptions};
use crate::rich::error::RichError;
use crate::rich::measure::Measurement;
use crate::rich::panel::TextType;
use crate::rich::renderable::Renderable;
use crate::rich::segment::Segment;
use crate::rich::style::StyleRef;
use crate::rich::text::{Overflow, Text};

/// A horizontal rule with an optional in-line title (`rich.rule.Rule`).
///
/// Rendering is rich-exact, including the center path's deliberately
/// lopsided arithmetic: `left(side_width - 1) + " " + title + " " +
/// right(width - left - title)` assembles one cell more than the width,
/// and the final cell-size fit crops it, leaving the right side one line
/// character longer than the left.
pub struct Rule {
    /// The in-line title; a plain line renders when it is empty.
    pub title: TextType,
    /// Line character(s) (default `"─"`); must be at least one cell wide.
    pub characters: String,
    /// Line style (default theme `rule.line`; markup titles carry
    /// theme `rule.text`).
    pub style: StyleRef,
    /// String appended after rendering (default `"\n"`).
    pub end: String,
    /// Title alignment inside the line.
    pub align: AlignMethod,
}

impl Rule {
    /// `Rule()` defaults: `characters="─"`, `style="rule.line"`,
    /// `end="\n"`, `align="center"`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            title: TextType::Markup(String::new()),
            characters: "─".to_owned(),
            style: StyleRef::Name("rule.line".to_owned()),
            end: "\n".to_owned(),
            align: AlignMethod::Center,
        }
    }

    /// Set the in-line title.
    #[must_use]
    pub fn with_title(mut self, title: impl Into<TextType>) -> Self {
        self.title = title.into();
        self
    }

    /// Set the line character(s).
    #[must_use]
    pub fn with_characters(mut self, characters: impl Into<String>) -> Self {
        self.characters = characters.into();
        self
    }

    /// Set the line style.
    #[must_use]
    pub fn with_style(mut self, style: impl Into<StyleRef>) -> Self {
        self.style = style.into();
        self
    }

    /// Set the string appended after rendering.
    #[must_use]
    pub fn with_end(mut self, end: impl Into<String>) -> Self {
        self.end = end.into();
        self
    }

    /// Set the title alignment.
    #[must_use]
    pub fn with_align(mut self, align: AlignMethod) -> Self {
        self.align = align;
        self
    }

    /// The plain full-width line (`Rule._rule_line`): the character repeated
    /// beyond the width, truncated back to it, then fit to exactly `width`
    /// cells. Rich repeats `self.characters` here even under `ascii_only`
    /// (only `chars_len`, the repeat divisor, comes from the fallback), so
    /// an untitled rule keeps its authored line character.
    fn rule_line(&self, chars_len: usize, width: i64) -> Text {
        let repeated = self
            .characters
            .repeat((width / chars_len as i64 + 1) as usize);
        let mut line = Text::with_style(&repeated, self.style.clone());
        line.truncate(width, None, false);
        line.set_plain(&set_cell_size(line.plain(), width as usize));
        line
    }
}

impl Default for Rule {
    fn default() -> Self {
        Self::new()
    }
}

impl Renderable for Rule {
    fn render(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Vec<Segment>, RichError> {
        if cell_len(&self.characters) < 1 {
            return Err(RichError::Document(
                "'characters' argument must have a cell width of at least 1".to_owned(),
            ));
        }
        let width = options.max_width;
        // A non-ASCII line character falls back to "-" under `ascii_only`
        // for the titled paths; the plain line keeps the authored character
        // (see `rule_line`).
        let characters = std::borrow::Cow::Borrowed(self.characters.as_str());
        let characters = if options.ascii_only && !self.characters.is_ascii() {
            std::borrow::Cow::Borrowed("-")
        } else {
            characters
        };
        let chars_len = cell_len(&characters);
        if !self.title.is_set() {
            return console.render(&self.rule_line(chars_len, width), options);
        }

        // A markup title renders through `render_str` carrying `rule.text`;
        // a finished `Text` is cloned, since rich mutates the caller's
        // object in place only because Python hands it a reference.
        let mut title_text = match &self.title {
            TextType::Markup(markup) => console.render_str(
                markup,
                &RenderStrOptions {
                    style: StyleRef::Name("rule.text".to_owned()),
                    ..RenderStrOptions::default()
                },
            )?,
            TextType::Text(text) => text.clone(),
        };
        title_text.set_plain(&title_text.plain().replace('\n', " "));
        title_text.expand_tabs(None);

        let required_space = if self.align == AlignMethod::Center {
            4
        } else {
            2
        };
        let truncate_width = (width - required_space).max(0);
        if truncate_width == 0 {
            return console.render(&self.rule_line(chars_len, width), options);
        }

        let mut rule_text = Text::new("");
        rule_text.end = self.end.clone();
        match self.align {
            AlignMethod::Center => {
                title_text.truncate(truncate_width, Some(Overflow::Ellipsis), false);
                let title_len = cell_len(title_text.plain()) as i64;
                let side_width = (width - title_len) / 2;
                let mut left =
                    Text::new(&characters.repeat((side_width / chars_len as i64 + 1) as usize));
                left.truncate(side_width - 1, None, false);
                let right_length = width - cell_len(left.plain()) as i64 - title_len;
                let mut right =
                    Text::new(&characters.repeat((side_width / chars_len as i64 + 1) as usize));
                right.truncate(right_length, None, false);
                rule_text.append_str(&format!("{} ", left.plain()), Some(self.style.clone()));
                rule_text.append_text(&title_text);
                rule_text.append_str(&format!(" {}", right.plain()), Some(self.style.clone()));
            }
            AlignMethod::Left => {
                title_text.truncate(truncate_width, Some(Overflow::Ellipsis), false);
                rule_text.append_text(&title_text);
                rule_text.append_str(" ", None);
                let fill = width - rule_text.cell_len() as i64;
                rule_text.append_str(
                    &characters.repeat(fill.max(0) as usize),
                    Some(self.style.clone()),
                );
            }
            AlignMethod::Right => {
                title_text.truncate(truncate_width, Some(Overflow::Ellipsis), false);
                let fill = width - cell_len(title_text.plain()) as i64 - 1;
                rule_text.append_str(
                    &characters.repeat(fill.max(0) as usize),
                    Some(self.style.clone()),
                );
                rule_text.append_str(" ", None);
                rule_text.append_text(&title_text);
            }
        }
        rule_text.set_plain(&set_cell_size(rule_text.plain(), width as usize));
        console.render(&rule_text, options)
    }

    fn measure(
        &self,
        _console: &Console,
        _options: &ConsoleOptions,
    ) -> Result<Option<Measurement>, RichError> {
        Ok(Some(Measurement::new(1, 1)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rich::console::{ConsoleConfig, Encoder};

    /// Render `rule` on a fresh width-`width` console and return the plain
    /// export, matching the reference outputs captured from rich 14.x
    /// (`Console(width=..., record=True)` + `export_text(styles=False)`).
    fn plain(rule: &Rule, width: usize, ascii_only: bool) -> String {
        let console = Console::new(ConsoleConfig::new(width));
        let mut options = console.options();
        options.ascii_only = ascii_only;
        let segments = rule.render(&console, &options).expect("render");
        let text = crate::rich::console::PlainTextEncoder.encode(&segments);
        assert!(
            text.ends_with('\n'),
            "the rule's end is a newline: {text:?}"
        );
        text
    }

    #[test]
    fn plain_rule_fills_the_width() {
        assert_eq!(
            plain(&Rule::new(), 40, false),
            "────────────────────────────────────────\n"
        );
    }

    #[test]
    fn centered_title_leaves_the_right_side_one_character_longer() {
        // Rich's center arithmetic assembles one cell more than the width
        // and the final cell-size fit crops it, so the right side ends a
        // line character longer than the left.
        assert_eq!(
            plain(&Rule::new().with_title("Caveats"), 40, false),
            "─────────────── Caveats ────────────────\n"
        );
    }

    #[test]
    fn left_and_right_aligned_titles() {
        assert_eq!(
            plain(
                &Rule::new()
                    .with_title("Artifacts")
                    .with_align(AlignMethod::Left),
                40,
                false
            ),
            "Artifacts ──────────────────────────────\n"
        );
        assert_eq!(
            plain(
                &Rule::new()
                    .with_title("Run Results")
                    .with_align(AlignMethod::Right),
                40,
                false
            ),
            "──────────────────────────── Run Results\n"
        );
    }

    #[test]
    fn custom_characters_and_ellipsis_truncation() {
        assert_eq!(
            plain(
                &Rule::new().with_title("Divider").with_characters("="),
                30,
                false
            ),
            "========== Divider ===========\n"
        );
        // A title that cannot fit even truncated-with-ellipsis falls back
        // to the plain line (width - required_space == 0).
        assert_eq!(
            plain(&Rule::new().with_title("Hello, World"), 4, false),
            "────\n"
        );
        assert_eq!(
            plain(
                &Rule::new().with_title("A Very Long Title Indeed"),
                10,
                false
            ),
            "─ A Ver… ─\n"
        );
    }

    #[test]
    fn ascii_only_titled_rules_fall_back_to_dash() {
        // References captured from rich with `ConsoleOptions(encoding="ascii")`
        // at width 24; the titled paths use the "-" fallback, and the right
        // side again ends one cell longer.
        assert_eq!(
            plain(&Rule::new().with_title("Caveats"), 24, true),
            "------- Caveats --------\n"
        );
        assert_eq!(
            plain(&Rule::new().with_title("Hello, World"), 24, true),
            "----- Hello, World -----\n"
        );
        // A title that cannot fit even truncated falls back to the plain
        // line, which repeats the authored character even under
        // `ascii_only`.
        assert_eq!(
            plain(&Rule::new().with_title("Hello, World"), 4, true),
            "────\n"
        );
    }

    #[test]
    fn ascii_only_untitled_rule_keeps_the_authored_character() {
        // Rich's `_rule_line` repeats `self.characters`, not the fallback,
        // so an untitled rule keeps its line character under `ascii_only`.
        assert_eq!(plain(&Rule::new(), 24, true), "────────────────────────\n");
    }

    #[test]
    fn empty_characters_refuse() {
        let console = Console::new(ConsoleConfig::new(40));
        let rule = Rule::new().with_characters("");
        let error = rule.render(&console, &console.options()).unwrap_err();
        assert!(
            error.to_string().contains("cell width of at least 1"),
            "{error}"
        );
    }
}
