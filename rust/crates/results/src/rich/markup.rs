// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Console markup (rich): `[style]...[/style]` tags, `[/]`
//! implicit closes, backslash escapes, emoji codes, and `@` meta handlers
//! (validated with CPython `ast.literal_eval` verdicts but not rendered).

use std::sync::OnceLock;

// Rich's markup patterns need no backtracking, so the infallible `regex`
// engine runs them with Python's leftmost-first semantics.
use regex::Regex;

use crate::rich::emoji::{EmojiVariant, emoji_replace};
use crate::rich::error::RichError;
use crate::rich::pystr::char_len;
use crate::rich::python_literal::python_literal_ok;
use crate::rich::style::{Style, StyleRef};
use crate::rich::text::{Span, Text};

#[derive(Debug, Clone)]
struct Tag {
    name: String,
    parameters: Option<String>,
}

impl Tag {
    /// `str(tag)`: the style definition the tag denotes.
    fn definition(&self) -> String {
        match &self.parameters {
            None => self.name.clone(),
            Some(parameters) => format!("{} {parameters}", self.name),
        }
    }

    /// `tag.markup`, used in error messages.
    fn markup(&self) -> String {
        match &self.parameters {
            None => format!("[{}]", self.name),
            Some(parameters) => format!("[{}={parameters}]", self.name),
        }
    }
}

fn compile(pattern: &str) -> Regex {
    // Callers pass Rich's constant patterns, exercised by the unit tests.
    crate::literal_regex::literal_regex(pattern)
}

fn tag_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| compile(r"((\\*)\[([a-z#/@][^\[]*?)])"))
}

fn escape_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| compile(r"(\\*)(\[[a-z#/@][^\[]*?])"))
}

fn handler_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| compile(r"^([\w.]*?)(\(.*?\))?$"))
}

/// Escape `markup` so it renders literally (`rich.markup.escape`).
///
/// A single trailing backslash is doubled so a tag appended directly after
/// the text cannot be escaped by it. Where the text is not followed by a tag
/// (it ends the markup string, or plain text follows), that doubled
/// backslash prints as an extra `\`; use [`escape_tags`] there.
#[must_use]
pub fn escape(markup: &str) -> String {
    let mut escaped = escape_tags(markup);
    if escaped.ends_with('\\') && !escaped.ends_with("\\\\") {
        escaped.push('\\');
    }
    escaped
}

/// Escape the tag-like spans of `text` (`rich.markup.escape` without its
/// trailing-backslash rule), for text that no tag immediately follows.
#[must_use]
pub fn escape_tags(text: &str) -> String {
    escape_regex()
        .replace_all(text, |captures: &regex::Captures<'_>| {
            let backslashes = captures.get(1).map_or("", |m| m.as_str());
            let tag = captures.get(2).map_or("", |m| m.as_str());
            format!("{backslashes}{backslashes}\\{tag}")
        })
        .into_owned()
}

enum Token {
    Text(String),
    Tag(Tag),
}

/// Tokenize markup into `(char position, token)` pairs (`markup._parse`).
fn parse(markup: &str) -> Vec<(usize, Token)> {
    let mut out = Vec::new();
    let mut position = 0usize;
    // Byte offsets visited below never decrease, so char positions are
    // counted incrementally instead of from the start for every tag.
    let (mut counted_byte, mut counted_chars) = (0usize, 0usize);
    let mut char_pos = |byte: usize| {
        counted_chars += char_len(&markup[counted_byte..byte]);
        counted_byte = byte;
        counted_chars
    };
    for captures in tag_regex().captures_iter(markup) {
        let (Some(full), Some(tag_text)) = (captures.get(1), captures.get(3)) else {
            continue;
        };
        let escapes = captures.get(2).map_or("", |m| m.as_str());
        let mut start = full.start();
        let end = full.end();
        if start > position {
            out.push((
                char_pos(start),
                Token::Text(markup[position..start].to_string()),
            ));
        }
        if !escapes.is_empty() {
            let backslashes = escapes.len() / 2;
            let escaped = escapes.len() % 2;
            if backslashes > 0 {
                out.push((char_pos(start), Token::Text("\\".repeat(backslashes))));
                start += backslashes * 2;
            }
            if escaped > 0 {
                out.push((
                    char_pos(start),
                    Token::Text(full.as_str()[escapes.len()..].to_string()),
                ));
                position = end;
                continue;
            }
        }
        let tag_text = tag_text.as_str();
        let tag = match tag_text.split_once('=') {
            Some((name, parameters)) => Tag {
                name: name.to_string(),
                parameters: Some(parameters.to_string()),
            },
            None => Tag {
                name: tag_text.to_string(),
                parameters: None,
            },
        };
        out.push((char_pos(start), Token::Tag(tag)));
        position = end;
    }
    if position < markup.len() {
        out.push((
            char_pos(position),
            Token::Text(markup[position..].to_string()),
        ));
    }
    out
}

/// Validate an `@handler` tag's parameters exactly where Rich would raise.
fn check_meta(open_tag: &Tag) -> Result<(), RichError> {
    let Some(raw) = &open_tag.parameters else {
        return Ok(());
    };
    if raw.is_empty() {
        return Ok(());
    }
    let mut parameters = raw.trim().to_string();
    if let Some(arguments) = handler_regex()
        .captures(&parameters)
        .map(|captures| captures.get(2).map_or("()", |m| m.as_str()).to_string())
    {
        parameters = arguments;
    }
    if python_literal_ok(&parameters) {
        Ok(())
    } else {
        Err(RichError::Markup(format!(
            "error parsing {parameters:?} in {raw:?}"
        )))
    }
}

/// Render console markup into [`Text`] (`rich.markup.render`).
pub fn render(
    markup: &str,
    style: StyleRef,
    emoji: bool,
    emoji_variant: Option<EmojiVariant>,
) -> Result<Text, RichError> {
    if !markup.contains('[') {
        let plain = if emoji {
            emoji_replace(markup, emoji_variant)
        } else {
            markup.to_string()
        };
        return Ok(Text::with_style(&plain, style));
    }
    let mut text = Text::with_style("", style);
    let mut style_stack: Vec<(usize, Tag)> = Vec::new();
    let mut spans: Vec<Span> = Vec::new();
    for (position, token) in parse(markup) {
        match token {
            Token::Text(plain) => {
                let plain = plain.replace("\\[", "[");
                // Rich passes no default variant for text between tags.
                let plain = if emoji {
                    emoji_replace(&plain, None)
                } else {
                    plain
                };
                text.append_str(&plain, None);
            }
            Token::Tag(tag) => {
                if let Some(closing) = tag.name.strip_prefix('/') {
                    let style_name = closing.trim();
                    let (start, open_tag) = if style_name.is_empty() {
                        style_stack.pop().ok_or_else(|| {
                            RichError::Markup(format!(
                                "closing tag '[/]' at position {position} has nothing to close"
                            ))
                        })?
                    } else {
                        let style_name = Style::normalize(style_name);
                        let index = style_stack
                            .iter()
                            .rposition(|(_, open)| open.name == style_name)
                            .ok_or_else(|| {
                                RichError::Markup(format!(
                                    "closing tag '{}' at position {position} doesn't match any open tag",
                                    tag.markup()
                                ))
                            })?;
                        style_stack.remove(index)
                    };
                    if open_tag.name.starts_with('@') {
                        check_meta(&open_tag)?;
                        spans.push(Span::new(start, text.len(), Style::meta_only()));
                    } else {
                        spans.push(Span::new(start, text.len(), open_tag.definition()));
                    }
                } else {
                    let normalized = Tag {
                        name: Style::normalize(&tag.name),
                        parameters: tag.parameters,
                    };
                    style_stack.push((text.len(), normalized));
                }
            }
        }
    }
    let text_length = text.len();
    while let Some((start, tag)) = style_stack.pop() {
        let definition = tag.definition();
        if !definition.is_empty() {
            spans.push(Span::new(start, text_length, definition));
        }
    }
    spans.reverse();
    spans.sort_by_key(|span| span.start);
    text.set_spans(spans);
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spans(markup: &str) -> (String, Vec<(usize, usize, String)>) {
        let text = render(markup, StyleRef::none(), true, None).unwrap();
        (
            text.plain().to_string(),
            text.spans()
                .iter()
                .map(|s| (s.start, s.end, s.style.to_string()))
                .collect(),
        )
    }

    #[test]
    fn renders_like_rich() {
        // Oracle: rich.markup.render(m) -> (plain, spans)
        assert_eq!(
            spans("[bold red]Hi[/] [i]x[/i] \\[lit] :rocket:"),
            (
                "Hi x [lit] \u{1F680}".to_string(),
                vec![(0, 2, "bold red".to_string()), (3, 4, "italic".to_string())]
            )
        );
        assert_eq!(
            spans("[b]a[u]b[/b]c"),
            (
                "abc".to_string(),
                vec![(0, 2, "bold".to_string()), (1, 3, "underline".to_string())]
            )
        );
        assert!(render("[/x]", StyleRef::none(), true, None).is_err());
        assert!(render("[/]", StyleRef::none(), true, None).is_err());
    }

    #[test]
    fn escapes_markup() {
        assert_eq!(escape("[bold]x"), "\\[bold]x");
        assert_eq!(escape("a\\"), "a\\\\");
    }
}
