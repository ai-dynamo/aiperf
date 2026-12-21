// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict Hugging Face chat-template rendering for client input accounting.
//!
//! The oracle counts templated input with transformers'
//! `apply_chat_template(messages, tokenize=True, add_generation_prompt=True)`:
//! it renders the request's messages exactly as given, and any exception —
//! including a template's own `raise_exception` — makes the caller count the
//! bare extraction instead. [`StrictChatTemplate`] reproduces that contract
//! with a minijinja environment configured like transformers' chat-template
//! environment (`utils/chat_template_utils.py` `_cached_compile_jinja_template`):
//! `trim_blocks`, `lstrip_blocks`, loop controls, the `{% generation %}` tag,
//! a `tojson` that is plain `json.dumps(ensure_ascii=False)` with its
//! `indent`/`separators`/`sort_keys`/`ensure_ascii` keywords, and the
//! `raise_exception`/`strftime_now` globals. Messages are never rewritten, so a
//! shape the template rejects fails here exactly as it does under transformers.

use std::fmt::Write as _;
use std::time::SystemTime;

use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Kwargs, Serde};
use minijinja::{Environment, Error, ErrorKind, Value as JinjaValue, context};
use serde::Serialize as _;
use serde_json::{Map, Value};

/// Name the selected template is registered under.
const TEMPLATE_NAME: &str = "chat";

/// transformers' `SPECIAL_TOKENS_ATTRIBUTES`: the named special tokens its
/// `special_tokens_map` hands every chat-template render.
const SPECIAL_TOKEN_ATTRIBUTES: &[&str] = &[
    "bos_token",
    "eos_token",
    "unk_token",
    "sep_token",
    "pad_token",
    "cls_token",
    "mask_token",
];

/// One model directory's compiled chat template and its render-time variables.
#[derive(Debug)]
pub(crate) struct StrictChatTemplate {
    env: Environment<'static>,
    /// transformers' `special_tokens_map`, passed to every render.
    special_tokens: JinjaValue,
    /// The template can read the wall clock through `strftime_now`.
    dynamic: bool,
}

impl StrictChatTemplate {
    /// Select and compile a model directory's chat template.
    ///
    /// A sibling `chat_template.jinja` takes priority over the inline
    /// `tokenizer_config.json` key (an inline `null` counts as absent), and a
    /// multi-template serialization selects its no-tools `"default"` entry, as
    /// transformers does. Returns `None` when no template is found or it does
    /// not compile; callers then count bare text.
    pub(crate) fn load(
        directory: &std::path::Path,
        tokenizer_config: Option<&Value>,
        special_tokens_map: Option<&Value>,
    ) -> Option<Self> {
        let inline_source = tokenizer_config
            .and_then(|config| config.get("chat_template"))
            .and_then(select_default_template);
        let fallback = if inline_source.is_some() {
            "inline template"
        } else {
            "bare-text counting"
        };
        let sidecar = directory.join("chat_template.jinja");
        let source =
            match super::metadata::read_bounded(&sidecar, super::metadata::MAX_METADATA_BYTES) {
                Ok(Some(bytes)) => match String::from_utf8(bytes) {
                    Ok(source) => Some(source),
                    Err(error) => {
                        // Invalid UTF-8 is a present-but-unreadable declaration, not
                        // an absent sidecar. Report the fallback the caller will
                        // actually use: inline when available, bare text otherwise.
                        tracing::warn!(
                            path = %sidecar.display(),
                            %error,
                            fallback,
                            "ignoring non-UTF-8 chat-template sidecar"
                        );
                        None
                    }
                },
                Ok(None) => None,
                Err(error) => {
                    // A present sidecar that cannot be read or is past the read
                    // bound is not an absent one: name the actual fallback so a
                    // silently different prompt template cannot change the count.
                    tracing::warn!(
                        path = %sidecar.display(),
                        %error,
                        fallback,
                        "ignoring unreadable chat-template sidecar"
                    );
                    None
                }
            };
        let source = match source {
            Some(source) => source,
            None => inline_source?,
        };
        // Conservatively opt out even when the name appears in a comment or a
        // conditional branch.
        let dynamic = source.contains("strftime_now");
        let mut env = Environment::new();
        // transformers compiles chat templates with `trim_blocks` and
        // `lstrip_blocks`. A builder that only sets whitespace flags has no
        // delimiters to validate, so `build` cannot fail here.
        env.set_syntax(
            SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()
                .ok()?,
        );
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", tojson);
        env.add_function("raise_exception", raise_exception);
        if let Err(error) = env.add_template_owned(TEMPLATE_NAME, rewrite_generation_tags(&source))
        {
            // Loaded once per tokenizer, so this warns once; every templated
            // count for this tokenizer then falls back to bare text.
            tracing::warn!(
                directory = %directory.display(),
                %error,
                "chat template does not compile; templated input counts fall back to bare text"
            );
            return None;
        }
        Some(Self {
            env,
            special_tokens: special_tokens(tokenizer_config, special_tokens_map),
            dynamic,
        })
    }

    /// Whether rendering reads the wall clock.
    pub(crate) fn is_dynamic(&self) -> bool {
        self.dynamic
    }

    /// Render `messages` unmodified, with `strftime_now` reading `now`.
    ///
    /// `None` when the template raises or otherwise fails to render, which the
    /// caller turns into the bare-text fallback.
    pub(crate) fn render(
        &self,
        messages: &[Value],
        add_generation_prompt: bool,
        now: SystemTime,
    ) -> Option<String> {
        let template = self.env.get_template(TEMPLATE_NAME).ok()?;
        let now = chrono::DateTime::<chrono::Local>::from(now);
        // A context variable shadows a global of the same name, so binding the
        // function per render pins every `strftime_now` call to one instant.
        let strftime_now = JinjaValue::from_function(move |format: &str| {
            let mut text = String::new();
            write!(text, "{}", now.format(format)).map_err(|_| {
                Error::new(
                    ErrorKind::InvalidOperation,
                    format!("invalid strftime format {format:?}"),
                )
            })?;
            Ok::<_, Error>(JinjaValue::from_safe_string(text))
        });
        template
            .render(context! {
                messages => JinjaValue::from(Serde(messages)),
                tools => (),
                documents => (),
                add_generation_prompt => add_generation_prompt,
                strftime_now => strftime_now,
                ..self.special_tokens.clone()
            })
            .inspect_err(|error| {
                // Kind and line only: a template's raise message can embed
                // request content.
                tracing::debug!(
                    kind = ?error.kind(),
                    line = ?error.line(),
                    "chat template render failed"
                );
            })
            .ok()
    }
}

/// Select the template a no-tools render uses from the inline config value:
/// a string as-is, `{"default": ...}` (transformers v5 `save_pretrained`), or
/// the older list of `{"name", "template"}` entries.
fn select_default_template(value: &Value) -> Option<String> {
    match value {
        Value::String(source) => Some(source.clone()),
        Value::Object(map) => map.get("default")?.as_str().map(str::to_owned),
        Value::Array(entries) => entries
            .iter()
            .find(|entry| entry.get("name").and_then(Value::as_str) == Some("default"))?
            .get("template")?
            .as_str()
            .map(str::to_owned),
        _ => None,
    }
}

/// transformers' `AssistantTracker` extension renders a `{% generation %}`
/// block's body unchanged; minijinja has no such tag. Each marker becomes an
/// always-true `if` block with the same whitespace-control markers, so
/// `{%- generation -%}` trims and `trim_blocks`/`lstrip_blocks` apply exactly
/// as they do to the original block tag.
fn rewrite_generation_tags(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut index = 0;
    while index < source.len() {
        let rest = &source[index..];
        let Some(offset) = [rest.find("{%"), rest.find("{{"), rest.find("{#")]
            .into_iter()
            .flatten()
            .min()
        else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..offset]);
        let at = index + offset;
        let tail = &source[at..];

        // Comments and expressions are data as far as this rewrite is
        // concerned, as is everything a `raw` block protects: a `{% generation %}`
        // inside any of them is literal template text, not a marker.
        let closed = if tail.starts_with("{#") {
            // A comment ends at the first `#}`; quotation marks inside it have no
            // quoting semantics, so an apostrophe must not hide the terminator.
            source[at + 2..]
                .find("#}")
                .map(|offset| at + 2 + offset + 2)
        } else if tail.starts_with("{{") {
            find_close(source, at + 2, "}}")
        } else {
            find_close(source, at + 2, "%}")
        };
        let Some(end) = closed else {
            out.push_str(tail);
            break;
        };

        if tail.starts_with("{%")
            && let Some((name, tag_end)) = statement_tag(source, at)
            && name == "raw"
        {
            match find_raw_end(source, tag_end) {
                Some(raw_end) => {
                    out.push_str(&source[at..raw_end]);
                    index = raw_end;
                }
                None => {
                    out.push_str(tail);
                    break;
                }
            }
            continue;
        }

        if tail.starts_with("{%")
            && let Some((len, open_trim, is_end, close_trim)) = generation_tag(tail)
        {
            out.push_str(if open_trim { "{%-" } else { "{%" });
            out.push_str(if is_end { " endif " } else { " if true " });
            out.push_str(if close_trim { "-%}" } else { "%}" });
            index = at + len;
            continue;
        }

        out.push_str(&source[at..end]);
        index = end;
    }
    out
}

/// Byte index just past the first `close` at or after `from`, skipping quoted
/// literals so a delimiter inside a string does not end the construct early.
///
/// Walks bytes rather than slicing the `str` at every step: an index inside a
/// multi-byte character is not a char boundary, and slicing there would panic on
/// any template containing non-ASCII before a delimiter.
fn find_close(source: &str, from: usize, close: &str) -> Option<usize> {
    let bytes = source.as_bytes();
    let close = close.as_bytes();
    let mut index = from;
    let mut quote = None;
    while index < bytes.len() {
        let byte = bytes[index];
        match quote {
            Some(open) => {
                if byte == b'\\' {
                    index += 2;
                    continue;
                }
                if byte == open {
                    quote = None;
                }
            }
            None => {
                if byte == b'\'' || byte == b'"' {
                    quote = Some(byte);
                } else if bytes[index..].starts_with(close) {
                    return Some(index + close.len());
                }
            }
        }
        index += 1;
    }
    None
}

/// Parse the statement tag at `at` (which must point at `{%`): its name and the
/// byte index just past `%}`.
///
/// The grammar is Jinja's: `{%`, an optional `-`/`+` whitespace-control marker,
/// whitespace, the name, then only whitespace and an optional closing
/// whitespace-control marker before `%}`. Anything else after the name makes the
/// tag unparseable, which is what stops `{% endraw_not_a_tag %}` and
/// `{% endraw ignored %}` from ending a raw block that Jinja keeps open.
fn statement_tag(source: &str, at: usize) -> Option<(&str, usize)> {
    let bytes = source.as_bytes();
    let mut cursor = at + 2;
    if matches!(bytes.get(cursor), Some(b'-') | Some(b'+')) {
        cursor += 1;
    }
    // MiniJinja parses tag whitespace with `char::is_ascii_whitespace`, which
    // includes the form feed, so a hand-listed space/tab/newline/CR set would
    // miss `{%\u{c}raw %}`. It excludes the vertical tab, and so does this —
    // Jinja2 accepts a vertical tab here, which is one more minijinja-vs-jinja2
    // engine residual rather than a divergence this scanner should copy.
    while bytes.get(cursor).is_some_and(u8::is_ascii_whitespace) {
        cursor += 1;
    }
    let name_start = cursor;
    while bytes
        .get(cursor)
        .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
    {
        cursor += 1;
    }
    if cursor == name_start {
        return None;
    }
    let name = &source[name_start..cursor];
    while bytes.get(cursor).is_some_and(u8::is_ascii_whitespace) {
        cursor += 1;
    }
    if matches!(bytes.get(cursor), Some(b'-') | Some(b'+')) {
        cursor += 1;
    }
    source[cursor..]
        .starts_with("%}")
        .then_some((name, cursor + 2))
}

/// Byte index just past the `{% endraw %}` closing the raw block that starts at
/// `from`.
///
/// Raw content is not parsed as statements, so the terminator is recognised the
/// way Jinja's raw lexer does it: at each `{%`, parse a statement tag and accept
/// it only when its name is exactly `endraw`. When the tag does not parse, or its
/// name differs, only the `{%` is consumed and scanning continues — so a `{%`
/// inside raw data cannot hide the real terminator, and a longer name such as
/// `endraw_not_a_tag` cannot end the block early.
fn find_raw_end(source: &str, from: usize) -> Option<usize> {
    let mut index = from;
    loop {
        let offset = source[index..].find("{%")?;
        let at = index + offset;
        if let Some((name, end)) = statement_tag(source, at)
            && name == "endraw"
        {
            return Some(end);
        }
        index = at + 2;
    }
}

/// Parse `{%[-] [end]generation [-]%}` at the start of `tag`: its byte
/// length, leading trim, whether it closes the block, and trailing trim.
fn generation_tag(tag: &str) -> Option<(usize, bool, bool, bool)> {
    let body = tag.strip_prefix("{%")?;
    let (open_trim, body) = match body.strip_prefix('-') {
        Some(body) => (true, body),
        None => (false, body),
    };
    let body = body.trim_start();
    let (end, body) = match body.strip_prefix("endgeneration") {
        Some(body) => (true, body),
        None => (false, body.strip_prefix("generation")?),
    };
    let body = body.trim_start();
    let (close_trim, body) = match body.strip_prefix('-') {
        Some(body) => (true, body),
        None => (false, body),
    };
    let body = body.strip_prefix("%}")?;
    Some((tag.len() - body.len(), open_trim, end, close_trim))
}

/// transformers' `special_tokens_map`: each named special token as its string
/// (an `AddedToken` object contributes its `content`; `null` is unset).
///
/// transformers 5.3 `PreTrainedTokenizerBase._from_pretrained` reads
/// `special_tokens_map.json` only when `tokenizer_config.json` has no
/// `added_tokens_decoder`, and then every key the map file names overwrites
/// the config's value, `null` included. With `added_tokens_decoder` present
/// the map file is ignored.
fn special_tokens(
    tokenizer_config: Option<&Value>,
    special_tokens_map: Option<&Value>,
) -> JinjaValue {
    let special_tokens_map = special_tokens_map.filter(|_| {
        tokenizer_config.is_none_or(|config| config.get("added_tokens_decoder").is_none())
    });
    let token = |value: &Value| -> Option<String> {
        match value {
            Value::String(text) => Some(text.clone()),
            Value::Object(added) => added.get("content")?.as_str().map(str::to_owned),
            _ => None,
        }
    };
    let tokens: Map<String, Value> = SPECIAL_TOKEN_ATTRIBUTES
        .iter()
        .filter_map(|key| {
            special_tokens_map
                .and_then(|map| map.get(*key))
                .or_else(|| tokenizer_config?.get(*key))
                .and_then(token)
                .map(|text| ((*key).to_owned(), Value::String(text)))
        })
        .collect();
    JinjaValue::from(Serde(&tokens))
}

fn raise_exception(message: String) -> Result<String, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, message))
}

/// transformers' `tojson`: `json.dumps(x, ensure_ascii=False, indent=None,
/// separators=None, sort_keys=False)` with every one of those keywords
/// honoured, not Jinja's HTML-safe builtin. Any other keyword is an error, so
/// the render falls back to bare text instead of producing a wrong count.
fn tojson(value: JinjaValue, kwargs: Kwargs) -> Result<JinjaValue, Error> {
    let serialization = |error: serde_json::Error| {
        Error::new(ErrorKind::BadSerialization, "cannot serialize to JSON").with_source(error)
    };
    let indent = kwargs.get::<Option<usize>>("indent")?;
    let separators = kwargs.get::<Option<Vec<String>>>("separators")?;
    let sort_keys = kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    let ensure_ascii = kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false);
    kwargs.assert_all_used()?;
    // `json.dumps` defaults: `(", ", ": ")`, or `(",", ": ")` with an indent.
    let (item, key) = match separators.as_deref() {
        None if indent.is_some() => (",".to_owned(), ": ".to_owned()),
        None => (", ".to_owned(), ": ".to_owned()),
        Some([item, key]) => (item.clone(), key.clone()),
        Some(_) => {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "tojson separators must be an (item, key) pair",
            ));
        }
    };
    let formatter = PythonJsonFormatter {
        item: item.into_bytes(),
        key: key.into_bytes(),
        indent: indent.map(|indent| b" ".repeat(indent)),
        ensure_ascii,
        level: 0,
        has_value: false,
    };
    let mut buffer = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut buffer, formatter);
    if sort_keys {
        let mut value = serde_json::to_value(&value).map_err(serialization)?;
        sort_object_keys(&mut value);
        value.serialize(&mut serializer).map_err(serialization)?;
    } else {
        value.serialize(&mut serializer).map_err(serialization)?;
    }
    String::from_utf8(buffer)
        .map(JinjaValue::from_safe_string)
        .map_err(|error| {
            Error::new(ErrorKind::BadSerialization, "cannot serialize to JSON").with_source(error)
        })
}

/// `sort_keys=True`: every object's keys in code-point order, recursively.
fn sort_object_keys(value: &mut Value) {
    match value {
        Value::Object(map) => {
            let mut entries: Vec<(String, Value)> = std::mem::take(map).into_iter().collect();
            entries.sort_by(|(a, _), (b, _)| a.cmp(b));
            for (_, child) in &mut entries {
                sort_object_keys(child);
            }
            map.extend(entries);
        }
        Value::Array(items) => items.iter_mut().for_each(sort_object_keys),
        _ => {}
    }
}

/// Python `json.dumps` layout: the item and key separators verbatim (the
/// separator is model-visible), an optional indent that puts every item on
/// its own line after the item separator, and `ensure_ascii` `\uXXXX`
/// escapes (UTF-16, lowercase hex) for non-ASCII.
struct PythonJsonFormatter {
    item: Vec<u8>,
    key: Vec<u8>,
    indent: Option<Vec<u8>>,
    ensure_ascii: bool,
    level: usize,
    has_value: bool,
}

impl PythonJsonFormatter {
    fn begin_item<W>(&mut self, writer: &mut W, first: bool) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        if !first {
            writer.write_all(&self.item)?;
        }
        self.newline(writer, self.level)
    }

    fn newline<W>(&self, writer: &mut W, level: usize) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        if let Some(indent) = &self.indent {
            writer.write_all(b"\n")?;
            for _ in 0..level {
                writer.write_all(indent)?;
            }
        }
        Ok(())
    }

    fn end<W>(&mut self, writer: &mut W, close: &[u8]) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        self.level -= 1;
        if self.has_value {
            self.newline(writer, self.level)?;
        }
        writer.write_all(close)
    }
}

impl serde_json::ser::Formatter for PythonJsonFormatter {
    fn begin_array<W>(&mut self, writer: &mut W) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        self.level += 1;
        self.has_value = false;
        writer.write_all(b"[")
    }

    fn end_array<W>(&mut self, writer: &mut W) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        self.end(writer, b"]")
    }

    fn begin_array_value<W>(&mut self, writer: &mut W, first: bool) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        self.begin_item(writer, first)
    }

    fn end_array_value<W>(&mut self, _writer: &mut W) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        self.has_value = true;
        Ok(())
    }

    fn begin_object<W>(&mut self, writer: &mut W) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        self.level += 1;
        self.has_value = false;
        writer.write_all(b"{")
    }

    fn end_object<W>(&mut self, writer: &mut W) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        self.end(writer, b"}")
    }

    fn begin_object_key<W>(&mut self, writer: &mut W, first: bool) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        self.begin_item(writer, first)
    }

    fn begin_object_value<W>(&mut self, writer: &mut W) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        writer.write_all(&self.key)
    }

    fn end_object_value<W>(&mut self, _writer: &mut W) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        self.has_value = true;
        Ok(())
    }

    fn write_string_fragment<W>(&mut self, writer: &mut W, fragment: &str) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        if !self.ensure_ascii || fragment.is_ascii() {
            return writer.write_all(fragment.as_bytes());
        }
        let mut units = [0u16; 2];
        for ch in fragment.chars() {
            if ch.is_ascii() {
                writer.write_all(&[ch as u8])?;
            } else {
                for unit in ch.encode_utf16(&mut units) {
                    write!(writer, "\\u{unit:04x}")?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::time::{Duration, UNIX_EPOCH};

    use serde_json::json;

    use super::*;

    /// Gemma-3's shape: an optional leading system turn folds into the first
    /// user turn, then the remaining turns must alternate user/assistant.
    const GEMMA3_LIKE: &str = r#"{{ bos_token }}
{%- if messages[0]['role'] == 'system' -%}
{%- set first_user_prefix = messages[0]['content'] + '\n\n' -%}
{%- set loop_messages = messages[1:] -%}
{%- else -%}
{%- set first_user_prefix = "" -%}
{%- set loop_messages = messages -%}
{%- endif -%}
{%- for message in loop_messages -%}
{%- if (message['role'] == 'user') != (loop.index0 % 2 == 0) -%}
{{ raise_exception("Conversation roles must alternate user/assistant/user/assistant/...") }}
{%- endif -%}
{%- if (message['role'] == 'assistant') -%}{%- set role = "model" -%}{%- else -%}{%- set role = message['role'] -%}{%- endif -%}
{{ '<start_of_turn>' + role + '\n' + (first_user_prefix if loop.first else "") }}{{ message['content'] | trim }}{{ '<end_of_turn>\n' }}
{%- endfor -%}
{%- if add_generation_prompt -%}{{'<start_of_turn>model\n'}}{%- endif -%}"#;

    /// Rejects any non-leading system turn and any adjacent user turns.
    const STRICT: &str = "{% for message in messages %}{% if message['role'] == 'system' and not loop.first %}{{ raise_exception('System must be first') }}{% endif %}{% if message['role'] == 'user' and not loop.first and messages[loop.index0 - 1]['role'] == 'user' %}{{ raise_exception('Conversation roles must alternate') }}{% endif %}{{ message['role'] }} {{ message['content'] }} {% endfor %}{% if add_generation_prompt %}assistant{% endif %}";

    /// Renders content only; roles never matter.
    const NO_ROLE: &str = "{% for message in messages %}{{ message['content'] }}{% endfor %}{% if add_generation_prompt %}<|endoftext|>{% endif %}";

    /// Renders a system turn exactly like a user turn.
    const SYSTEM_AS_USER: &str = "{% for message in messages %}{% if message['role'] == 'assistant' %}A: {% else %}U: {% endif %}{{ message['content'] }}\n{% endfor %}{% if add_generation_prompt %}A:{% endif %}";

    /// Joins adjacent user turns with a blank line inside one user block.
    const USER_JOIN: &str = "{% for message in messages %}{% if message['role'] == 'user' %}{% if loop.first or messages[loop.index0-1]['role'] != 'user' %}<u>{% else %}{{ '\\n\\n' }}{% endif %}{{ message['content'] }}{% if loop.last or messages[loop.index0+1]['role'] != 'user' %}</u>{% endif %}{% else %}<{{ message['role'] }}>{{ message['content'] }}</{{ message['role'] }}>{% endif %}{% endfor %}{% if add_generation_prompt %}<a>{% endif %}";

    /// Serializes replayed tool-call arguments with `tojson`.
    const TOOL_JSON: &str = "{% for message in messages %}[{{ message['role'] }}]{{ message['content'] if message['content'] is string else message['content'] | tojson }}{% if message.tool_calls %}{% for tc in message.tool_calls %}<call>{{ tc.function.name }} {{ tc.function.arguments | tojson }}</call>{% endfor %}{% endif %}\n{% endfor %}{% if add_generation_prompt %}[assistant]{% endif %}";

    fn load(source: &str, config: Value, special_tokens_map: Option<Value>) -> StrictChatTemplate {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("chat_template.jinja"), source).unwrap();
        StrictChatTemplate::load(directory.path(), Some(&config), special_tokens_map.as_ref())
            .expect("fixture template must compile")
    }

    fn render(source: &str, messages: &[Value]) -> Option<String> {
        load(source, json!({"bos_token": "<|endoftext|>"}), None).render(messages, true, UNIX_EPOCH)
    }

    fn turn(role: &str, content: &str) -> Value {
        json!({"role": role, "content": content})
    }

    /// Every expected string (or `None` for a raise) is transformers 5.3's
    /// `apply_chat_template(messages, tokenize=False, add_generation_prompt=True)`
    /// for the same template and messages. No shape is rewritten: a template
    /// that accepts a shape renders it verbatim, and only a template that
    /// raises falls back.
    #[test]
    fn renders_exactly_what_transformers_renders() {
        let sys_user_sys = [
            turn("system", "s0"),
            turn("user", "u"),
            turn("system", "s1"),
        ];
        let after_assistant = [
            turn("system", "s0"),
            turn("user", "u"),
            turn("assistant", "a"),
            turn("system", "s1"),
            turn("user", "u2"),
        ];
        let user_sys_user = [turn("user", "u"), turn("system", "s1"), turn("user", "u2")];
        let consecutive = [turn("system", "s"), turn("user", "u0"), turn("user", "u1")];
        let cases: &[(&str, &str, &[Value], Option<&str>)] = &[
            (
                "gemma3like",
                GEMMA3_LIKE,
                &sys_user_sys,
                Some(
                    "<|endoftext|><start_of_turn>user\ns0\n\nu<end_of_turn>\n<start_of_turn>system\ns1<end_of_turn>\n<start_of_turn>model\n",
                ),
            ),
            (
                "gemma3like",
                GEMMA3_LIKE,
                &user_sys_user,
                Some(
                    "<|endoftext|><start_of_turn>user\nu<end_of_turn>\n<start_of_turn>system\ns1<end_of_turn>\n<start_of_turn>user\nu2<end_of_turn>\n<start_of_turn>model\n",
                ),
            ),
            ("gemma3like", GEMMA3_LIKE, &after_assistant, None),
            ("gemma3like", GEMMA3_LIKE, &consecutive, None),
            ("strict", STRICT, &sys_user_sys, None),
            ("strict", STRICT, &after_assistant, None),
            ("strict", STRICT, &user_sys_user, None),
            ("strict", STRICT, &consecutive, None),
            ("norole", NO_ROLE, &sys_user_sys, Some("s0us1<|endoftext|>")),
            (
                "norole",
                NO_ROLE,
                &after_assistant,
                Some("s0uas1u2<|endoftext|>"),
            ),
            ("norole", NO_ROLE, &consecutive, Some("su0u1<|endoftext|>")),
            (
                "sysuser_same",
                SYSTEM_AS_USER,
                &sys_user_sys,
                Some("U: s0\nU: u\nU: s1\nA:"),
            ),
            (
                "sysuser_same",
                SYSTEM_AS_USER,
                &consecutive,
                Some("U: s\nU: u0\nU: u1\nA:"),
            ),
            (
                "userjoin",
                USER_JOIN,
                &consecutive,
                Some("<system>s</system><u>u0\n\nu1</u><a>"),
            ),
            (
                "userjoin",
                USER_JOIN,
                &after_assistant,
                Some(
                    "<system>s0</system><u>u</u><assistant>a</assistant><system>s1</system><u>u2</u><a>",
                ),
            ),
        ];
        for (name, source, messages, expected) in cases {
            assert_eq!(
                render(source, messages).as_deref(),
                *expected,
                "{name} rendering {messages:?}"
            );
        }
    }

    /// Replayed tool-call arguments stay the JSON string the request carried;
    /// `tojson` quotes that string with Python separators and no HTML escaping.
    #[test]
    fn tool_call_arguments_render_as_given() {
        let messages = [
            turn("user", "w"),
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {"name": "f", "arguments": "{\"city\": \"Paris\"}"}}
            ]}),
        ];
        assert_eq!(
            render(TOOL_JSON, &messages).as_deref(),
            Some("[user]w[assistant]<call>f \"{\\\"city\\\": \\\"Paris\\\"}\"</call>[assistant]")
        );
    }

    #[test]
    fn tojson_matches_python_json_dumps() {
        let template = load(
            "{{ {'a': '<b>&', 'c': [1, 2], 'd': 'é'} | tojson }}|{{ [1, {'k': 'v'}] | tojson(indent=2) }}",
            json!({}),
            None,
        );
        assert_eq!(
            template.render(&[], false, UNIX_EPOCH).as_deref(),
            Some(
                "{\"a\": \"<b>&\", \"c\": [1, 2], \"d\": \"é\"}|[\n  1,\n  {\n    \"k\": \"v\"\n  }\n]"
            )
        );
    }

    /// Every expected string is transformers 5.3's `tojson` filter
    /// (`json.dumps`) rendering the same expression.
    #[test]
    fn tojson_keywords_match_python_json_dumps() {
        let cases = [
            (
                "{{ {'b': 1, 'a': {'d': [1, 2], 'c': 'é'}} | tojson(sort_keys=true) }}",
                "{\"a\": {\"c\": \"é\", \"d\": [1, 2]}, \"b\": 1}",
            ),
            (
                "{{ {'b': 1, 'a': [1, 2]} | tojson(separators=(',', ':')) }}",
                "{\"b\":1,\"a\":[1,2]}",
            ),
            (
                "{{ {'b': 1, 'a': [1, 2], 'e': []} | tojson(indent=2, separators=(', ', ' = ')) }}",
                "{\n  \"b\" = 1, \n  \"a\" = [\n    1, \n    2\n  ], \n  \"e\" = []\n}",
            ),
            (
                "{{ {'d': 'é😀', 'n': '\\n'} | tojson(ensure_ascii=true) }}",
                "{\"d\": \"\\u00e9\\ud83d\\ude00\", \"n\": \"\\n\"}",
            ),
            (
                "{{ [{'x': {}}, []] | tojson(indent=0) }}",
                "[\n{\n\"x\": {}\n},\n[]\n]",
            ),
        ];
        for (source, expected) in cases {
            assert_eq!(
                load(source, json!({}), None)
                    .render(&[], false, UNIX_EPOCH)
                    .as_deref(),
                Some(expected),
                "{source}"
            );
        }
    }

    /// A keyword `tojson` does not honour fails the render (bare-text
    /// fallback) rather than silently changing the rendered JSON.
    #[test]
    fn tojson_rejects_unknown_keywords() {
        for source in [
            "{{ 1 | tojson(bogus=1) }}",
            "{{ 1 | tojson(separators=(',',)) }}",
        ] {
            assert_eq!(
                load(source, json!({}), None).render(&[], false, UNIX_EPOCH),
                None,
                "{source}"
            );
        }
    }

    /// transformers' special-token map: an `AddedToken` object contributes
    /// its content; without `added_tokens_decoder` in the config,
    /// `special_tokens_map.json` overwrites the config key by key.
    #[test]
    fn special_tokens_follow_transformers_precedence() {
        let template = load(
            "{{ bos_token }}|{{ eos_token }}|{{ pad_token }}|{{ unk_token }}|{{ tools is none }}|{{ documents is none }}",
            json!({"bos_token": {"content": "<s>", "special": true}, "eos_token": "</s>"}),
            Some(json!({"eos_token": "<map-eos>", "pad_token": "<pad>"})),
        );
        assert_eq!(
            template.render(&[], false, UNIX_EPOCH).as_deref(),
            Some("<s>|<map-eos>|<pad>||True|True")
        );
    }

    /// With `added_tokens_decoder` in the config, transformers ignores
    /// `special_tokens_map.json` entirely: a config `null` stays unset.
    #[test]
    fn special_tokens_map_is_ignored_with_added_tokens_decoder() {
        let template = load(
            "B={{ bos_token }}|E={{ eos_token }}",
            json!({
                "added_tokens_decoder": {"0": {"content": "<|im_start|>", "special": true}},
                "bos_token": null,
                "eos_token": "<|im_end|>",
            }),
            Some(json!({"bos_token": "<|im_start|>", "eos_token": "<|endoftext|>"})),
        );
        assert_eq!(
            template.render(&[], false, UNIX_EPOCH).as_deref(),
            Some("B=|E=<|im_end|>")
        );
    }

    /// Without `added_tokens_decoder`, a key the map file names wins even
    /// when the config disagrees.
    #[test]
    fn special_tokens_map_overrides_config_without_added_tokens_decoder() {
        let template = load(
            "E={{ eos_token }}",
            json!({"eos_token": "<|im_end|>"}),
            Some(json!({"eos_token": {"content": "<|endoftext|>", "special": true}})),
        );
        assert_eq!(
            template.render(&[], false, UNIX_EPOCH).as_deref(),
            Some("E=<|endoftext|>")
        );
    }

    /// `{% generation %}` with whitespace control or no inner spaces renders
    /// like transformers' block tag, trims and `trim_blocks` included.
    #[test]
    fn generation_tag_variants_render_like_transformers() {
        let template = load(
            "{% for m in messages %}<{%- generation -%}  {{ m.content }}  {%- endgeneration -%}>{%generation%}\n[{{ m.content }}]{%endgeneration%}\n{% endfor %}",
            json!({}),
            None,
        );
        assert_eq!(
            template
                .render(&[turn("user", "a"), turn("user", "b")], false, UNIX_EPOCH)
                .as_deref(),
            Some("<a>[a]<b>[b]")
        );
    }

    /// A `{% generation %}` inside a `raw` block, a comment or a quoted literal
    /// is template data, not a marker. Rewriting it would change the bytes the
    /// template renders and therefore the tokens counted for the request.
    #[test]
    fn generation_markers_in_template_data_are_not_rewritten() {
        for source in [
            "{% raw %}{% generation %}literal{% endgeneration %}{% endraw %}",
            "{% raw %}{{ x }}{% generation %}{% endraw %}",
            "{{ '{% generation %}' }}",
            "{{ \"{% endgeneration %}\" }}",
            "{# {% generation %} #}",
            "{# {% endgeneration -%} #}",
        ] {
            assert_eq!(rewrite_generation_tags(source), source, "{source}");
        }
        // A real marker outside every protected region still rewrites.
        assert_eq!(
            rewrite_generation_tags("{% generation %}a{% endgeneration %}"),
            "{% if true %}a{% endif %}"
        );
        // Non-ASCII before a delimiter must not slice inside a character.
        assert_eq!(
            rewrite_generation_tags("{é} {% generation %}λ{% endgeneration %}"),
            "{é} {% if true %}λ{% endif %}"
        );
        assert_eq!(
            rewrite_generation_tags("{% raw %}日本語{% generation %}{% endraw %}"),
            "{% raw %}日本語{% generation %}{% endraw %}"
        );
        assert_eq!(
            rewrite_generation_tags("{{ 'λ' }}{% generation %}→{% endgeneration %}"),
            "{{ 'λ' }}{% if true %}→{% endif %}"
        );
        // A marker a raw block protects stays literal while its neighbours rewrite.
        assert_eq!(
            rewrite_generation_tags(
                "{% generation %}{% raw %}{% generation %}{% endraw %}{% endgeneration %}"
            ),
            "{% if true %}{% raw %}{% generation %}{% endraw %}{% endif %}"
        );
        // A comment has no quoting semantics: an apostrophe must not hide `#}`,
        // and a non-ASCII comment must not slice inside a character.
        assert_eq!(
            rewrite_generation_tags("{# user's note #}{% generation %}x{% endgeneration %}"),
            "{# user's note #}{% if true %}x{% endif %}"
        );
        assert_eq!(
            rewrite_generation_tags("{# café #}{% generation %}x{% endgeneration %}"),
            "{# café #}{% if true %}x{% endif %}"
        );
        // Raw data is not parsed: a `{%` inside it cannot hide the real terminator.
        assert_eq!(
            rewrite_generation_tags(
                "{% raw %}{% ' {% endraw %}{% generation %}x{% endgeneration %}"
            ),
            "{% raw %}{% ' {% endraw %}{% if true %}x{% endif %}"
        );
        // Only a real `endraw` ends the block: a longer name or trailing content
        // leaves Jinja inside raw mode, so the markers must stay literal.
        for source in [
            "{% raw %}{% endraw_not_a_tag %}{% generation %}x{% endgeneration %}{% endraw %}",
            "{% raw %}{% endraw ignored %}{% generation %}x{% endgeneration %}{% endraw %}",
            "{%+ raw %}{% generation %}literal{% endgeneration %}{% endraw %}",
            // `is_ascii_whitespace` includes the form feed, so the tag still
            // parses: the block is protected through the `endraw` below.
            "{%\u{c}raw %}{% generation %}literal{% endgeneration %}{% endraw %}",
        ] {
            assert_eq!(rewrite_generation_tags(source), source, "{source}");
        }
        // A form feed in the terminator must also be recognised.
        assert_eq!(
            rewrite_generation_tags(
                "{% raw %}x{%\u{c}endraw %}{% generation %}y{% endgeneration %}"
            ),
            "{% raw %}x{%\u{c}endraw %}{% if true %}y{% endif %}"
        );
    }

    #[test]
    fn transformers_environment_features_are_available() {
        let template = load(
            concat!(
                "{% for message in messages %}{% if loop.index > 2 %}{% break %}{% endif %}",
                "{% generation %}{{ message.content.strip() }}{% endgeneration %};",
                "{% endfor %}",
            ),
            json!({}),
            None,
        );
        let messages = [turn("user", "  a "), turn("user", "b"), turn("user", "c")];
        assert_eq!(
            template.render(&messages, false, UNIX_EPOCH).as_deref(),
            Some("a;b;")
        );
    }

    /// Every `strftime_now` call in one render reads the supplied instant.
    #[test]
    fn strftime_now_reads_the_supplied_instant() {
        let template = load(
            "{{ strftime_now('%s') }} {{ strftime_now('%s') }}",
            json!({}),
            None,
        );
        assert!(template.is_dynamic());
        assert_eq!(
            template
                .render(&[], false, UNIX_EPOCH + Duration::from_secs(86_400))
                .as_deref(),
            Some("86400 86400")
        );
        assert!(!load(NO_ROLE, json!({}), None).is_dynamic());
    }

    #[test]
    fn oversized_sidecar_falls_back_to_the_inline_template() {
        let directory = tempfile::tempdir().unwrap();
        // A VALID template past the bound: a Jinja comment padded to size. If
        // the bound were the only reason the sidecar is skipped, a parser
        // rejection could not be the cause.
        let source = format!(
            "{{# {} #}}inline-sidecar",
            " ".repeat(super::super::metadata::MAX_METADATA_BYTES as usize)
        );
        std::fs::write(directory.path().join("chat_template.jinja"), &source).unwrap();
        let config = json!({"chat_template": "inline"});
        let template = StrictChatTemplate::load(directory.path(), Some(&config), None)
            .expect("an oversized sidecar is absent for template selection");
        assert_eq!(
            template.render(&[], false, UNIX_EPOCH).as_deref(),
            Some("inline")
        );
    }

    /// A present sidecar with invalid UTF-8 must warn before the loader selects
    /// the inline template; silently treating it as absent would hide a changed
    /// prompt and therefore changed token counts.
    #[test]
    fn invalid_utf8_sidecar_warns_and_uses_inline_template() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::invalid_utf8_sidecar_warns_and_uses_inline_template"
            ),
            &[],
        ) {
            return;
        }
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(
            directory.path().join("chat_template.jinja"),
            [0xff, b'{', b'{'],
        )
        .unwrap();
        let config = json!({"chat_template": "inline {{ messages[0].content }}"});
        let (template, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            StrictChatTemplate::load(directory.path(), Some(&config), None)
        });
        let template = template.expect("the valid inline template remains the fallback");
        assert!(
            logs.contains("chat_template.jinja")
                && logs.contains("non-UTF-8 chat-template sidecar")
                && logs.contains("inline template")
                && !logs.contains("bare-text counting"),
            "invalid UTF-8 must name the dropped sidecar and its actual fallback: {logs:?}"
        );
        assert_eq!(
            template
                .render(&[turn("user", "body")], false, UNIX_EPOCH)
                .as_deref(),
            Some("inline body")
        );
    }

    /// Without an inline template, both invalid UTF-8 and an oversized sidecar
    /// leave no template at all. The warning must say the caller falls back to
    /// bare-text counting rather than claiming an inline template was selected.
    #[test]
    fn sidecar_failures_without_inline_warn_about_bare_text_counting() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::sidecar_failures_without_inline_warn_about_bare_text_counting"
            ),
            &[],
        ) {
            return;
        }
        for bytes in [
            vec![0xff, b'{', b'{'],
            super::super::metadata::oversized_valid_json_document().into_bytes(),
        ] {
            let directory = tempfile::tempdir().unwrap();
            std::fs::write(directory.path().join("chat_template.jinja"), bytes).unwrap();
            let (template, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
                StrictChatTemplate::load(directory.path(), Some(&json!({})), None)
            });
            assert!(
                template.is_none(),
                "without an inline template the loader must return None"
            );
            assert!(
                logs.contains("chat_template.jinja")
                    && logs.contains("bare-text counting")
                    && !logs.contains("inline template"),
                "the warning must name bare-text counting, not an inline fallback: {logs:?}"
            );
        }
    }

    #[test]
    fn missing_or_uncompilable_templates_do_not_load() {
        let directory = tempfile::tempdir().unwrap();
        assert!(StrictChatTemplate::load(directory.path(), Some(&json!({})), None).is_none());
        assert!(
            StrictChatTemplate::load(
                directory.path(),
                Some(&json!({"chat_template": "{% for %}"})),
                None
            )
            .is_none()
        );
        assert!(StrictChatTemplate::load(Path::new("/nonexistent"), None, None).is_none());
    }
}
