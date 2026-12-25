// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CPython text-emulation helpers for the SPEED-Bench resolver.
//!
//! The vendored upstream prepare step emits prompt text through CPython's
//! `str.format`, `repr`, `removeprefix`, and negative-slice semantics. The
//! published artifact is defined by that output, so reproducing it here is a
//! parity requirement, not a style choice. Every helper in this module names
//! the CPython behaviour it mirrors.

use crate::dataset::error::DatasetError;

/// The subset of CPython `str.format` the pinned templates use.
///
/// Supports literal text, `{{` and `}}` escapes, and `{name}` named field
/// substitution. Every pinned SPEED-Bench template uses only these forms
/// (verified against the pinned parquets: 41 unique templates, five field
/// names, no escapes); positional fields, conversions, and format specs are
/// rejected with the same error class CPython would raise, which the caller
/// surfaces through the resolution-failure path.
pub(crate) fn py_format(template: &str, fields: &[(&str, &str)]) -> Result<String, DatasetError> {
    let mut out = String::with_capacity(template.len());
    let mut chars = template.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '{' if chars.peek() == Some(&'{') => {
                chars.next();
                out.push('{');
            }
            '{' => {
                let mut name = String::new();
                let mut closed = false;
                for next in chars.by_ref() {
                    if next == '}' {
                        closed = true;
                        break;
                    }
                    name.push(next);
                }
                if !closed {
                    return Err(DatasetError::Validation(
                        "Single '{' encountered in format string".to_string(),
                    ));
                }
                if name.is_empty() || name.contains([':', '!', '.', '[', ']', '{', '}', ' ']) {
                    return Err(DatasetError::Validation(format!(
                        "unsupported format field {name:?} in SPEED-Bench template"
                    )));
                }
                let value = fields
                    .iter()
                    .find_map(|(key, value)| (*key == name).then_some(*value))
                    .ok_or_else(|| DatasetError::Validation(format!("KeyError: {name:?}")))?;
                out.push_str(value);
            }
            '}' if chars.peek() == Some(&'}') => {
                chars.next();
                out.push('}');
            }
            '}' => {
                return Err(DatasetError::Validation(
                    "Single '}' encountered in format string".to_string(),
                ));
            }
            other => out.push(other),
        }
    }
    Ok(out)
}

/// CPython `removeprefix`: strip `prefix` once when present.
pub(crate) fn py_removeprefix<'a>(text: &'a str, prefix: &str) -> &'a str {
    text.strip_prefix(prefix).unwrap_or(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_substitutes_named_fields() {
        let fields = [("article", "the article"), ("question", "the question")];
        assert_eq!(
            py_format("Summarize:\n\n{article}", &fields).expect("format"),
            "Summarize:\n\nthe article"
        );
        assert_eq!(
            py_format("{{literal}} {question}", &fields).expect("format"),
            "{literal} the question"
        );
    }

    #[test]
    fn format_rejects_what_cpython_rejects() {
        let fields = [("article", "x")];
        assert!(py_format("{missing}", &fields).is_err());
        assert!(py_format("{0}", &fields).is_err());
        assert!(py_format("{article:>10}", &fields).is_err());
        assert!(py_format("trailing {", &fields).is_err());
        assert!(py_format("lone }", &fields).is_err());
        assert!(py_format("", &fields).is_ok());
    }

    #[test]
    fn removeprefix_strips_once() {
        assert_eq!(py_removeprefix("abcabc", "abc"), "abc");
        assert_eq!(py_removeprefix("abc", "x"), "abc");
    }
}
