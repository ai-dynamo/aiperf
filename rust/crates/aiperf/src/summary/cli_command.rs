// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Oracle-compatible command construction with credential-safe native display.
//!
//! The base builder ports `aiperf.common.redact.build_cli_command` byte-exact;
//! the printable invocation additionally hardens URL, extra-input and header
//! values before rendering. The base pipeline mirrors the oracle step for step:
//!
//! 1. `coerce_value` types each argv element (bools, `None`, ints, floats,
//!    strings) and the element is rendered with Python `str()` semantics.
//! 2. `_redact_cli_args` redacts `--api-key`-shaped flags and the opaque
//!    `--server-profiler-start-body` value token-wise. Rewritten inline URL
//!    values use Python `shlex.quote` spelling.
//! 3. Strings not starting with `-` (other than the literal `profile`) are
//!    wrapped in single quotes without escaping, and everything is joined
//!    with spaces after `aiperf`.
//! 4. `redact_cli_command` rewrites the assembled string: secret flag and
//!    header patterns, URL-flag userinfo and query secrets, stray
//!    `scheme://user@` URLs, and scheme-less `user:pass@` tokens inside a
//!    `--url`/`-u` window.
//!
//! Python `re` semantics are reproduced explicitly rather than relying on the
//! `regex` crate's defaults: `\s`/`\S` use CPython's `str.isspace` set
//! (which adds U+001C..U+001F to Unicode `White_Space`), and the oracle's
//! case-insensitive spans use CPython's `re.IGNORECASE` equivalences (which
//! add U+0130/U+0131 for `i`, U+017F for `s` and U+212A for `k`). `str.isdigit`
//! and the decimal digits `int()`/`float()` accept use tables dumped from the
//! oracle interpreter (CPython 3.12, Unicode 15.0).
//!
//! Golden cases come from the oracle's CLI-command capture.
//!
//! Known divergences, all for inputs on which the oracle cannot produce a
//! string:
//!
//! - An argv element that `str.isdigit` accepts but `int()`/`float()` reject
//!   (a Numeric_Type=Digit character such as `²` reaching the int or float
//!   branch, e.g. `"²"` or `"1.²"`) makes the oracle raise `ValueError`; this
//!   port keeps it as a quoted string. (`"0²"` does not reach `int()` and
//!   matches the oracle.)
//! - An integer literal longer than CPython's 4300-digit conversion limit makes
//!   the oracle raise `ValueError`; this port prints the integer.
//! - Python sees undecodable argv bytes as surrogate escapes; this API takes
//!   `&str`, so non-UTF-8 argv is the caller's concern.
//! - `str.isalpha` (used to detect a single-dash flag) is matched with the
//!   `regex` crate's `\p{L}`, whose Unicode version may be newer than 15.0 and
//!   differ for characters assigned after it.

use std::sync::LazyLock;

use aiperf_core::cpython_compat::repr::float_str;
use aiperf_core::model::exchange::redact::REDACTED_VALUE;
use aiperf_core::model::exchange::redact::SENSITIVE_HEADER_NAMES;
use aiperf_core::model::exchange::redact::is_cli_flag_token as is_flag;
use regex::{Captures, Regex};

/// CPython `str.isspace` set, as a character-class body. Python `re` uses the
/// same predicate for `\s` on `str` patterns.
const PY_WS: &str = r"\t\n\x0B\x0C\r\x1C-\x1F \x{85}\x{A0}\x{1680}\x{2000}-\x{200A}\x{2028}\x{2029}\x{202F}\x{205F}\x{3000}";

/// `_CLI_COMMAND_SENSITIVE_TOKENS`.
const CLI_COMMAND_SENSITIVE_TOKENS: [&str; 15] = [
    "api-key",
    "api_key",
    "api-token",
    "api_token",
    "auth-token",
    "auth_token",
    "access-token",
    "access_token",
    "bearer-token",
    "bearer_token",
    "id-token",
    "id_token",
    "refresh-token",
    "refresh_token",
    "authorization",
];

/// Value-0 code points of every Unicode Decimal_Number run (each run is ten
/// consecutive code points valued 0..=9), dumped from CPython 3.12.
const DECIMAL_ZEROS: [u32; 68] = [
    0x30, 0x660, 0x6F0, 0x7C0, 0x966, 0x9E6, 0xA66, 0xAE6, 0xB66, 0xBE6, 0xC66, 0xCE6, 0xD66,
    0xDE6, 0xE50, 0xED0, 0xF20, 0x1040, 0x1090, 0x17E0, 0x1810, 0x1946, 0x19D0, 0x1A80, 0x1A90,
    0x1B50, 0x1BB0, 0x1C40, 0x1C50, 0xA620, 0xA8D0, 0xA900, 0xA9D0, 0xA9F0, 0xAA50, 0xABF0, 0xFF10,
    0x104A0, 0x10D30, 0x11066, 0x110F0, 0x11136, 0x111D0, 0x112F0, 0x11450, 0x114D0, 0x11650,
    0x116C0, 0x11730, 0x118E0, 0x11950, 0x11C50, 0x11D50, 0x11DA0, 0x11F50, 0x16A60, 0x16AC0,
    0x16B50, 0x1D7CE, 0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6, 0x1E140, 0x1E2F0, 0x1E4F0, 0x1E950,
    0x1FBF0,
];

/// Inclusive ranges where `str.isdigit()` is true but `str.isdecimal()` is
/// false (superscripts, circled digits, ...), dumped from CPython 3.12.
const DIGIT_ONLY_RANGES: [(u32, u32); 20] = [
    (0xB2, 0xB3),
    (0xB9, 0xB9),
    (0x1369, 0x1371),
    (0x19DA, 0x19DA),
    (0x2070, 0x2070),
    (0x2074, 0x2079),
    (0x2080, 0x2089),
    (0x2460, 0x2468),
    (0x2474, 0x247C),
    (0x2488, 0x2490),
    (0x24EA, 0x24EA),
    (0x24F5, 0x24FD),
    (0x24FF, 0x24FF),
    (0x2776, 0x277E),
    (0x2780, 0x2788),
    (0x278A, 0x2792),
    (0x10A40, 0x10A43),
    (0x10E60, 0x10E68),
    (0x11052, 0x1105A),
    (0x1F100, 0x1F10A),
];

/// Rewrites a regex source so every ASCII letter matches exactly what CPython
/// `re.IGNORECASE` matches for it. Only valid for sources with no letters
/// inside character classes or escapes, which holds for every caller.
fn py_ignorecase(source: &str) -> String {
    let mut out = String::with_capacity(source.len() * 4);
    for c in source.chars() {
        if c.is_ascii_alphabetic() {
            let lower = c.to_ascii_lowercase();
            out.push('[');
            out.push(lower);
            out.push(c.to_ascii_uppercase());
            match lower {
                'i' => out.push_str(r"\x{130}\x{131}"),
                'k' => out.push_str(r"\x{212A}"),
                's' => out.push_str(r"\x{17F}"),
                _ => {}
            }
            out.push(']');
        } else {
            out.push(c);
        }
    }
    out
}

fn compile(source: &str) -> Regex {
    // Every source is a compile-time constant (plus the constant tables
    // above); `cli_command_cases` exercises each pattern, so a bad source
    // fails the unit test rather than a user run.
    crate::literal_regex::literal_regex(source)
}

fn sensitive_header_alt() -> String {
    SENSITIVE_HEADER_NAMES
        .iter()
        .map(|name| py_ignorecase(&regex::escape(name)))
        .collect::<Vec<_>>()
        .join("|")
}

/// `_CLI_SECRET_PATTERNS`, in oracle order.
static CLI_SECRET_PATTERNS: LazyLock<[Regex; 6]> = LazyLock::new(|| {
    let ws = PY_WS;
    let alt = sensitive_header_alt();
    let shell_word = r#"(?:[^\s'"\\]|\\.|'[^']*'|"(?:\\.|[^"\\])*")+"#.to_owned();
    [
        compile(&format!(r"(--api-key[{ws}=])'?[^'{ws}]+'?")),
        compile(&format!(
            r"(--server-profiler-start-body(?:[{ws}]+|=)){shell_word}"
        )),
        compile(&format!(r"((?:--header|-H)[{ws}]+)'(?:{alt})[:{ws}][^']+'")),
        compile(&format!(
            r#"((?:--header|-H)[{ws}]+)"(?:{alt})[:{ws}][^"]+""#
        )),
        compile(&format!(
            r"((?:--header|-H)[{ws}]+)(?:{alt})[^{ws}]*[{ws}]+[^{ws}]+"
        )),
        compile(&format!(r"((?:--header|-H)[{ws}]+)(?:{alt})[^{ws}]+")),
    ]
});

/// `_URL_FLAG_PATTERN`.
static URL_FLAG_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    compile(&format!(
        r#"((?:--url|-u|--input-file|--server-profiler-url|--otel-url|--mlflow-tracking-uri)[{PY_WS}=])(['"])?([^'"{PY_WS}]+)(['"])?"#
    ))
});

/// `_STRAY_URL_USERINFO_PATTERN`.
static STRAY_URL_USERINFO_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    compile(&format!(
        r#"([A-Za-z][A-Za-z0-9+.\-]*://)[^{PY_WS}'"@/?#]+@"#
    ))
});

/// `_STRAY_BARE_USERINFO_PATTERN`.
static STRAY_BARE_USERINFO_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    compile(&format!(
        r#"(^|[{PY_WS}'"])([^{PY_WS}:@'"/?#]+:[^{PY_WS}@'"/?#]+)@"#
    ))
});

/// `re.split(r"(\s+)", ...)` separator.
static WHITESPACE_RUN: LazyLock<Regex> = LazyLock::new(|| compile(&format!("[{PY_WS}]+")));

/// `str.isalpha` on one character (general category L*).
static PY_ALPHA: LazyLock<Regex> = LazyLock::new(|| compile(r"^\p{L}$"));

/// The redacted launching command of this process (`std::env::args` after
/// the program name), the same string the exit summary prints.
///
/// The process argv is fixed at exec, so the redacted rendering is a
/// run-invariant: it is computed once and every caller gets a copy. Without
/// the cache the whole redaction pipeline re-ran for every prepared
/// coordinate, which is one invocation per sweep point.
pub(crate) fn process_cli_command() -> String {
    static COMMAND: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    COMMAND
        .get_or_init(|| {
            let argv: Vec<String> = std::env::args_os()
                .skip(1)
                .map(|arg| arg.to_string_lossy().into_owned())
                .collect();
            printable_cli_command(&argv)
        })
        .clone()
}

/// The command line the end-of-run summary prints: the oracle's
/// [`build_cli_command`] over argv whose URL values already passed
/// [`aiperf_core::model::exchange::redact::redact_url`].
///
/// The oracle only redacts URLs on `--url`-style flags, so a credential in
/// the query or userinfo of any other URL value (`--endpoint-url`,
/// `--server-metrics`, with or without a scheme) would reach stdout. A value
/// is treated as a URL when it carries a scheme or a query string, or sits in
/// a URL flag's value window (like the oracle's `--url` window, every
/// non-flag token until the next flag). `redact_url` only rewrites credential
/// parts, so the line is the oracle's wherever the oracle printed no
/// credential.
///
/// The oracle likewise prints `--extra-inputs` values verbatim, so a
/// credential passed as a request-body extra (`--extra-inputs
/// api_key:sk-...`) would reach stdout; every token in the flag's value
/// window (it collects one or more values) passes through
/// [`aiperf_core::model::exchange::redact::redact_extra_inputs_token`]. Header
/// arguments likewise use the shared header matcher before rendering,
/// including custom credential names the oracle's command echo leaves visible.
pub(crate) fn printable_cli_command<S: AsRef<str>>(argv_after_program: &[S]) -> String {
    let mut in_url_window = false;
    let mut in_extra_inputs_window = false;
    let mut in_header_window = false;
    let argv: Vec<String> = argv_after_program
        .iter()
        .map(|arg| {
            let arg = arg.as_ref();
            if let Some((flag, value)) = crate::profile::split_header_short_argument(arg) {
                in_url_window = false;
                in_extra_inputs_window = false;
                in_header_window = value.is_empty();
                if value.is_empty() {
                    return flag.to_owned();
                }
                // Separate the flag from its attached payload so the later
                // oracle flag scanner cannot mistake a header name for an option.
                let value = value.strip_prefix('=').unwrap_or(value);
                return format!("{flag}={}", redact_header_argument(value));
            }
            if is_flag(arg) {
                let (name, value) = arg
                    .split_once('=')
                    .map_or((arg, None), |(n, v)| (n, Some(v)));
                in_url_window = value.is_none() && is_url_flag(name);
                in_extra_inputs_window = value.is_none() && name == "--extra-inputs";
                in_header_window = value.is_none() && matches!(name, "--header" | "-H");
                return match value {
                    Some(value) if matches!(name, "--header" | "-H") => {
                        format!("{name}={}", redact_header_argument(value))
                    }
                    // An extra-inputs value is request-body content, not a
                    // URL: check it before the URL-shaped-value arm.
                    Some(value) if name == "--extra-inputs" => {
                        format!(
                            "{name}={}",
                            aiperf_core::model::exchange::redact::redact_extra_inputs_token(value)
                        )
                    }
                    Some(value) if is_url_flag(name) || looks_like_url(value) => {
                        let redacted = aiperf_core::model::exchange::redact::redact_url(value);
                        if redacted == value {
                            arg.to_owned()
                        } else {
                            format!("{name}={}", shell_quote(&redacted))
                        }
                    }
                    _ => arg.to_owned(),
                };
            }
            if in_header_window {
                redact_header_argument(arg)
            } else if in_extra_inputs_window {
                aiperf_core::model::exchange::redact::redact_extra_inputs_token(arg)
            } else if in_url_window || looks_like_url(arg) {
                aiperf_core::model::exchange::redact::redact_url(arg)
            } else {
                arg.to_owned()
            }
        })
        .collect();
    build_cli_command(&argv)
}

/// Sanitize the header parser's pair/JSON forms before quoting can obscure values.
fn redact_header_argument(value: &str) -> String {
    if value.starts_with('{') {
        let Ok(mut headers) =
            serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(value)
        else {
            return REDACTED_VALUE.to_owned();
        };
        let mut changed = false;
        for (name, value) in &mut headers {
            if aiperf_core::model::exchange::redact::is_sensitive_header_name(name) {
                *value = serde_json::Value::String(REDACTED_VALUE.to_owned());
                changed = true;
            } else if let serde_json::Value::String(text) = value
                && looks_like_url(text)
            {
                let redacted = aiperf_core::model::exchange::redact::redact_url(text);
                changed |= redacted != *text;
                *text = redacted;
            }
        }
        return if changed || aiperf_core::model::exchange::redact::json_has_duplicate_keys(value) {
            serde_json::to_string(&headers).unwrap_or_else(|_| REDACTED_VALUE.to_owned())
        } else {
            value.to_owned()
        };
    }
    let mut pairs = Vec::new();
    for pair in value.split(',') {
        let Some((name, value)) = pair.split_once(':') else {
            return REDACTED_VALUE.to_owned();
        };
        pairs.push(
            if aiperf_core::model::exchange::redact::is_sensitive_header_name(name.trim()) {
                format!("{name}:{REDACTED_VALUE}")
            } else if looks_like_url(value) {
                format!(
                    "{name}:{}",
                    aiperf_core::model::exchange::redact::redact_url(value)
                )
            } else {
                pair.to_owned()
            },
        );
    }
    pairs.join(",")
}

/// Flags whose values are URLs: any `*url*`/`*uri*` flag plus the URL-valued
/// collector flags and `-u`.
fn is_url_flag(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    name == "-u"
        || name.contains("url")
        || name.contains("uri")
        || matches!(
            name.as_str(),
            "--input-file" | "--server-metrics" | "--gpu-telemetry"
        )
}

/// A value carrying a scheme or a query string.
fn looks_like_url(value: &str) -> bool {
    value.contains("://") || value.contains('?')
}

/// Python `shlex.quote` for a rewritten inline URL value.
fn shell_quote(value: &str) -> String {
    if !value.is_empty()
        && value.chars().all(|character| {
            character.is_ascii_alphanumeric()
                || matches!(
                    character,
                    '_' | '@' | '%' | '+' | '=' | ':' | ',' | '.' | '/' | '-'
                )
        })
    {
        return value.to_owned();
    }
    format!("'{}'", value.replace('\'', "'\"'\"'"))
}

/// Synthesizes the redacted command string the oracle's `build_cli_command()`
/// produces for `sys.argv == ["aiperf", *argv_after_program]`.
pub(crate) fn build_cli_command<S: AsRef<str>>(argv_after_program: &[S]) -> String {
    let args: Vec<Arg> = argv_after_program
        .iter()
        .map(|arg| coerce_value(arg.as_ref()))
        .collect();
    let mut cmd = String::from("aiperf");
    for arg in redact_cli_args(args) {
        cmd.push(' ');
        match arg {
            Arg::Str(s) if !s.starts_with('-') && s != "profile" => {
                cmd.push('\'');
                cmd.push_str(&s);
                cmd.push('\'');
            }
            Arg::Str(s) | Arg::Other(s) => cmd.push_str(&s),
        }
    }
    redact_cli_command(&cmd)
}

/// A coerced argv element: a Python `str`, or any other value already
/// rendered with `str()`.
enum Arg {
    Str(String),
    Other(String),
}

/// `aiperf.config.loader.parsing.coerce_value` for a string input.
fn coerce_value(value: &str) -> Arg {
    let lower = value.to_lowercase();
    match lower.as_str() {
        "true" => return Arg::Other("True".to_owned()),
        "false" => return Arg::Other("False".to_owned()),
        "none" | "null" => return Arg::Other("None".to_owned()),
        _ => {}
    }
    if py_isdigit(value) && (!value.starts_with('0') || value == "0") {
        if let Some(int) = py_int_repr(value, false) {
            return Arg::Other(int);
        }
        return Arg::Str(value.to_owned());
    }
    if let Some(rest) = value.strip_prefix('-')
        && py_isdigit(rest)
        && (!value.starts_with("-0") || value == "-0")
    {
        if let Some(int) = py_int_repr(rest, true) {
            return Arg::Other(int);
        }
        return Arg::Str(value.to_owned());
    }
    if value.matches('.').count() == 1 {
        let unsigned_digits = py_isdigit(&value.replace('.', ""));
        let negative_digits = value
            .strip_prefix('-')
            .is_some_and(|rest| py_isdigit(&rest.replace('.', "")));
        if unsigned_digits || negative_digits {
            if let Some(float) = py_float_value(value) {
                return Arg::Other(float_str(float));
            }
            return Arg::Str(value.to_owned());
        }
    }
    Arg::Str(value.to_owned())
}

/// Decimal value of a Unicode Decimal_Number character (what `int()` accepts).
fn decimal_value(c: char) -> Option<u32> {
    let cp = u32::from(c);
    let idx = DECIMAL_ZEROS.partition_point(|&zero| zero <= cp);
    let zero = DECIMAL_ZEROS[idx.checked_sub(1)?];
    let value = cp - zero;
    (value < 10).then_some(value)
}

fn is_digit_only(c: char) -> bool {
    let cp = u32::from(c);
    DIGIT_ONLY_RANGES
        .iter()
        .any(|&(lo, hi)| (lo..=hi).contains(&cp))
}

/// CPython `str.isdigit`.
fn py_isdigit(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| decimal_value(c).is_some() || is_digit_only(c))
}

/// `str(int(digits))` with an optional sign; `None` where `int()` raises.
fn py_int_repr(digits: &str, negative: bool) -> Option<String> {
    let mut ascii = String::with_capacity(digits.len());
    for c in digits.chars() {
        let value = decimal_value(c)?;
        if ascii.is_empty() && value == 0 {
            continue;
        }
        ascii.push(char::from_digit(value, 10)?);
    }
    if ascii.is_empty() {
        return Some("0".to_owned());
    }
    if negative {
        ascii.insert(0, '-');
    }
    Some(ascii)
}

/// `float(value)` for a signed single-dot decimal string; `None` where
/// `float()` raises.
fn py_float_value(value: &str) -> Option<f64> {
    let mut ascii = String::with_capacity(value.len() + 2);
    for c in value.chars() {
        match c {
            '-' | '.' => ascii.push(c),
            _ => ascii.push(char::from_digit(decimal_value(c)?, 10)?),
        }
    }
    if ascii.ends_with('.') {
        ascii.push('0');
    }
    let ascii = match ascii.strip_prefix("-.") {
        Some(rest) => format!("-0.{rest}"),
        None => match ascii.strip_prefix('.') {
            Some(rest) => format!("0.{rest}"),
            None => ascii,
        },
    };
    ascii.parse().ok()
}

/// Whether the token after a sensitive flag is its value and must be redacted.
#[derive(Clone, Copy)]
enum RedactNext {
    No,
    Always,
    UnlessFlag,
}

/// `_redact_cli_args`.
fn redact_cli_args(args: Vec<Arg>) -> Vec<Arg> {
    let mut out = Vec::with_capacity(args.len());
    let mut redact_next = RedactNext::No;
    for arg in args {
        let next_is_flag = matches!(&arg, Arg::Str(s) if s.starts_with('-'));
        match std::mem::replace(&mut redact_next, RedactNext::No) {
            RedactNext::Always => {
                out.push(Arg::Str(REDACTED_VALUE.to_owned()));
                continue;
            }
            RedactNext::UnlessFlag if !next_is_flag => {
                out.push(Arg::Str(REDACTED_VALUE.to_owned()));
                continue;
            }
            RedactNext::UnlessFlag | RedactNext::No => {}
        }
        if let Arg::Str(s) = &arg
            && s.starts_with('-')
        {
            let name = s.trim_start_matches('-').to_lowercase();
            let (key, inline) = name
                .split_once('=')
                .map_or((name.as_str(), None), |(key, value)| (key, Some(value)));
            if key == "server-profiler-start-body"
                || CLI_COMMAND_SENSITIVE_TOKENS
                    .iter()
                    .any(|token| key.contains(token))
            {
                // Credential flags with an empty inline value still redact the
                // following token, matching the oracle's conservative scanner.
                // An explicitly empty profiler body renders redacted inline and
                // also redacts a following non-flag token, which may be a
                // separately passed body; a following flag stays visible.
                let is_profiler_body = key == "server-profiler-start-body";
                if inline.is_none() || (!is_profiler_body && inline == Some("")) {
                    out.push(arg);
                    redact_next = RedactNext::Always;
                } else {
                    let flag = s.split_once('=').map_or(s.as_str(), |(flag, _)| flag);
                    out.push(Arg::Str(format!("{flag}={REDACTED_VALUE}")));
                    if is_profiler_body && inline == Some("") {
                        redact_next = RedactNext::UnlessFlag;
                    }
                }
                continue;
            }
        }
        out.push(arg);
    }
    out
}

/// `redact_cli_command`.
fn redact_cli_command(cmd: &str) -> String {
    let mut cmd = cmd.to_owned();
    for pattern in CLI_SECRET_PATTERNS.iter() {
        cmd = pattern
            .replace_all(&cmd, |caps: &Captures<'_>| {
                format!("{}'{REDACTED_VALUE}'", &caps[1])
            })
            .into_owned();
    }
    cmd = URL_FLAG_PATTERN
        .replace_all(&cmd, |caps: &Captures<'_>| {
            let open = caps.get(2).map_or("", |m| m.as_str());
            let close = caps.get(4).map_or("", |m| m.as_str());
            let redacted = aiperf_core::model::exchange::redact::redact_url(&caps[3]);
            // Remote-input inline redaction uses shell quoting; preserve the
            // established rendering of every other URL flag and benign value.
            if open.is_empty()
                && close.is_empty()
                && &caps[1] == "--input-file="
                && redacted != caps[3]
            {
                format!("{}{}", &caps[1], shell_quote(&redacted))
            } else {
                format!("{}{open}{}{close}", &caps[1], redacted)
            }
        })
        .into_owned();
    cmd = STRAY_URL_USERINFO_PATTERN
        .replace_all(&cmd, |caps: &Captures<'_>| {
            format!("{}{REDACTED_VALUE}@", &caps[1])
        })
        .into_owned();
    redact_stray_bare_userinfo_after_url_flags(&cmd)
}

/// `_redact_stray_bare_userinfo_after_url_flags`.
fn redact_stray_bare_userinfo_after_url_flags(cmd: &str) -> String {
    let mut out = String::with_capacity(cmd.len());
    let mut in_url_window = false;
    let mut handle_token = |token: &str, out: &mut String| {
        if token.is_empty() {
            return;
        }
        if token == "--url" || token == "-u" || token == "--server-profiler-url" {
            in_url_window = true;
            out.push_str(token);
            return;
        }
        let mut chars = token.chars();
        // The oracle's own flag rule for this pass (PY_ALPHA-based), kept
        // distinct from the shared `is_cli_flag_token` predicate.
        let is_flag_token = chars.next() == Some('-')
            && chars.next().is_some_and(|second| {
                token.starts_with("--") || PY_ALPHA.is_match(second.encode_utf8(&mut [0; 4]))
            });
        if is_flag_token {
            in_url_window = false;
            out.push_str(token);
            return;
        }
        if in_url_window {
            let redacted = STRAY_BARE_USERINFO_PATTERN.replace_all(token, |caps: &Captures<'_>| {
                format!("{}{REDACTED_VALUE}@", &caps[1])
            });
            out.push_str(&redacted);
        } else {
            out.push_str(token);
        }
    };
    let mut last = 0;
    for separator in WHITESPACE_RUN.find_iter(cmd) {
        handle_token(&cmd[last..separator.start()], &mut out);
        out.push_str(separator.as_str());
        last = separator.end();
    }
    handle_token(&cmd[last..], &mut out);
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn printable_command_redacts_custom_header_values_before_rendering() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| assert!(crate::profile::split_header_short_argument("-vH").is_some()))
            .expect("spawn profile schema builder")
            .join()
            .expect("build profile short-switch schema");
        let custom = [
            "auth",
            "token",
            "secret",
            "password",
            "passwd",
            "credential",
            "cookie",
            "apikey",
            "api-key",
            "api_key",
            "session",
            "signature",
            "sas-key",
            "access-key",
            "private-key",
        ]
        .map(|fragment| format!("X-Custom-{fragment}"));
        for name in SENSITIVE_HEADER_NAMES
            .iter()
            .copied()
            .map(str::to_owned)
            .chain(custom)
        {
            for name in [name.clone(), name.to_uppercase()] {
                for flag in ["--header", "-H", "-vH", "-vvH"] {
                    let pair = format!(" {name} : REDACTION-CLI-CANARY:'with space\" ");
                    let json = format!(r#"{{"{name}":"REDACTION-CLI-CANARY","keep":"safe"}}"#);
                    let duplicate = format!(r#"{{"{name}":"REDACTION-CLI-CANARY","{name}":null}}"#);
                    for value in [
                        pair,
                        json,
                        duplicate,
                        format!("{name}:REDACTION-CLI-CANARY,X-Tracking:safe"),
                    ] {
                        for mode in 0..3 {
                            if mode == 2 && flag.starts_with("--") {
                                continue;
                            }
                            let argv = if mode != 0 {
                                vec![
                                    "profile".to_owned(),
                                    if mode == 1 {
                                        format!("{flag}={value}")
                                    } else {
                                        format!("{flag}{value}")
                                    },
                                    "--model".to_owned(),
                                    "mock-model".to_owned(),
                                ]
                            } else {
                                vec![
                                    "profile".to_owned(),
                                    flag.to_owned(),
                                    value.clone(),
                                    "--model".to_owned(),
                                    "mock-model".to_owned(),
                                ]
                            };
                            let printed = printable_cli_command(&argv);
                            assert!(
                                !printed.contains("REDACTION-CLI-CANARY"),
                                "credential leaked in header echo"
                            );
                            assert!(printed.contains("<redacted>"), "header echo marker absent");
                            assert!(
                                printed.contains("--model 'mock-model'"),
                                "header window consumed next flag"
                            );
                        }
                    }
                }
            }
        }
        for value in [
            "X-Tracking:trace-safe",
            "X-User-Email:alice@example.com",
            "Content-Type:application/json",
            r#"{"X-Tracking": "trace-safe"}"#,
        ] {
            assert_eq!(redact_header_argument(value), value);
        }
        for value in [
            "X-Endpoint:https://example.invalid/?token=REDACTION-URL-CANARY&keep=1",
            r#"{"X-Endpoint":"https://example.invalid/?token=REDACTION-URL-CANARY&keep=1"}"#,
        ] {
            let printed = printable_cli_command(&["profile".to_owned(), format!("-H{value}")]);
            assert!(
                !printed.contains("REDACTION-URL-CANARY"),
                "header URL credential leaked"
            );
            assert!(printed.contains("keep=1"), "benign URL parameter changed");
            assert!(printed.contains("<redacted>"), "URL marker absent");
        }
        for value in [
            r#"{"X-Endpoint":"https://example.invalid/?token=REDACTION-URL-CANARY&keep=1","X-Endpoint":"safe"}"#,
            concat!(
                r#"{"X-Endpoint":"https://example.invalid/?token=REDACTION-URL-CANARY&keep=1","X-"#,
                r"\",
                r#"u0045ndpoint":"safe"}"#
            ),
        ] {
            let printed = printable_cli_command(&["profile", "--header", value]);
            assert!(
                !printed.contains("REDACTION-URL-CANARY"),
                "shadowed URL credential leaked"
            );
            assert!(printed.contains("safe"), "effective benign header lost");
        }
        let attached = printable_cli_command(&[
            "profile",
            "-HX-Custom-Auth:REDACTION-CLI-CANARY=tail",
            "--model",
            "safe",
        ]);
        assert!(
            !attached.contains("REDACTION-CLI-CANARY"),
            "attached header credential leaked"
        );
        assert!(
            attached.contains("--model 'safe'"),
            "attached value consumed next flag"
        );
        assert_eq!(redact_header_argument("{malformed"), REDACTED_VALUE);
        assert_eq!(redact_header_argument("malformed"), REDACTED_VALUE);
    }

    #[test]
    fn printable_api_key_command_is_stable_at_the_execution_boundary() {
        let printed = printable_cli_command(&[
            "profile",
            "--api-key",
            "producer-credential-canary",
            "--model",
            "mock-model",
        ]);
        assert_eq!(
            printed,
            "aiperf profile --api-key '<redacted>' --model 'mock-model'"
        );
        assert_eq!(
            aiperf_core::model::exchange::redact::redact_cli_command(&printed),
            printed
        );
    }

    #[test]
    fn printable_command_redacts_extra_inputs_credentials_the_oracle_leaks() {
        // A credential passed as a request-body extra input never
        // reaches the printed command line, in pair or JSON form, in the
        // flag's value window or inline. The oracle prints them verbatim.
        let argv = [
            "profile",
            "--extra-inputs",
            "api_key:SECRET-EXTRA-1",
            "ignore_eos:true",
            "--extra-inputs=min_tokens:SECRET-EXTRA-2",
            "--extra-inputs",
            "{\"token\": \"SECRET-EXTRA-3\", \"keep\": 1}",
            "--model",
            "mock-model",
            "auth_token:SECRET-EXTRA-4",
        ];
        let printed = printable_cli_command(&argv);
        for secret in ["SECRET-EXTRA-1", "SECRET-EXTRA-2", "SECRET-EXTRA-3"] {
            assert!(!printed.contains(secret), "leaked {secret}: {printed}");
        }
        for expected in [
            "--extra-inputs 'api_key:<redacted>' 'ignore_eos:true'",
            "--extra-inputs=min_tokens:<redacted>",
            // Redacted JSON re-serializes compactly (order preserved).
            "--extra-inputs '{\"token\":\"<redacted>\",\"keep\":1}'",
            "--model 'mock-model'",
            // The window closed at --model: a later credential-shaped bare
            // token is ordinary positional text.
            "auth_token:SECRET-EXTRA-4",
        ] {
            assert!(printed.contains(expected), "lost {expected}: {printed}");
        }
    }

    #[test]
    fn printable_command_redacts_credentials_the_oracle_leaves_in_other_url_flags() {
        let argv = [
            "profile",
            "--endpoint-url",
            "http://127.0.0.1:18450/v1?api_key=SECRETURLKEY99&model=m",
            "--server-metrics",
            "http://user:pw@h:9400/metrics?token=SECRETQUERY123",
        ];
        let printed = printable_cli_command(&argv);
        assert!(!printed.contains("SECRETURLKEY99"), "{printed}");
        for argv in [
            [
                "profile",
                "--endpoint-url",
                "127.0.0.1:18450?api_key=SCHEMELESS6",
            ],
            [
                "profile",
                "--server-metrics",
                "127.0.0.1:9400/metrics?token=SCHEMELESS6",
            ],
            [
                "profile",
                "--endpoint-url",
                "alice:SCHEMELESS6@127.0.0.1:8000",
            ],
            [
                "profile",
                "--endpoint-url=127.0.0.1:1?sig=SCHEMELESS6",
                "--streaming",
            ],
        ] {
            let printed = printable_cli_command(&argv);
            assert!(!printed.contains("SCHEMELESS6"), "{printed}");
        }
        // Non-URL `user:value@host` tokens stay as the oracle prints them.
        let header =
            printable_cli_command(&["profile", "--header", "X-User-Email:alice@example.com"]);
        assert!(header.contains("alice@example.com"), "{header}");
        assert!(!printed.contains("SECRETQUERY123"), "{printed}");
        assert!(!printed.contains("user:pw@"), "{printed}");
        assert!(printed.contains("model=m"), "{printed}");
    }

    #[test]
    fn empty_inline_credential_flags_redact_the_following_token() {
        for name in ["--api-key", "--api_token", "--AUTHORIZATION"] {
            let inline = format!("{name}=");
            let argv = [inline.as_str(), "credential-canary", "--concurrency", "2"];
            let expected = format!("aiperf {inline} '<redacted>' --concurrency 2");
            assert_eq!(build_cli_command(&argv), expected);
            assert_eq!(printable_cli_command(&argv), expected);
        }
        let repeated = [
            "--api-key=",
            "first-canary",
            "--api-token=second-canary",
            "--authorization",
            "third-canary",
        ];
        for printed in [
            build_cli_command(&repeated),
            printable_cli_command(&repeated),
        ] {
            for secret in ["first-canary", "second-canary", "third-canary"] {
                assert!(!printed.contains(secret), "{printed}");
            }
        }
        assert_eq!(build_cli_command(&["--api-key="]), "aiperf --api-key=");
    }

    #[test]
    fn profiler_cli_redaction_pins_separate_and_inline_shell_rendering() {
        let separate = printable_cli_command(&[
            "profile",
            "--server-profiler-url",
            "https://worker1?token=first-secret",
            "worker2?token=second-secret&region=us",
            "--server-profiler-start-body",
            "{\"num_steps\":2,\"token\":\"body-secret\"}",
            "--concurrency",
            "2",
        ]);
        assert_eq!(
            separate,
            "aiperf profile --server-profiler-url 'https://worker1?token=<redacted>' \
             'worker2?token=<redacted>&region=us' --server-profiler-start-body '<redacted>' \
             --concurrency 2"
        );

        let inline = printable_cli_command(&[
            "profile",
            "--server-profiler-url=https://worker1?token=first-secret",
            "--server-profiler-start-body={\"num_steps\":2,\"token\":\"body-secret\"}",
            "--concurrency",
            "2",
        ]);
        assert_eq!(
            inline,
            "aiperf profile --server-profiler-url='https://worker1?token=<redacted>' \
             --server-profiler-start-body='<redacted>' --concurrency 2"
        );
        assert_eq!(
            printable_cli_command(&[
                "profile",
                "--server-profiler-start-body=",
                "--concurrency",
                "2",
            ]),
            "aiperf profile --server-profiler-start-body='<redacted>' --concurrency 2"
        );
        let separate_body = [
            "profile",
            "--server-profiler-start-body=",
            "{\"num_steps\":2,\"token\":\"body-secret\"}",
            "--concurrency",
            "2",
        ];
        for printed in [
            build_cli_command(&separate_body),
            printable_cli_command(&separate_body),
        ] {
            assert!(!printed.contains("body-secret"), "{printed}");
            assert_eq!(
                printed,
                "aiperf profile --server-profiler-start-body='<redacted>' '<redacted>' \
                 --concurrency 2"
            );
        }

        for argv in [
            vec![
                "profile",
                "--server-profiler-url",
                "https://worker1?token=repeat-one",
                "--server-profiler-url",
                "https://worker2?token=repeat-two&region=us",
            ],
            vec![
                "profile",
                "--server-profiler-url",
                "https://worker1?token=comma-one,https://worker2?token=comma-two&region=us",
            ],
        ] {
            let printed = printable_cli_command(&argv);
            for canary in ["repeat-one", "repeat-two", "comma-one", "comma-two"] {
                assert!(!printed.contains(canary), "{canary} leaked: {printed}");
            }
            assert!(printed.contains("region=us"), "{printed}");
        }

        let delimiter =
            printable_cli_command(&["profile", "--server-profiler-url=user:pa/ss@worker:9090"]);
        assert_eq!(
            delimiter,
            "aiperf profile --server-profiler-url='<redacted>@worker:9090'"
        );
    }

    #[test]
    fn printable_command_is_the_oracle_string_for_every_oracle_case() {
        // `redact_url` is idempotent on the oracle's output: no oracle case
        // still carries a URL credential, so the printed line equals it.
        let cases: Vec<serde_json::Value> =
            serde_json::from_str(include_str!("cli_command_cases.json")).unwrap();
        for (index, case) in cases.into_iter().enumerate() {
            let argv: Vec<String> = case["argv"]
                .as_array()
                .unwrap()
                .iter()
                .map(|arg| arg.as_str().unwrap().to_owned())
                .collect();
            let expected = case["expected"].as_str().unwrap();
            let printed = printable_cli_command(&argv);
            if printed != expected {
                // Credential hardening and malformed header refusal may differ.
                let inline_header = argv.iter().any(|arg| {
                    arg.strip_prefix("--header=")
                        .and_then(|value| value.split_once(':'))
                        .is_some_and(|(name, _)| {
                            aiperf_core::model::exchange::redact::is_sensitive_header_name(
                                name.trim(),
                            )
                        })
                });
                let malformed_header = argv.windows(2).any(|pair| {
                    matches!(pair[0].as_str(), "--header" | "-H")
                        && !pair[1].contains(':')
                        && !pair[1].starts_with('{')
                });
                assert!(
                    (expected.contains("://") || inline_header || malformed_header)
                        && printed.contains("<redacted>"),
                    "unexpected printable-command divergence at fixture {index}"
                );
            }
        }
    }
    use super::*;

    #[derive(serde::Deserialize)]
    struct Case {
        argv: Vec<String>,
        expected: String,
    }

    /// Every oracle golden case, byte-exact.
    #[test]
    fn cli_command_cases() {
        let cases: Vec<Case> = serde_json::from_str(include_str!("cli_command_cases.json"))
            .expect("golden cases parse");
        assert!(cases.len() >= 80, "only {} golden cases", cases.len());
        let failures: Vec<String> = cases
            .iter()
            .filter_map(|case| {
                let actual = build_cli_command(&case.argv);
                (actual != case.expected).then(|| {
                    format!(
                        "argv:     {:?}\nexpected: {:?}\nactual:   {:?}",
                        case.argv, case.expected, actual
                    )
                })
            })
            .collect();
        assert!(
            failures.is_empty(),
            "{} of {} cases differ from the oracle:\n\n{}",
            failures.len(),
            cases.len(),
            failures.join("\n\n")
        );
    }

    /// Inputs the oracle raises on stay quoted strings here (documented
    /// divergence).
    #[test]
    fn digit_only_characters_stay_strings() {
        assert_eq!(build_cli_command(&["\u{b2}"]), "aiperf '\u{b2}'");
        assert_eq!(build_cli_command(&["1.\u{b2}"]), "aiperf '1.\u{b2}'");
        assert_eq!(build_cli_command(&["-\u{b2}"]), "aiperf -\u{b2}");
    }

    /// A password containing `@` redacts the whole userinfo, where the oracle
    /// stops at the first `@` and leaves the password's tail in the output
    /// (documented divergence, so this case is not in the oracle golden).
    #[test]
    fn a_password_containing_at_redacts_the_whole_userinfo() {
        assert_eq!(
            build_cli_command(&["--url", "ftp://a@b@c"]),
            "aiperf --url 'ftp://<redacted>@c'"
        );
        assert_eq!(
            build_cli_command(&["--url", "postgresql://u:p@ss@host/db"]),
            "aiperf --url 'postgresql://<redacted>@host/db'"
        );
    }

    #[test]
    fn input_file_credentials_are_redacted_by_the_base_and_product_helpers() {
        let value = "https://user:password@example.test/trace.jsonl?X-Amz-Signature=secret&keep=1";
        let inline = format!("--input-file={value}");
        for argv in [
            vec!["profile", "--input-file", value],
            vec!["profile", inline.as_str()],
        ] {
            let base = build_cli_command(&argv);
            let printable = printable_cli_command(&argv);
            for rendered in [base, printable] {
                assert!(!rendered.contains("password"), "{rendered}");
                assert!(!rendered.contains("secret"), "{rendered}");
                assert!(rendered.contains("keep=1"), "{rendered}");
                assert!(rendered.contains("<redacted>"), "{rendered}");
            }
        }
        assert_eq!(
            printable_cli_command(&["profile", "--input-file", "local.jsonl"]),
            "aiperf profile --input-file 'local.jsonl'"
        );
    }
}
