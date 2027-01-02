// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicitly named, validated environment-variable reads for AIPerf's
//! internal Rust tunables.
//!
//! # Documentation conventions
//!
//! Every read goes through [`read_raw`]/[`read_raw_os`]. The consuming module
//! colocates a plain string name constant with `@env type`, `@env default`, and
//! `@env description` doc fields for source-only documentation. A static scalar
//! default uses `@env default: const` with the `DEFAULT_`-prefixed literal
//! constant as the next item after the name constant, in the same file and scope.
//! Only single-line scalar literals are supported; computed, presence-based, and
//! other non-scalar behavior retains descriptive default prose. The description
//! must state any quirks of the read: presence-based, silent-ignore of invalid
//! values, warn-and-fallback, inverted default, and similar.

use std::fmt;

pub mod hf_route;

/// Error raised while reading or validating a single variable from the
/// environment. Reports the offending variable name and a message;
/// `Display`-only per this repo's library-error convention.
#[derive(Debug)]
pub struct EnvError {
    var: &'static str,
    message: String,
}

impl EnvError {
    /// Builds an error naming `var` with a human-readable `message`.
    pub fn new(var: &'static str, message: impl Into<String>) -> Self {
        Self {
            var,
            message: message.into(),
        }
    }

    /// The environment variable name this error is about.
    pub fn var(&self) -> &'static str {
        self.var
    }

    /// The human-readable detail, without the variable name — for wrappers
    /// that name the variable themselves and must not print it twice.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for EnvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} rejected: {}", self.var, self.message)
    }
}

impl std::error::Error for EnvError {}

/// Reads one explicitly named environment variable as a raw string, for
/// call sites that apply their own validation on top of the raw value
/// (e.g. a finite-number-in-range check). Distinguishes "unset" (`Ok(None)`) from "set but not
/// valid Unicode" (`Err`) the same way [`std::env::var`] does, but reports a
/// uniform [`EnvError`] for the latter case.
pub fn read_raw(var: &'static str) -> Result<Option<String>, EnvError> {
    match std::env::var(var) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(raw)) => {
            Err(EnvError::new(var, format!("non-Unicode value {raw:?}")))
        }
    }
}

/// Reads one explicitly named environment variable as a raw OS string, for
/// path-typed call sites where non-Unicode values must keep working with
/// `std::env::var_os` semantics. Infallible:
/// `std::env::var_os` distinguishes only set/unset.
pub fn read_raw_os(var: &'static str) -> Option<std::ffi::OsString> {
    std::env::var_os(var)
}

/// Whether a native acquisition offline switch is enabled.
///
/// Only trimmed, case-insensitive `1`, `on`, `yes`, and `true` enable it.
/// False, empty, unrelated, and non-Unicode values remain online. This is
/// deliberately neither a presence check nor the twelve-spelling Pydantic
/// boolean grammar used by authored configuration.
pub fn offline_flag_enabled(var: &'static str) -> bool {
    read_raw(var).ok().flatten().is_some_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "yes" | "true"
        )
    })
}

/// Pydantic's int-from-string grammar, shared by every environment reader.
///
/// Surrounding whitespace is trimmed; a leading `+`/`-` is allowed; digits may
/// carry single internal underscores; and a fractional part is accepted only
/// when it is all zeros (`"9090.0"` is 9090, `"9090.5"` is refused). Exponent
/// notation is refused, matching pydantic's `int` validator.
pub fn parse_python_int(text: &str) -> Option<i64> {
    let text = text.trim();
    let (negative, digits) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text.strip_prefix('+').unwrap_or(text)),
    };
    let (whole, fraction) = match digits.split_once('.') {
        Some((whole, fraction)) => (whole, Some(fraction)),
        None => (digits, None),
    };
    if fraction
        .is_some_and(|fraction| fraction.is_empty() || !fraction.bytes().all(|byte| byte == b'0'))
    {
        return None;
    }
    let whole = strip_python_underscores(whole)?;
    if whole.is_empty() || !whole.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let magnitude: i64 = whole.parse().ok()?;
    Some(if negative { -magnitude } else { magnitude })
}

/// Drop single internal underscores, refusing the leading, trailing, and
/// consecutive forms pydantic refuses.
fn strip_python_underscores(text: &str) -> Option<String> {
    if text.starts_with('_') || text.ends_with('_') || text.contains("__") {
        return None;
    }
    Some(text.replace('_', ""))
}

/// A compression environment value cannot be represented by the typed config.
#[derive(Debug)]
pub enum CompressionSettingError {
    /// A compression setting contains non-Unicode bytes.
    NonUnicodeEnvironment,
    /// A compression setting is not a valid integer.
    InvalidType {
        /// The environment variable name.
        name: &'static str,
    },
    /// A compression setting is outside its accepted range.
    OutOfRange {
        /// The environment variable name.
        name: &'static str,
        /// The violated constraint, as a static description.
        constraint: &'static str,
    },
}

impl fmt::Display for CompressionSettingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonUnicodeEnvironment => formatter
                .write_str("operator environment contains a non-Unicode AIPERF setting value"),
            Self::InvalidType { name } => write!(
                formatter,
                "operator setting `{name}` is not a valid integer"
            ),
            Self::OutOfRange { name, constraint } => {
                write!(
                    formatter,
                    "operator setting `{name}` is out of range ({constraint})"
                )
            }
        }
    }
}

impl std::error::Error for CompressionSettingError {}

/// Documentation entry for the `AIPERF_COMPRESSION_ZSTD_LEVEL` singleton read.
///
/// @env type: i32 (1..=22)
/// @env default: const
/// @env description: Zstandard level used when the operator or native results sidecar re-compresses a downloaded result file on disk (Python AIPerf's `Environment.COMPRESSION.ZSTD_LEVEL`). Both native consumers validate it at startup. Unset falls back to the default; a malformed or out-of-range (not 1..=22) value fails startup.
pub const AIPERF_COMPRESSION_ZSTD_LEVEL_ENV: &str = "AIPERF_COMPRESSION_ZSTD_LEVEL";
const DEFAULT_COMPRESSION_ZSTD_LEVEL: i32 = 3;

/// Documentation entry for the `AIPERF_COMPRESSION_CHUNK_SIZE` singleton read.
///
/// @env type: u32 (1024..=1048576)
/// @env default: const
/// @env description: Chunk size, in bytes, consumed as the native results sidecar's read quantum (Python AIPerf's `Environment.COMPRESSION.CHUNK_SIZE`); the operator validates it at startup but ignores it when downloading, while the sidecar reads with this quantum and does not re-chunk bytes on the wire. Unset falls back to the default; a malformed or out-of-range (not 1024..=1048576) value fails native startup.
pub const AIPERF_COMPRESSION_CHUNK_SIZE_ENV: &str = "AIPERF_COMPRESSION_CHUNK_SIZE";
const DEFAULT_COMPRESSION_CHUNK_SIZE: u32 = 65_536;

/// Read and range-check one compression integer through the shared pydantic
/// grammar. Diagnostics name the variable and constraint, never its raw value.
fn compression_int(
    name: &'static str,
    default: i64,
    minimum: i64,
    maximum: i64,
    constraint: &'static str,
) -> Result<i64, CompressionSettingError> {
    let Some(text) = read_raw(name).map_err(|_| CompressionSettingError::NonUnicodeEnvironment)?
    else {
        return Ok(default);
    };
    let value = parse_python_int(&text).ok_or(CompressionSettingError::InvalidType { name })?;
    if value < minimum || value > maximum {
        return Err(CompressionSettingError::OutOfRange { name, constraint });
    }
    Ok(value)
}

/// `Environment.COMPRESSION.ZSTD_LEVEL` (`AIPERF_COMPRESSION_ZSTD_LEVEL`,
/// default 3, bounded 1..=22 in Python).
pub fn compression_zstd_level() -> Result<i32, CompressionSettingError> {
    let level = compression_int(
        AIPERF_COMPRESSION_ZSTD_LEVEL_ENV,
        i64::from(DEFAULT_COMPRESSION_ZSTD_LEVEL),
        1,
        22,
        "1..=22",
    )?;
    // The bound proves this narrowing cannot fail.
    Ok(level as i32)
}

/// `Environment.COMPRESSION.CHUNK_SIZE` (`AIPERF_COMPRESSION_CHUNK_SIZE`,
/// default 65536, bounded 1024..=1048576 in Python).
pub fn compression_chunk_size() -> Result<u32, CompressionSettingError> {
    let size = compression_int(
        AIPERF_COMPRESSION_CHUNK_SIZE_ENV,
        i64::from(DEFAULT_COMPRESSION_CHUNK_SIZE),
        1_024,
        1_048_576,
        "1024..=1048576",
    )?;
    // The bound proves this narrowing cannot fail.
    Ok(size as u32)
}

/// Validate every `AIPERF_COMPRESSION_*` setting used by result downloads.
pub fn validate_compression_settings() -> Result<(), CompressionSettingError> {
    compression_zstd_level()?;
    compression_chunk_size()?;
    Ok(())
}

/// Controls whether invalid boolean diagnostics may include the raw value.
#[derive(Debug, Clone, Copy)]
pub enum BoolValueRedaction {
    /// Omit the value for credential-adjacent environment surfaces.
    Redact,
    /// Include the debug-formatted value for configuration diagnostics.
    Expose,
}

/// Pydantic's twelve case-insensitive boolean spellings, without trimming, for
/// callers that keep their own error type (the operator environment grammar).
pub fn python_bool_spelling(value: &str) -> Option<bool> {
    match value.to_ascii_lowercase().as_str() {
        "1" | "true" | "t" | "yes" | "y" | "on" => Some(true),
        "0" | "false" | "f" | "no" | "n" | "off" => Some(false),
        _ => None,
    }
}

/// Parse Pydantic's twelve case-insensitive boolean spellings, without trimming.
///
/// The diagnostic policy is explicit so credential-adjacent callers cannot
/// accidentally inherit configuration diagnostics that echo the raw value.
pub fn parse_python_bool(
    var: &'static str,
    value: &str,
    redaction: BoolValueRedaction,
) -> Result<bool, EnvError> {
    python_bool_spelling(value).ok_or_else(|| {
        EnvError::new(
            var,
            match redaction {
                BoolValueRedaction::Redact => "expected 1/true/t/yes/y/on or 0/false/f/no/n/off (case-insensitive, no whitespace)".to_owned(),
                BoolValueRedaction::Expose => format!("must be a boolean (true/false, 1/0, yes/no, y/n, t/f, on/off), got {value:?}"),
            },
        )
    })
}

/// Parse the pinned Python oracle's Pydantic float-string grammar.
///
/// Plain numbers allow surrounding whitespace. Single internal underscores
/// are dropped, but the underscore path rejects surrounding whitespace and
/// leading, trailing, or consecutive underscores. Callers apply their own
/// finiteness and range policy to the parsed value.
pub fn parse_oracle_float(raw: &str) -> Option<f64> {
    if raw.contains('_') {
        if raw != raw.trim() || raw.starts_with('_') || raw.ends_with('_') || raw.contains("__") {
            return None;
        }
        raw.replace('_', "").parse().ok()
    } else {
        raw.trim().parse().ok()
    }
}

/// Parse the pinned Python oracle's Pydantic integer-string grammar into an
/// unsigned value.
///
/// The oracle trims surrounding whitespace, accepts a leading sign, allows
/// single underscores *between digits*, and accepts an all-zero fractional
/// suffix (`10000.0`, `1_0.00`). It rejects `1e4`, `5.`, `.0`, `1.5`, `+_5`,
/// leading/trailing or doubled underscores, and underscores inside the
/// fraction. A negative value other than `-0` never parses, so a `ge=0`
/// oracle field rejects it; callers apply their own range policy to the
/// parsed value.
///
/// Deliberate narrowness: Pydantic's own scanner also coerces a few malformed
/// strings (`0-0` and `0__1` both parse there, as 0 and 1). Every well-formed
/// spelling is accepted here; those malformed coercions are refused, so the
/// difference is fail-closed and names the variable at the call site.
pub fn parse_oracle_int(raw: &str) -> Option<u64> {
    let text = raw.trim();
    if text.is_empty() {
        return None;
    }
    let (is_negative, unsigned) = match text.as_bytes()[0] {
        b'+' => (false, &text[1..]),
        b'-' => (true, &text[1..]),
        _ => (false, text),
    };
    let (integer, fraction) = match unsigned.split_once('.') {
        Some((integer, fraction)) => (integer, Some(fraction)),
        None => (unsigned, None),
    };
    if let Some(fraction) = fraction
        && (fraction.is_empty() || !fraction.bytes().all(|byte| byte == b'0'))
    {
        return None;
    }
    // Underscores separate digits only: never leading, trailing, doubled, or
    // adjacent to the sign or the decimal point.
    let mut digits = String::with_capacity(integer.len());
    let mut previous_underscore = false;
    for (index, character) in integer.char_indices() {
        match character {
            '_' if index == 0 || previous_underscore => return None,
            '_' => previous_underscore = true,
            '0'..='9' => {
                previous_underscore = false;
                digits.push(character);
            }
            _ => return None,
        }
    }
    if digits.is_empty() || previous_underscore {
        return None;
    }
    let value = digits.parse::<u64>().ok()?;
    if is_negative && value != 0 {
        return None;
    }
    Some(value)
}

/// Parse an optional oracle integer within an inclusive `u32` range.
///
/// `None` selects `default`. A malformed, negative, or out-of-range value is
/// an error naming `var`; callers with a deliberate
/// warn-and-default policy can handle that error without maintaining a second
/// numeric parser.
pub fn parse_bounded_u32(
    raw: Option<&str>,
    var: &'static str,
    default: u32,
    min: u32,
    max: u32,
) -> Result<u32, EnvError> {
    let Some(raw) = raw else {
        return Ok(default);
    };
    let value = parse_oracle_int(raw)
        .and_then(|value| u32::try_from(value).ok())
        .filter(|value| (min..=max).contains(value))
        .ok_or_else(|| {
            EnvError::new(
                var,
                format!("must be an integer in {min}..={max}, got {raw:?}"),
            )
        })?;
    Ok(value)
}

/// Parse an optional oracle float within an inclusive finite range.
///
/// `None` selects `default`. NaN, infinities, malformed values, and values
/// outside the range are rejected with the variable name.
pub fn parse_bounded_f64(
    raw: Option<&str>,
    var: &'static str,
    default: f64,
    min: f64,
    max: f64,
) -> Result<f64, EnvError> {
    let Some(raw) = raw else {
        return Ok(default);
    };
    parse_oracle_float(raw)
        .filter(|value| value.is_finite() && *value >= min && *value <= max)
        .ok_or_else(|| {
            EnvError::new(
                var,
                format!("must be a finite number in {min}..={max}, got {raw:?}"),
            )
        })
}

/// The oracle's process-wide ambient-HTTP opt-in (`_HTTPSettings.TRUST_ENV`,
/// `env_prefix="AIPERF_HTTP_"`).
///
/// @env type: bool
/// @env default: const
/// @env description: Opt the HTTP lanes that mirror Python AIPerf's `AioHttpClient` session into the ambient proxy environment (`HTTP_PROXY`/`HTTPS_PROXY`/`NO_PROXY`): benchmark inference traffic (mapped onto `endpoint.proxy_from_env`), media URL prefetch, server-metrics and DCGM GPU-telemetry scrapes, and the public-dataset download lane's `.netrc` credentials. Only a true Python-style boolean (`1/true/t/yes/y/on`) enables it. The Config-v2 inference overlay rejects a set but unparseable value; the media, metrics, and public-dataset lane-local reads treat unset, empty, false, or unparseable values as disabled. Ambient proxying always excludes loopback, and the public-dataset download lane honors the proxy environment unconditionally (this switch only gates its `.netrc` credentials).
pub const HTTP_TRUST_ENV: &str = "AIPERF_HTTP_TRUST_ENV";
const DEFAULT_HTTP_TRUST_ENV: bool = false;

/// Whether the process opts the oracle-mirroring HTTP lanes into the ambient
/// proxy environment.
///
/// The oracle reads `Environment.HTTP.TRUST_ENV` (default `False`) for its
/// inference, media, and metrics (server-metrics and DCGM) aiohttp sessions.
/// This is the shared lenient read for the lane-local consumers: the media,
/// server-metrics and DCGM lanes set their transport's ambient proxy decision from it, and the
/// public-dataset lane gates its `.netrc` credentials on it. Benchmark traffic
/// does not use it: the Config-v2 overlay reads the same variable separately
/// and strictly (rejecting an unparseable value) and maps it onto
/// `endpoint.proxy_from_env`. Here an unset, empty, or unparseable value is
/// `false`; only a true Python-style spelling enables it.
pub fn http_trust_env() -> bool {
    read_raw(HTTP_TRUST_ENV)
        .ok()
        .flatten()
        .and_then(|raw| python_bool_spelling(&raw))
        .unwrap_or(DEFAULT_HTTP_TRUST_ENV)
}

#[cfg(test)]
mod tests {
    use super::{
        BoolValueRedaction, parse_bounded_f64, parse_bounded_u32, parse_oracle_float,
        parse_oracle_int, parse_python_bool,
    };

    #[test]
    fn python_bool_spellings_and_diagnostics() {
        for redaction in [BoolValueRedaction::Redact, BoolValueRedaction::Expose] {
            for (spellings, expected) in [
                (["1", "true", "t", "yes", "y", "on"], true),
                (["0", "false", "f", "no", "n", "off"], false),
            ] {
                for raw in spellings {
                    for value in [raw.to_owned(), raw.to_ascii_uppercase()] {
                        assert_eq!(
                            parse_python_bool("BOOL", &value, redaction).unwrap(),
                            expected
                        );
                    }
                }
            }
            for raw in [
                "",
                " true",
                "false ",
                "\t1\n",
                "2",
                "ＴＲＵＥ",
                "secret-value",
            ] {
                let error = parse_python_bool("BOOL", raw, redaction).unwrap_err();
                assert_eq!(error.var(), "BOOL");
                match redaction {
                    BoolValueRedaction::Redact => {
                        assert_eq!(
                            error.message(),
                            "expected 1/true/t/yes/y/on or 0/false/f/no/n/off (case-insensitive, no whitespace)"
                        );
                        assert!(!format!("{error:?}").contains("secret-value"));
                    }
                    BoolValueRedaction::Expose => assert_eq!(
                        error.message(),
                        format!(
                            "must be a boolean (true/false, 1/0, yes/no, y/n, t/f, on/off), got {raw:?}"
                        )
                    ),
                }
            }
        }
    }

    #[test]
    fn oracle_int_grammar_matches_pydantic_strings() {
        // Verified against the pinned oracle's own pydantic (2.13.4 /
        // pydantic_core 2.46.4): every accepted spelling below returns the
        // same value there, and every rejected spelling raises.
        for (raw, expected) in [
            ("10000", 10_000),
            (" 25000 ", 25_000),
            ("  +5  ", 5),
            ("+5", 5),
            ("+1_0", 10),
            ("10_000", 10_000),
            (" 10_000 ", 10_000),
            (" 1_0 ", 10),
            ("1_0", 10),
            ("1_000_000", 1_000_000),
            ("0", 0),
            ("0_0", 0),
            ("00", 0),
            ("007", 7),
            ("10000.0", 10_000),
            ("0.0", 0),
            ("1.000", 1),
            ("1.00", 1),
            (" 1.0 ", 1),
            ("1_0.0", 10),
            ("1_0.00", 10),
            ("-0", 0),
            ("-0.0", 0),
        ] {
            assert_eq!(parse_oracle_int(raw), Some(expected), "{raw:?}");
        }
        for raw in [
            "", " ", "invalid", "１０", "_10", "10_", "1__0", "+_5", "10.5", "1_0.5", "1.0_0",
            "1e4", "1e0", ".0", "5.", "+", "-", "  ", "0x10", "+ 5", "inf", "nan", "-1", "-1.0",
            // Pydantic's scanner coerces these malformed strings; the native
            // parser deliberately refuses them (fail-closed, documented).
            "0-0", "0__1", "0___1", "0_-0", "0-_0",
        ] {
            assert_eq!(parse_oracle_int(raw), None, "{raw:?}");
        }
    }

    #[test]
    fn bounded_numbers_cover_defaults_ranges_and_invalid_values() {
        assert_eq!(parse_bounded_u32(None, "U32", 7, 1, 10).unwrap(), 7);
        for (raw, expected) in [("1", 1), (" 1_0 ", 10), ("5.0", 5), ("-0", 0)] {
            assert_eq!(
                parse_bounded_u32(Some(raw), "U32", 7, 0, 10).unwrap(),
                expected,
                "{raw:?}"
            );
        }
        for raw in ["", "bogus", "-1", "11", "1.5", "4294967296"] {
            let error = parse_bounded_u32(Some(raw), "U32", 7, 0, 10).unwrap_err();
            assert_eq!(error.var(), "U32");
            assert!(error.to_string().contains("0..=10"), "{error}");
        }

        assert_eq!(parse_bounded_f64(None, "F64", 2.5, 1.0, 10.0).unwrap(), 2.5);
        for (raw, expected) in [("1", 1.0), ("1_0.5", 10.5), ("1e1", 10.0)] {
            assert_eq!(
                parse_bounded_f64(Some(raw), "F64", 2.5, 1.0, 10.5).unwrap(),
                expected,
                "{raw:?}"
            );
        }
        for raw in ["", "bogus", "NaN", "inf", "0.5", "11"] {
            let error = parse_bounded_f64(Some(raw), "F64", 2.5, 1.0, 10.5).unwrap_err();
            assert_eq!(error.var(), "F64");
            assert!(error.to_string().contains("1..=10.5"), "{error}");
        }
    }

    #[test]
    fn oracle_float_grammar_matches_pydantic_strings() {
        for (raw, expected) in [
            (" 25 ", 25.0),
            ("1e1", 10.0),
            ("+1", 1.0),
            (".01", 0.01),
            ("1_0", 10.0),
            ("+_1", 1.0),
            ("1_.0", 1.0),
            ("1e_1", 10.0),
        ] {
            assert_eq!(parse_oracle_float(raw), Some(expected), "{raw:?}");
        }
        for raw in ["", "invalid", "１", "_1", "1_", "1__0", " 1_0", "1_0 "] {
            assert_eq!(parse_oracle_float(raw), None, "{raw:?}");
        }
        assert!(parse_oracle_float("NaN").unwrap().is_nan());
        assert!(parse_oracle_float("inf").unwrap().is_infinite());
    }
}

#[cfg(test)]
mod compression_tests {
    use super::*;

    #[test]
    fn int_spellings_match_pydantic_coercion() {
        for (raw, expected) in [
            ("9090", 9090),
            (" 9090 ", 9090),
            ("9090.0", 9090),
            ("9090.00", 9090),
            ("1_000", 1000),
            ("1_0.0", 10),
            ("+9090", 9090),
            ("-9090", -9090),
            ("09090", 9090),
        ] {
            assert_eq!(parse_python_int(raw), Some(expected), "{raw:?}");
        }
        for raw in [
            "9090.5", "1e3", "9.0e2", ".0", "0.", "1_000_", "_1000", "1__000", "+_1", "0x10", "",
        ] {
            assert_eq!(parse_python_int(raw), None, "{raw:?}");
        }
    }

    #[test]
    fn compression_settings_keep_the_default_and_honor_a_valid_value() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::compression_settings_keep_the_default_and_honor_a_valid_value"
            ),
            &[
                ("AIPERF_COMPRESSION_ZSTD_LEVEL", None),
                ("AIPERF_COMPRESSION_CHUNK_SIZE", None),
            ],
        ) {
            return;
        }
        assert_eq!(compression_zstd_level().unwrap(), 3);
        assert_eq!(compression_chunk_size().unwrap(), 65_536);
        assert!(validate_compression_settings().is_ok());
        // SAFETY: this test runs in its own child process.
        unsafe {
            std::env::set_var("AIPERF_COMPRESSION_ZSTD_LEVEL", " 4 ");
            std::env::set_var("AIPERF_COMPRESSION_CHUNK_SIZE", "131072");
        }
        assert_eq!(compression_zstd_level().unwrap(), 4);
        assert_eq!(compression_chunk_size().unwrap(), 131_072);
        // SAFETY: this test runs in its own child process.
        unsafe {
            std::env::set_var("AIPERF_COMPRESSION_ZSTD_LEVEL", "1_0");
            std::env::set_var("AIPERF_COMPRESSION_CHUNK_SIZE", "1048576");
        }
        assert_eq!(compression_zstd_level().unwrap(), 10);
        assert_eq!(compression_chunk_size().unwrap(), 1_048_576);
        assert!(validate_compression_settings().is_ok());
    }

    #[test]
    fn compression_settings_refuse_a_malformed_or_out_of_range_value() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::compression_settings_refuse_a_malformed_or_out_of_range_value"
            ),
            &[
                ("AIPERF_COMPRESSION_ZSTD_LEVEL", None),
                ("AIPERF_COMPRESSION_CHUNK_SIZE", None),
            ],
        ) {
            return;
        }
        for text in ["0", "23", "-1", "abc", "6.5"] {
            // SAFETY: this test runs in its own child process.
            unsafe {
                std::env::set_var("AIPERF_COMPRESSION_ZSTD_LEVEL", text);
            }
            let error = compression_zstd_level().unwrap_err();
            assert!(
                error.to_string().contains("AIPERF_COMPRESSION_ZSTD_LEVEL"),
                "{text:?} must be refused by name: {error}"
            );
            assert!(validate_compression_settings().is_err());
        }
        // SAFETY: clear zstd so the chunk failure is attributable to chunk alone.
        unsafe {
            std::env::remove_var("AIPERF_COMPRESSION_ZSTD_LEVEL");
        }
        for text in ["512", "2097152", "abc", "1_0"] {
            // SAFETY: this test runs in its own child process.
            unsafe {
                std::env::set_var("AIPERF_COMPRESSION_CHUNK_SIZE", text);
            }
            let error = compression_chunk_size().unwrap_err();
            assert!(
                error.to_string().contains("AIPERF_COMPRESSION_CHUNK_SIZE"),
                "{text:?} must be refused by name: {error}"
            );
            assert!(validate_compression_settings().is_err());
        }
    }
}
