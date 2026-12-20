// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Harbor task environment overrides and private dotenv input; never process mutation.

use std::{collections::BTreeMap, fs::OpenOptions, io::Read, path::Path, sync::LazyLock};

#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;

use aiperf_workloads::agent::api::environment::SecretValue;
use anyhow::{Context, Result};
use regex::Regex;

use crate::literal_regex::literal_regex;

pub(super) struct OracleEnvironment {
    #[cfg(unix)]
    pub(super) agent: BTreeMap<String, String>,
    #[cfg(unix)]
    pub(super) verifier: BTreeMap<String, String>,
    #[cfg(unix)]
    pub(super) values: BTreeMap<String, SecretValue>,
}

impl OracleEnvironment {
    pub(super) fn parse(
        agent: &[String],
        verifier: &[String],
        path: Option<&Path>,
    ) -> Result<Self> {
        #[cfg(unix)]
        {
            Ok(Self {
                agent: overrides(agent)?,
                verifier: overrides(verifier)?,
                values: load(path)?,
            })
        }
        #[cfg(not(unix))]
        {
            overrides(agent)?;
            overrides(verifier)?;
            load(path)?;
            Ok(Self {})
        }
    }
}

pub(super) fn overrides(values: &[String]) -> Result<BTreeMap<String, String>> {
    values
        .iter()
        .map(|entry| {
            let (name, value) = entry
                .split_once('=')
                .context("task environment override requires KEY=VALUE")?;
            Ok((name.trim().to_owned(), value.trim().to_owned()))
        })
        .collect()
}

#[cfg(all(test, unix))]
std::thread_local! {
    static LOAD_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(all(test, unix))]
pub(super) fn load_calls() -> u64 {
    LOAD_CALLS.with(std::cell::Cell::get)
}

pub(super) fn load(path: Option<&Path>) -> Result<BTreeMap<String, SecretValue>> {
    #[cfg(all(test, unix))]
    LOAD_CALLS.with(|calls| calls.set(calls.get() + 1));
    load_with(
        Path::new(".env.local"),
        path,
        |name| std::env::var(name).ok(),
        |name| std::env::var_os(name).is_some(),
    )
}

fn load_with(
    local: &Path,
    path: Option<&Path>,
    mut host: impl FnMut(&str) -> Option<String>,
    mut host_is_set: impl FnMut(&str) -> bool,
) -> Result<BTreeMap<String, SecretValue>> {
    // Harbor checks an explicit path before calling python-dotenv, even when
    // loading is disabled. This check grants no authority to other eval readers.
    if let Some(path) = path {
        anyhow::ensure!(path.exists(), "explicit task environment file not found");
    }
    // python-dotenv 1.2.2 checks this before opening either
    // file. Case is ignored, whitespace is not; never mutate the host process.
    if is_disabled(host("PYTHON_DOTENV_DISABLED").as_deref()) {
        return Ok(BTreeMap::new());
    }
    let mut values = BTreeMap::new();
    if local.is_file() {
        let bytes = read_operator_environment_file(local, "local task environment file")?;
        let text = std::str::from_utf8(&bytes).context("task environment file must be UTF-8")?;
        values = parse(text, false, &mut host);
        // Harbor loads .env.local without overriding an existing host variable.
        values.retain(|name, _| !host_is_set(name));
    }
    // The first load may itself introduce the disabling variable, which Harbor's
    // second load observes. Keep that precedence in this private map as well.
    let disabled = values
        .get("PYTHON_DOTENV_DISABLED")
        .map(|value| value.exposed().to_owned())
        .or_else(|| host("PYTHON_DOTENV_DISABLED"));
    if let Some(path) = path.filter(|_| !is_disabled(disabled.as_deref())) {
        let bytes = read_operator_environment_file(path, "explicit task environment file")?;
        let text = std::str::from_utf8(&bytes).context("task environment file must be UTF-8")?;
        let explicit = parse(text, true, |name| {
            values
                .get(name)
                .map(|value| value.exposed().to_owned())
                .or_else(|| host(name))
        });
        values.extend(explicit);
    }
    Ok(values)
}

fn is_disabled(value: Option<&str>) -> bool {
    value.is_some_and(|value| {
        // Of Unicode casefold's non-ASCII equivalents, long-s can occur in
        // these ASCII truth words ("yeſ" -> "yes"). Do not trim whitespace.
        let folded = value.to_lowercase().replace('\u{17f}', "s");
        matches!(folded.as_str(), "1" | "true" | "t" | "yes" | "y")
    })
}

// Only the foreground CLI's operator-selected env file and .env.local use this
// read authority. Following symlinks here does not relax shared eval inputs or
// controller-mounted Secret readers. Check the opened handle, not its pathname;
// nonblocking open refuses a FIFO without waiting for an untrusted writer.
fn read_operator_environment_file(path: &Path, kind: &str) -> Result<Vec<u8>> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    options.custom_flags(libc::O_CLOEXEC | libc::O_NONBLOCK);
    let file = options
        .open(path)
        .with_context(|| format!("unable to read {kind}"))?;
    anyhow::ensure!(file.metadata()?.is_file(), "{kind} is not a regular file");
    let mut bytes = Vec::new();
    file.take(super::MAX_EVAL_INPUT_BYTES + 1)
        .read_to_end(&mut bytes)
        .with_context(|| format!("unable to read {kind}"))?;
    anyhow::ensure!(
        bytes.len() as u64 <= super::MAX_EVAL_INPUT_BYTES,
        "{kind} exceeds {} bytes",
        super::MAX_EVAL_INPUT_BYTES
    );
    Ok(bytes)
}

// python-dotenv resolves each value against previous file bindings over the host
// environment. An unassigned key masks the host only during interpolation and
// is not exported. Invalid bindings are skipped without echoing private input.
fn parse(
    text: &str,
    override_host: bool,
    mut lookup: impl FnMut(&str) -> Option<String>,
) -> BTreeMap<String, SecretValue> {
    // DotEnv._get_stream opens UTF-8 files with Python's universal newlines.
    // Normalize before matching, including inside quoted keys/values, but retain
    // the BOM: python-dotenv uses utf-8, not utf-8-sig.
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut values: BTreeMap<String, Option<String>> = BTreeMap::new();
    let mut rest = text.as_str();
    while !rest.is_empty() {
        let (key, value) = match read_binding(&mut rest) {
            Ok(Some(binding)) => binding,
            Ok(None) => continue,
            Err(()) => {
                // Reader.parse_binding recovers from its CURRENT cursor. A
                // successfully consumed multiline quoted value must not expose
                // interior lines as new bindings when its suffix is malformed.
                let _ = read_pattern(&mut rest, &DOTENV.rest_of_line);
                continue;
            }
        };
        let resolved = value.map(|value| {
            expand(&value, |name| {
                let file_value = || {
                    values
                        .get(name)
                        .map(|value| value.clone().unwrap_or_default())
                };
                if override_host {
                    file_value().or_else(|| lookup(name))
                } else {
                    lookup(name).or_else(file_value)
                }
            })
        });
        values.insert(key.to_owned(), resolved);
    }
    values
        .into_iter()
        .filter_map(|(name, value)| value.map(|value| (name, SecretValue::new(value))))
        .collect()
}

// Exact regular grammar from python-dotenv 1.2.2. Rust's
// Unicode White_Space omits Python's C0 FS/GS/RS/US whitespace, so include those
// explicitly. Ordered greedy captures preserve the oracle's quote-alternative
// priority (including its backtracking choice of a final backslash + quote).
struct DotenvPatterns {
    multiline_whitespace: Regex,
    whitespace: Regex,
    export: Regex,
    single_quoted_key: Regex,
    unquoted_key: Regex,
    equal_sign: Regex,
    single_quoted_value: Regex,
    double_quoted_value: Regex,
    unquoted_value: Regex,
    comment: Regex,
    end_of_line: Regex,
    rest_of_line: Regex,
    unquoted_comment: Regex,
    single_quote_escapes: Regex,
    double_quote_escapes: Regex,
}

static DOTENV: LazyLock<DotenvPatterns> = LazyLock::new(|| {
    let anchored = |pattern: &str| literal_regex(&format!(r"\A(?:{pattern})"));
    let horizontal = r"(?:[^\S\r\n]|[\x1c-\x1f])";
    DotenvPatterns {
        multiline_whitespace: anchored(r"[\s\x1c-\x1f]*"),
        whitespace: anchored(&format!("{horizontal}*")),
        export: anchored(&format!("(?:export{horizontal}+)?")),
        single_quoted_key: anchored(r"'([^']+)'"),
        unquoted_key: anchored(r"([^=#\s\x1c-\x1f]+)"),
        equal_sign: anchored(&format!("(={horizontal}*)")),
        single_quoted_value: anchored(r"'((?:\\'|[^'])*)'"),
        double_quoted_value: anchored(r#""((?:\\"|[^"])*)""#),
        unquoted_value: anchored(r"([^\r\n]*)"),
        comment: anchored(&format!("(?:{horizontal}*#[^\\r\\n]*)?")),
        end_of_line: anchored(&format!("{horizontal}*(?:\\r\\n|\\n|\\r|$)")),
        rest_of_line: anchored(r"[^\r\n]*(?:\r|\n|\r\n)?"),
        unquoted_comment: literal_regex(r"[\s\x1c-\x1f]+#.*"),
        single_quote_escapes: literal_regex(r"\\[\\']"),
        double_quote_escapes: literal_regex(r#"\\[\\'"abfnrtv]"#),
    }
});

fn read_pattern<'a>(rest: &mut &'a str, pattern: &Regex) -> Result<regex::Captures<'a>, ()> {
    let input = *rest;
    let capture = pattern.captures(input).ok_or(())?;
    *rest = &input[capture.get(0).ok_or(())?.end()..];
    Ok(capture)
}

fn read_binding<'a>(rest: &mut &'a str) -> Result<Option<(&'a str, Option<String>)>, ()> {
    read_pattern(rest, &DOTENV.multiline_whitespace)?;
    if rest.is_empty() {
        return Ok(None);
    }
    read_pattern(rest, &DOTENV.export)?;
    let key = if rest.starts_with('#') {
        None
    } else {
        let pattern = if rest.starts_with('\'') {
            &DOTENV.single_quoted_key
        } else {
            &DOTENV.unquoted_key
        };
        Some(read_pattern(rest, pattern)?.get(1).ok_or(())?.as_str())
    };
    read_pattern(rest, &DOTENV.whitespace)?;
    let value = if rest.starts_with('=') {
        read_pattern(rest, &DOTENV.equal_sign)?;
        Some(read_value(rest)?)
    } else {
        None
    };
    read_pattern(rest, &DOTENV.comment)?;
    read_pattern(rest, &DOTENV.end_of_line)?;
    Ok(key.map(|key| (key, value)))
}

#[expect(
    clippy::unreachable,
    reason = "invariant: both escape patterns match only a backslash followed by one of the \
              decoded characters, so every match has an arm"
)]
fn read_value(rest: &mut &str) -> Result<String, ()> {
    let quoted = match rest.chars().next() {
        Some('\'') => Some((&DOTENV.single_quoted_value, &DOTENV.single_quote_escapes)),
        Some('"') => Some((&DOTENV.double_quoted_value, &DOTENV.double_quote_escapes)),
        None | Some('\r' | '\n') => return Ok(String::new()),
        _ => None,
    };
    if let Some((pattern, escapes)) = quoted {
        let capture = read_pattern(rest, pattern)?;
        let value = capture.get(1).ok_or(())?.as_str();
        return Ok(escapes
            .replace_all(value, |capture: &regex::Captures<'_>| match &capture[0] {
                r"\\" => "\\",
                r"\'" => "'",
                r#"\""# => "\"",
                r"\a" => "\u{7}",
                r"\b" => "\u{8}",
                r"\f" => "\u{c}",
                r"\n" => "\n",
                r"\r" => "\r",
                r"\t" => "\t",
                r"\v" => "\u{b}",
                _ => unreachable!("escape regex matches only the decoded ASCII pairs"),
            })
            .into_owned());
    }
    let capture = read_pattern(rest, &DOTENV.unquoted_value)?;
    let value = capture.get(1).ok_or(())?.as_str();
    Ok(DOTENV
        .unquoted_comment
        .replace_all(value, "")
        .trim_end_matches(|c: char| c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}'))
        .to_owned())
}

fn expand(text: &str, mut lookup: impl FnMut(&str) -> Option<String>) -> String {
    static VARIABLES: LazyLock<Regex> =
        LazyLock::new(|| literal_regex(r"\$\{([^}:]*)(?::-(?P<default>[^}]*))?\}"));
    VARIABLES
        .replace_all(text, |capture: &regex::Captures<'_>| {
            lookup(&capture[1]).unwrap_or_else(|| {
                capture
                    .name("default")
                    .map_or("", |value| value.as_str())
                    .to_owned()
            })
        })
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dotenv_disabled_matches_pinned_truth_values_without_trimming() {
        for value in ["1", "true", "TRUE", "t", "T", "yes", "YeS", "yeſ", "y", "Y"] {
            assert!(is_disabled(Some(value)), "{value}");
        }
        for value in ["", "0", "false", "on", " true", "yes ", "2"] {
            assert!(!is_disabled(Some(value)), "{value}");
        }
        assert!(!is_disabled(None));
    }

    #[test]
    fn disabled_loading_still_checks_explicit_path_and_local_can_disable_second_load() {
        let root = tempfile::tempdir().unwrap();
        let local = root.path().join(".env.local");
        let explicit = root.path().join("explicit.env");
        std::fs::write(&local, "PYTHON_DOTENV_DISABLED=1\nMODE=local\n").unwrap();
        std::fs::write(&explicit, "MODE=explicit\n").unwrap();
        let values = load_with(&local, Some(&explicit), |_| None, |_| false).unwrap();
        assert_eq!(values["MODE"].exposed(), "local");
        let host = BTreeMap::from([("PYTHON_DOTENV_DISABLED", "TRUE")]);
        let values = load_with(
            &local,
            Some(&explicit),
            |name| host.get(name).map(|v| (*v).to_owned()),
            |name| host.contains_key(name),
        )
        .unwrap();
        assert!(values.is_empty());
        assert!(
            load_with(
                &local,
                Some(&root.path().join("missing")),
                |name| host.get(name).map(|v| (*v).to_owned()),
                |name| host.contains_key(name)
            )
            .is_err()
        );
    }

    #[cfg(unix)]
    #[test]
    fn operator_environment_authority_follows_symlinks_only_to_bounded_regular_files() {
        let root = tempfile::tempdir().unwrap();
        let source = root.path().join("values");
        std::fs::write(&source, b"MODE=safe\nCOUNT=1\n").unwrap();
        for name in ["explicit.env", ".env.local"] {
            let link = root.path().join(name);
            std::os::unix::fs::symlink(&source, &link).unwrap();
            assert_eq!(
                read_operator_environment_file(&link, "task environment").unwrap(),
                b"MODE=safe\nCOUNT=1\n"
            );
            // The shared no-follow boundary remains in force for all other inputs.
            assert!(super::super::read_bounded_eval_file(&link, "eval configuration").is_err());
        }
        assert!(read_operator_environment_file(root.path(), "task environment").is_err());
        let oversized = std::fs::File::create(&source).unwrap();
        oversized
            .set_len(super::super::MAX_EVAL_INPUT_BYTES + 1)
            .unwrap();
        assert!(read_operator_environment_file(&source, "task environment").is_err());
    }

    #[test]
    fn overrides_preserve_strings_trim_and_last_definition_wins() {
        let result = overrides(&[
            " MODE =true ".into(),
            "MODE={\"x\":1}=tail".into(),
            "EMPTY=".into(),
        ])
        .unwrap();
        assert_eq!(result["MODE"], "{\"x\":1}=tail");
        assert_eq!(result["EMPTY"], "");
        assert!(
            overrides(&["private-no-equals".into()])
                .unwrap_err()
                .to_string()
                .find("private")
                .is_none()
        );
    }

    #[test]
    fn oracle_environment_checks_both_overrides_before_loading_dotenv() {
        let directory = tempfile::tempdir().unwrap();
        let missing = directory.path().join("absent.env");
        for (agent, verifier, expected) in [
            (
                vec!["private-agent-invalid".to_owned()],
                vec!["private-verifier-invalid".to_owned()],
                "task environment override requires KEY=VALUE",
            ),
            (
                vec!["MODE=private-value".to_owned()],
                vec!["private-verifier-invalid".to_owned()],
                "task environment override requires KEY=VALUE",
            ),
            (
                vec!["MODE=private-value".to_owned()],
                vec!["MODE=private-value".to_owned()],
                "explicit task environment file not found",
            ),
        ] {
            let error = match OracleEnvironment::parse(&agent, &verifier, Some(&missing)) {
                Ok(_) => panic!("invalid environment was admitted"),
                Err(error) => error.to_string(),
            };
            assert_eq!(error, expected);
            assert!(!error.contains("private"));
        }
    }

    #[test]
    fn dotenv_lexical_corpus_matches_all_sixteen_pinned_file_outcomes() {
        // Measured python-dotenv 1.2.2 file results, wheel SHA-256
        // 1d8214789a24de455a8b8bd8ae6fe3c6b69a5e3d64aa8a8e5d68e694bbcb285a.
        // Null/unassigned oracle entries are interpolation-only, not exported.
        type Bindings<'a> = &'a [(&'a str, &'a str)];
        let cases: &[(&str, &str, Bindings<'_>)] = &[
            (
                "bom_key",
                "\u{feff}MODE=safe\n",
                &[("\u{feff}MODE", "safe")],
            ),
            (
                "bom_export",
                "\u{feff}export MODE=safe\nKEEP=ok\n",
                &[("KEEP", "ok")],
            ),
            (
                "quoted_one_trailing_slash",
                "A=\"tail\\\"\nNEXT=ok\n",
                &[("A", "tail\\"), ("NEXT", "ok")],
            ),
            (
                "quoted_two_trailing_slashes",
                "A=\"tail\\\\\"\nNEXT=ok\n",
                &[("A", "tail\\"), ("NEXT", "ok")],
            ),
            (
                "quoted_two_slashes_then_quoted_binding",
                "A=\"tail\\\\\"\nB=\"next\"\nKEEP=ok\n",
                &[("KEEP", "ok")],
            ),
            (
                "single_quote_one_trailing_slash",
                "A='tail\\'\nNEXT=ok\n",
                &[("A", "tail\\"), ("NEXT", "ok")],
            ),
            (
                "single_quote_two_slashes_then_quoted_binding",
                "A='tail\\\\'\nB='next'\nKEEP=ok\n",
                &[("KEEP", "ok")],
            ),
            (
                "malformed_multiline_trailing",
                "BAD=\"one\nINJECTED=two\" trailing\nKEEP=ok\n",
                &[("KEEP", "ok")],
            ),
            (
                "malformed_quoted_key",
                "'BAD\nINJECTED'=two trailing\nKEEP=ok\n",
                &[("BAD\nINJECTED", "two trailing"), ("KEEP", "ok")],
            ),
            (
                "unclosed_multiline",
                "BAD=\"one\nMODE=safe\n",
                &[("MODE", "safe")],
            ),
            (
                "python_control_whitespace",
                "\u{1c}MODE=safe\n",
                &[("MODE", "safe")],
            ),
            (
                "python_control_comment",
                "MODE=safe\u{1c}#comment\n",
                &[("MODE", "safe")],
            ),
            (
                "crlf_quoted_multiline",
                "CERT=\"one\r\ntwo\"\r\nKEEP=ok\r\n",
                &[("CERT", "one\ntwo"), ("KEEP", "ok")],
            ),
            (
                "cr_quoted_multiline",
                "CERT='one\rtwo'\rKEEP=ok\r",
                &[("CERT", "one\ntwo"), ("KEEP", "ok")],
            ),
            (
                "unassigned_masks_interpolation",
                "A=one\nA\nB=${A:-fallback}\n",
                &[("B", "")],
            ),
            (
                "standard_quotes_and_defaults",
                "export A=\"a\\nb\"\nB=last\nC=${B}:${MISSING:-fallback}\n",
                &[("A", "a\nb"), ("B", "last"), ("C", "last:fallback")],
            ),
        ];
        assert_eq!(cases.len(), 16);
        let root = tempfile::tempdir().unwrap();
        let absent_local = root.path().join("absent-local.env");
        for (index, (id, input, expected)) in cases.iter().enumerate() {
            let expected: BTreeMap<_, _> = expected
                .iter()
                .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
                .collect();
            let file = root.path().join(format!("case-{index}.env"));
            std::fs::write(&file, input.as_bytes()).unwrap();
            for actual in [
                parse(input, true, |_| None),
                load_with(&absent_local, Some(&file), |_| None, |_| false).unwrap(),
                load_with(&file, None, |_| None, |_| false).unwrap(),
            ] {
                let actual: BTreeMap<_, _> = actual
                    .into_iter()
                    .map(|(name, value)| (name, value.exposed().to_owned()))
                    .collect();
                assert_eq!(actual, expected, "oracle fixture {id}");
            }
        }
    }

    #[test]
    fn dotenv_python_whitespace_quotes_and_escape_rules_match_the_grammar() {
        // Python str.isspace/re.UNICODE includes all four C0 separators in
        // addition to Rust's Unicode White_Space. Exercise every lexer seam.
        for space in [
            '\t', '\u{b}', '\u{c}', ' ', '\u{1c}', '\u{1d}', '\u{1e}', '\u{1f}', '\u{85}',
            '\u{a0}', '\u{1680}', '\u{2000}', '\u{200a}', '\u{2028}', '\u{2029}', '\u{202f}',
            '\u{205f}', '\u{3000}',
        ] {
            let input = format!(
                "{space}export{space}KEY{space}={space}safe{space}#comment\nOTHER{space}={space}'quoted'{space}#comment\nTRAIL=safe{space}\nUNASSIGNED{space}\n"
            );
            let values = parse(&input, true, |_| None);
            assert_eq!(values["KEY"].exposed(), "safe", "U+{:04X}", space as u32);
            assert_eq!(
                values["OTHER"].exposed(),
                "quoted",
                "U+{:04X}",
                space as u32
            );
            assert_eq!(values["TRAIL"].exposed(), "safe", "U+{:04X}", space as u32);
            assert!(!values.contains_key("UNASSIGNED"));
        }
        let values = parse(
            r#"EMPTY_SINGLE=''
EMPTY_DOUBLE=""
UNKNOWN="\q"
SINGLE='\n\\\''
DOUBLE="\a\b\f\n\r\t\v\'\\\""
''=invalid
KEEP=ok
"#,
            true,
            |_| None,
        );
        assert_eq!(values["EMPTY_SINGLE"].exposed(), "");
        assert_eq!(values["EMPTY_DOUBLE"].exposed(), "");
        assert_eq!(values["UNKNOWN"].exposed(), "\\q");
        assert_eq!(values["SINGLE"].exposed(), "\\n\\'");
        assert_eq!(
            values["DOUBLE"].exposed(),
            "\u{7}\u{8}\u{c}\n\r\t\u{b}'\\\""
        );
        assert!(!values.contains_key(""));
        assert_eq!(values["KEEP"].exposed(), "ok");
    }

    #[test]
    fn dotenv_quotes_multiline_exports_defaults_and_precedence_are_private() {
        let values = parse(
            "\u{feff}export MODE = safe # comment\nQUOTED='two\nlines'\nESCAPED=\"a\\nb\"\nMODE=last\nEXPANDED=${MODE}:${HOST}:${MISSING:-fallback}\nEMPTY=\nSET_EMPTY=${EMPTY:-other}\nUNASSIGNED\nMASKED=${UNASSIGNED:-default}\n# ignored\ninvalid line\nHASH=hash#kept\n",
            true,
            |name| match name {
                "HOST" => Some("private-canary".into()),
                "UNASSIGNED" => Some("host-value".into()),
                _ => None,
            },
        );
        assert_eq!(values["QUOTED"].exposed(), "two\nlines");
        assert_eq!(values["ESCAPED"].exposed(), "a\nb");
        assert_eq!(values["EXPANDED"].exposed(), "last:private-canary:fallback");
        assert_eq!(values["SET_EMPTY"].exposed(), "");
        assert_eq!(values["MASKED"].exposed(), "");
        assert_eq!(values["HASH"].exposed(), "hash#kept");
        assert!(!values.contains_key("UNASSIGNED"));
        assert!(!format!("{values:?}").contains("private-canary"));
    }
}
