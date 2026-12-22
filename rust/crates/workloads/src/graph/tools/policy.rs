// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic guarded shell-command policy for recorded replay.

use bytes::Bytes;

use super::environment::TraceEnvironmentError;

/// One command policy decision with explicit agent-visible rejection semantics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CommandDisposition {
    /// Send the authored command to the sandbox.
    Execute,
    /// Return a synthetic terminal command result without running it in the sandbox.
    Synthetic(ToolCommandResult),
}

/// Terminal result emitted by one sandbox command trial.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCommandResult {
    /// Combined bounded stdout and stderr bytes.
    pub output: Bytes,
    /// Process-style result code.
    pub exit_code: i32,
    /// Clock-derived command duration in nanoseconds.
    pub duration_ns: u64,
    /// Whether execution reached its deadline.
    pub is_timed_out: bool,
    /// Whether the combined output exceeded the sandbox capture bound.
    pub is_output_truncated: bool,
}

impl ToolCommandResult {
    /// Build an ordinary terminal command result.
    pub fn completed(exit_code: i32, output: Bytes) -> Self {
        Self {
            output,
            exit_code,
            duration_ns: 0,
            is_timed_out: false,
            is_output_truncated: false,
        }
    }

    /// Build a fast deterministic deadline result for a fake or sandbox.
    pub fn timed_out(output: Bytes) -> Self {
        Self {
            output,
            exit_code: 124,
            duration_ns: 0,
            is_timed_out: true,
            is_output_truncated: false,
        }
    }

    /// Build the standard rejected-installer observation.
    pub fn installer_rejected() -> Self {
        Self {
            output: Bytes::from_static(
                b"recorded-agent replay blocked an installer command to preserve the task environment",
            ),
            exit_code: 127,
            duration_ns: 0,
            is_timed_out: false,
            is_output_truncated: false,
        }
    }

    /// Build the content-free refusal for unresolved nested authority or exhausted analysis.
    pub fn unresolved_payload_rejected() -> Self {
        Self::completed(127, Bytes::from_static(
            b"recorded-agent replay blocked an installer command: unresolved nested shell payload or analysis limit; payload content redacted",
        ))
    }

    /// Build the standard rejected-detachment observation.
    pub fn detaching_rejected() -> Self {
        Self {
            output: Bytes::from_static(
                b"recorded-agent replay blocked a detaching command to preserve sandbox containment",
            ),
            exit_code: 127,
            duration_ns: 0,
            is_timed_out: false,
            is_output_truncated: false,
        }
    }
}

/// Evaluates an authored shell command before any sandbox work occurs.
pub trait ToolCommandPolicy {
    /// Return a stable execution or synthetic-observation disposition.
    fn evaluate(&self, command: &str) -> Result<CommandDisposition, TraceEnvironmentError>;
}

/// Lexical recorded-replay policy for recognized installer and detachment commands.
/// Inspects supported nested shell payloads and groups, conservatively refusing
/// unresolved nested authority. This is not a complete shell parser or sandbox.
#[derive(Clone, Copy, Debug, Default)]
pub struct GuardedToolCommandPolicy;

impl ToolCommandPolicy for GuardedToolCommandPolicy {
    fn evaluate(&self, command: &str) -> Result<CommandDisposition, TraceEnvironmentError> {
        let scan = scan_policy_command(command, true)?;
        let result = if scan.is_detaching {
            ToolCommandResult::detaching_rejected()
        } else if scan.is_unresolved {
            ToolCommandResult::unresolved_payload_rejected()
        } else if scan.is_installer {
            ToolCommandResult::installer_rejected()
        } else {
            return Ok(CommandDisposition::Execute);
        };
        Ok(CommandDisposition::Synthetic(result))
    }
}

/// Refuse recognized detachment or failed/exhausted lexical analysis at sandbox admission.
/// Unlike recorded-replay policy, this does not require static nested installer authority.
pub(crate) fn refuses_containment_admission(command: &str) -> bool {
    scan_policy_command(command, false)
        .map(|scan| scan.is_detaching || scan.is_unresolved)
        .unwrap_or(true)
}

const MAX_POLICY_BYTES: usize = 64 * 1024;
const MAX_POLICY_DEPTH: usize = 32;
const MAX_POLICY_WORK: usize = 4 * MAX_POLICY_BYTES;

#[derive(Default)]
struct PolicyScan {
    is_installer: bool,
    is_detaching: bool,
    is_unresolved: bool,
}

#[derive(Clone, Copy)]
struct ScanOptions {
    needs_static_payloads: bool,
}

fn scan_policy_command(
    command: &str,
    needs_static_payloads: bool,
) -> Result<PolicyScan, TraceEnvironmentError> {
    let mut scan = PolicyScan::default();
    let source = policy_shell_source(command)?;
    if source.len() > MAX_POLICY_BYTES {
        scan.is_unresolved = true;
        return Ok(scan);
    }
    let mut remaining = MAX_POLICY_WORK;
    scan_source(
        &source,
        false,
        0,
        &mut remaining,
        &mut scan,
        ScanOptions {
            needs_static_payloads,
        },
    );
    Ok(scan)
}

fn scan_source(
    command: &str,
    is_payload: bool,
    depth: usize,
    remaining: &mut usize,
    scan: &mut PolicyScan,
    options: ScanOptions,
) {
    if depth > MAX_POLICY_DEPTH || command.len() > *remaining {
        scan.is_unresolved = true;
        return;
    }
    *remaining -= command.len();
    let source = without_shell_comments(command);
    let command = source.as_str();
    if is_payload && options.needs_static_payloads && has_unresolved_shell_source(command) {
        scan.is_unresolved = true;
    }
    let mut case_depth = 0usize;
    for segment in top_level_segments(command) {
        let tokens = shell_tokens(segment.trim());
        match executable_tokens(&tokens).first().map(String::as_str) {
            Some("case") => case_depth += 1,
            Some("esac") => case_depth = case_depth.saturating_sub(1),
            _ => {}
        }
        scan.is_installer |= starts_installer(&tokens);
        scan.is_detaching |= starts_detaching_command(&tokens);
        for source in nested_commands(segment, depth, remaining, scan) {
            scan_source(&source, false, depth + 1, remaining, scan, options);
        }
        for source in process_substitution_commands(segment) {
            scan_source(&source, false, depth + 1, remaining, scan, options);
        }
        for source in grouped_commands(segment, case_depth > 0, depth, remaining, scan) {
            scan_source(&source, true, depth + 1, remaining, scan, options);
        }
        for source in shell_command_payloads(&tokens) {
            scan_source(source, true, depth + 1, remaining, scan, options);
        }
        if *remaining == 0 {
            return;
        }
    }
}

fn without_shell_comments(command: &str) -> String {
    let mut source = String::with_capacity(command.len());
    let mut quote = None;
    let mut escaped = false;
    let mut is_comment = false;
    let mut is_word_start = true;
    for character in command.chars() {
        if is_comment {
            if matches!(character, '\n' | '\r') {
                is_comment = false;
                is_word_start = true;
                source.push(character);
            }
        } else if !escaped && quote.is_none() && character == '#' && is_word_start {
            is_comment = true;
        } else {
            source.push(character);
            if escaped {
                escaped = false;
                if character == '\n' {
                    source.pop();
                    source.pop();
                } else {
                    is_word_start = false;
                }
            } else if character == '\\' && quote != Some('\'') {
                escaped = true;
            } else if matches!(character, '\'' | '"') {
                is_word_start = false;
                if quote == Some(character) {
                    quote = None;
                } else if quote.is_none() {
                    quote = Some(character);
                }
            } else {
                is_word_start = quote.is_none() && is_shell_word_boundary(character);
            }
        }
    }
    source
}

fn is_shell_word_boundary(character: char) -> bool {
    character.is_ascii_whitespace() || matches!(character, ';' | '|' | '&' | '(' | ')' | '<' | '>')
}

// Shared quote/escape transition for source-region scanners. Token decoding and
// comment normalization additionally retain word/argument provenance.
fn advance_shell_quote(quote: &mut Option<char>, escaped: &mut bool, character: char) -> bool {
    if *escaped {
        *escaped = false;
    } else if character == '\\' && *quote != Some('\'') {
        *escaped = true;
    } else if matches!(character, '\'' | '"') {
        if *quote == Some(character) {
            *quote = None;
        } else if quote.is_none() {
            *quote = Some(character);
        }
    } else {
        return false;
    }
    true
}

fn is_test_bracket(characters: &[char], index: usize) -> bool {
    let start = if index > 0 && characters[index - 1] == '[' {
        index - 1
    } else {
        index
    };
    let end = if characters.get(index + 1) == Some(&'[') {
        index + 2
    } else {
        index + 1
    };
    (start == 0 || is_shell_word_boundary(characters[start - 1]))
        && characters
            .get(end)
            .is_none_or(|c| is_shell_word_boundary(*c))
}

fn has_unresolved_shell_source(command: &str) -> bool {
    let characters = command.chars().collect::<Vec<_>>();
    let mut quote = None;
    let mut escaped = false;
    let mut brace_depth = 0usize;
    for (index, character) in characters.iter().copied().enumerate() {
        if advance_shell_quote(&mut quote, &mut escaped, character) {
            // Quoted delimiters and escaped characters do not change regions.
        } else if quote != Some('\'') && matches!(character, '$' | '`')
            || quote.is_none()
                && matches!(character, '<' | '>')
                && characters.get(index + 1) == Some(&'(')
            || quote.is_none() && matches!(character, '*' | '?')
            || quote.is_none() && character == '[' && !is_test_bracket(&characters, index)
            || quote.is_none()
                && character == '~'
                && (index == 0
                    || is_shell_word_boundary(characters[index - 1])
                    || characters[index - 1] == '=')
            || quote.is_none()
                && brace_depth > 0
                && (character == ',' || character == '.' && characters.get(index + 1) == Some(&'.'))
        {
            return true;
        } else if quote.is_none()
            && character == '{'
            && characters
                .get(index + 1)
                .is_some_and(|c| !c.is_ascii_whitespace() && !matches!(c, '<' | '>'))
        {
            brace_depth += 1;
        } else if quote.is_none() && character == '}' {
            brace_depth = brace_depth.saturating_sub(1);
        }
    }
    quote.is_some()
        || escaped
        || top_level_segments(command).into_iter().any(|segment| {
            let tokens = shell_tokens(segment.trim());
            let tokens = executable_tokens(&tokens);
            tokens.first().is_some_and(|word| {
                matches!(word.as_str(), "eval" | "source" | "." | "case" | "coproc")
            })
        })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HeredocDelimiter {
    pub(crate) value: String,
    pub(crate) strips_tabs: bool,
    is_quoted: bool,
    is_supported: bool,
}

fn parse_heredoc_delimiter_word(command_line: &str, index: &mut usize) -> (String, bool, bool) {
    let bytes = command_line.as_bytes();
    let mut value = Vec::new();
    let mut quote = None;
    let mut is_quoted = false;
    let mut is_supported = true;
    while *index < bytes.len() {
        let character = bytes[*index];
        match (quote, character) {
            (Some(active), current) if current == active => {
                quote = None;
                *index += 1;
            }
            (Some(b'\''), current) => {
                value.push(current);
                *index += 1;
            }
            (Some(b'"'), b'\\') => {
                let Some(next) = bytes.get(*index + 1).copied() else {
                    value.push(character);
                    *index += 1;
                    continue;
                };
                if matches!(next, b'$' | b'`' | b'"' | b'\\' | b'\n') {
                    if next != b'\n' {
                        value.push(next);
                    } else {
                        is_supported = false;
                    }
                    *index += 2;
                } else {
                    value.push(character);
                    *index += 1;
                }
            }
            (Some(b'"'), current) => {
                value.push(current);
                *index += 1;
            }
            (None, active @ (b'\'' | b'"')) => {
                quote = Some(active);
                is_quoted = true;
                *index += 1;
            }
            (None, b'$') if matches!(bytes.get(*index + 1), Some(b'\'') | Some(b'"')) => {
                is_supported = false;
                value.push(character);
                *index += 1;
            }
            (None, b'\\') => {
                is_quoted = true;
                if let Some(next) = bytes.get(*index + 1).copied() {
                    if next != b'\n' {
                        value.push(next);
                    } else {
                        is_supported = false;
                    }
                    *index += 2;
                } else {
                    *index += 1;
                }
            }
            (None, current)
                if current.is_ascii_whitespace()
                    || matches!(current, b';' | b'|' | b'&' | b'(' | b')' | b'<' | b'>') =>
            {
                break;
            }
            (None, current) => {
                value.push(current);
                *index += 1;
            }
            (Some(_), current) => {
                value.push(current);
                *index += 1;
            }
        }
    }
    is_supported &= quote.is_none();
    (
        String::from_utf8(value).unwrap_or_default(),
        is_quoted,
        is_supported,
    )
}

pub(crate) fn heredoc_delimiters(command_line: &str) -> Vec<HeredocDelimiter> {
    let bytes = command_line.as_bytes();
    let mut delimiters = Vec::new();
    let mut index = 0;
    let mut quote = None;
    while index < bytes.len() {
        match (quote, bytes[index]) {
            (Some(active), character) if character == active => {
                quote = None;
                index += 1;
            }
            (Some(b'"'), b'\\') | (None, b'\\') => {
                index = (index + 2).min(bytes.len());
            }
            (Some(_), _) => index += 1,
            (None, character @ (b'\'' | b'"')) => {
                quote = Some(character);
                index += 1;
            }
            (None, b'<') if bytes.get(index + 1) == Some(&b'<') => {
                index += 2;
                if bytes.get(index) == Some(&b'<') {
                    index += 1;
                    continue;
                }
                let strips_tabs = bytes.get(index) == Some(&b'-');
                index += usize::from(strips_tabs);
                while bytes
                    .get(index)
                    .is_some_and(|character| matches!(character, b' ' | b'\t'))
                {
                    index += 1;
                }
                let (value, is_quoted, is_supported) =
                    parse_heredoc_delimiter_word(command_line, &mut index);
                if !value.is_empty() {
                    delimiters.push(HeredocDelimiter {
                        value,
                        strips_tabs,
                        is_quoted,
                        is_supported,
                    });
                }
            }
            (None, _) => index += 1,
        }
    }
    delimiters
}

fn policy_shell_source(command: &str) -> Result<String, TraceEnvironmentError> {
    let lines = command.split_inclusive('\n').collect::<Vec<_>>();
    let mut source = String::with_capacity(command.len());
    let mut line_index = 0;
    while line_index < lines.len() {
        let command_line = lines[line_index];
        source.push_str(command_line);
        line_index += 1;
        for delimiter in heredoc_delimiters(command_line) {
            if !delimiter.is_supported {
                return Err(TraceEnvironmentError::new(
                    "recorded-agent replay does not support this heredoc delimiter quoting form",
                ));
            }
            while line_index < lines.len() {
                let body_line = lines[line_index];
                let candidate = body_line.strip_suffix('\n').unwrap_or(body_line);
                let candidate = candidate.strip_suffix('\r').unwrap_or(candidate);
                let candidate = if delimiter.strips_tabs {
                    candidate.trim_start_matches('\t')
                } else {
                    candidate
                };
                if candidate == delimiter.value {
                    source.push('\n');
                    line_index += 1;
                    break;
                }
                if !delimiter.is_quoted {
                    source.push_str(body_line);
                }
                line_index += 1;
            }
        }
    }
    Ok(source)
}

fn starts_detaching_command(tokens: &[String]) -> bool {
    let tokens = executable_tokens(tokens);
    tokens.first().is_some_and(|command| {
        let command = strip_shell_expansions(command);
        let command = command.rsplit('/').next().unwrap_or(&command);
        matches!(command, "setsid" | "nohup" | "disown")
    })
}

fn env_split_payload(arguments: &[String]) -> Option<&str> {
    let mut arguments = arguments.iter();
    while let Some(argument) = arguments.next() {
        if argument == "--" {
            break;
        }
        if argument == "-S" || argument == "--split-string" {
            return arguments.next().map(String::as_str);
        }
        if let Some(payload) = argument
            .strip_prefix("--split-string=")
            .or_else(|| argument.strip_prefix("-S"))
        {
            return Some(payload);
        }
        if matches!(argument.as_str(), "-u" | "-C" | "--unset" | "--chdir") {
            arguments.next();
        } else if !argument.starts_with('-') && !is_assignment(argument) {
            break;
        }
    }
    None
}

fn shell_command_payloads(tokens: &[String]) -> Vec<&str> {
    let tokens = executable_tokens(tokens);
    let Some(executable) = tokens.first() else {
        return Vec::new();
    };
    let executable = strip_shell_expansions(executable);
    let executable = executable.rsplit('/').next().unwrap_or(&executable);
    if executable == "env" {
        return env_split_payload(&tokens[1..]).map_or_else(Vec::new, |payload| vec![payload]);
    }
    if !matches!(executable, "bash" | "sh" | "zsh" | "dash" | "ksh") {
        return Vec::new();
    }
    let mut has_command_option = false;
    let mut arguments = tokens[1..].iter();
    while let Some(argument) = arguments.next() {
        if let Some(payload) = argument.strip_prefix("--command=") {
            return vec![payload];
        }
        if argument == "--" {
            return if has_command_option {
                arguments
                    .next()
                    .map_or_else(Vec::new, |payload| vec![payload.as_str()])
            } else {
                Vec::new()
            };
        }
        if matches!(
            argument.as_str(),
            "--option" | "--shopt" | "--rcfile" | "--init-file" | "--emulate"
        ) {
            arguments.next();
            continue;
        }
        if argument == "--command" {
            has_command_option = true;
            continue;
        }
        if (argument.starts_with('-') || argument.starts_with('+'))
            && !argument.starts_with("--")
            && argument.len() > 1
        {
            for option in argument[1..].chars() {
                match option {
                    'c' => has_command_option = true,
                    'o' | 'O' => {
                        arguments.next();
                    }
                    _ => {}
                }
            }
            continue;
        }
        if has_command_option && !argument.starts_with('-') {
            return vec![argument];
        }
        if !argument.starts_with('-') && !argument.starts_with('+') {
            break;
        }
    }
    Vec::new()
}

fn top_level_segments(command: &str) -> Vec<&str> {
    let mut segments = Vec::new();
    let mut start = 0;
    let mut quote = None;
    let mut escaped = false;
    let mut groups = Vec::new();
    let bytes = command.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        if escaped {
            escaped = false;
        } else if byte == b'\\' && quote != Some(b'\'') {
            escaped = true;
        } else if matches!(byte, b'\'' | b'\"') {
            quote = if quote == Some(byte) {
                None
            } else if quote.is_none() {
                Some(byte)
            } else {
                quote
            };
        } else if quote.is_none()
            && (byte == b'('
                || byte == b'{'
                    && bytes.get(index + 1).is_some_and(|byte| {
                        byte.is_ascii_whitespace() || matches!(byte, b'<' | b'>')
                    })
                    && is_group_position(command[..index].chars()))
        {
            groups.push(if byte == b'(' { b')' } else { b'}' });
        } else if quote.is_none() && groups.last() == Some(&byte) {
            groups.pop();
        } else if quote.is_none() && groups.is_empty() && matches!(byte, b';' | b'\n' | b'\r') {
            segments.push(&command[start..index]);
            start = index + 1;
        } else if quote.is_none()
            && groups.is_empty()
            && (matches!(byte, b'&' | b'|') && index > 0 && matches!(bytes[index - 1], b'<' | b'>')
                || byte == b'&' && bytes.get(index + 1) == Some(&b'>'))
        {
            // Descriptor duplication, clobber, and combined-output operators are not separators.
        } else if quote.is_none()
            && groups.is_empty()
            && index + 1 < bytes.len()
            && matches!((byte, bytes[index + 1]), (b'&', b'&') | (b'|', b'|'))
        {
            segments.push(&command[start..index]);
            index += 1;
            start = index + 1;
        } else if quote.is_none() && groups.is_empty() && matches!(byte, b'&' | b'|') {
            segments.push(&command[start..index]);
            start = index + 1;
        }
        index += 1;
    }
    if quote.is_some() || escaped {
        return command.split_whitespace().collect();
    }
    segments.push(&command[start..]);
    segments
}

fn shell_tokens(segment: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut token = String::new();
    let mut quote = None;
    let mut escaped = false;
    let characters = segment.chars().collect::<Vec<_>>();
    let mut index = 0;
    let mut expansion_depth = 0usize;
    let mut is_backtick = false;
    let mut has_token = false;
    let mut has_quoted_token = false;
    let mut redirection_indices = Vec::new();
    while index < characters.len() {
        let character = characters[index];
        if escaped {
            if character != '\n' {
                token.push(character);
                has_token = true;
                has_quoted_token = true;
            }
            escaped = false;
        } else if character == '\\' && quote != Some('\'') {
            escaped = true;
        } else if matches!(character, '\'' | '\"') {
            has_token = true;
            has_quoted_token = true;
            quote = if quote == Some(character) {
                None
            } else if quote.is_none() {
                Some(character)
            } else {
                token.push(character);
                quote
            };
        } else if quote != Some('\'') && character == '`' {
            token.push(character);
            is_backtick = !is_backtick;
        } else if quote != Some('\'') && character == '$' && characters.get(index + 1) == Some(&'(')
        {
            token.push('$');
            token.push('(');
            expansion_depth = expansion_depth.saturating_add(1);
            index += 1;
        } else if expansion_depth > 0 && character == '(' {
            token.push(character);
            expansion_depth = expansion_depth.saturating_add(1);
        } else if expansion_depth > 0 && character == ')' {
            token.push(character);
            expansion_depth -= 1;
        } else if character.is_whitespace()
            && quote.is_none()
            && expansion_depth == 0
            && !is_backtick
        {
            if has_token || !token.is_empty() {
                tokens.push(std::mem::take(&mut token));
                has_token = false;
                has_quoted_token = false;
            }
        } else if quote.is_none()
            && expansion_depth == 0
            && !is_backtick
            && (matches!(character, '<' | '>') && characters.get(index + 1) != Some(&'(')
                || character == '&' && characters.get(index + 1) == Some(&'>'))
        {
            if has_quoted_token || !token.is_empty() && !token.chars().all(|c| c.is_ascii_digit()) {
                tokens.push(std::mem::take(&mut token));
            } else {
                token.clear();
            }
            has_token = false;
            has_quoted_token = false;
            let mut operator = character.to_string();
            while characters
                .get(index + 1)
                .is_some_and(|c| matches!(c, '<' | '>' | '&' | '|'))
            {
                index += 1;
                operator.push(characters[index]);
            }
            redirection_indices.push(tokens.len());
            tokens.push(operator);
        } else {
            token.push(character);
            has_token = true;
        }
        index += 1;
    }
    if escaped {
        token.push('\\');
    }
    if has_token || !token.is_empty() {
        tokens.push(token);
    }
    let mut redirections = redirection_indices.into_iter().peekable();
    let mut is_target = false;
    tokens
        .into_iter()
        .enumerate()
        .filter_map(|(index, token)| {
            if redirections.peek() == Some(&index) {
                redirections.next();
                is_target = true;
                None
            } else if is_target {
                is_target = false;
                None
            } else {
                Some(token)
            }
        })
        .collect()
}

fn starts_installer(tokens: &[String]) -> bool {
    let tokens = executable_tokens(tokens);
    let Some(command) = tokens.first() else {
        return false;
    };
    let command = strip_shell_expansions(command);
    let command = command.rsplit('/').next().unwrap_or(&command);
    is_installer_command(command, tokens[0].as_str())
        || matches!(tokens, [python, flag, module, ..]
        if matches!(strip_shell_expansions(python).as_str(), "python" | "python3")
            && flag == "-m" && module == "pip")
}

fn is_installer_command(command: &str, source_word: &str) -> bool {
    const INSTALLERS: &[&str] = &[
        "pip", "pip3", "conda", "mamba", "apt", "apt-get", "yum", "dnf", "apk",
    ];
    INSTALLERS.contains(&command)
        || has_shell_expansion(source_word)
            && INSTALLERS
                .iter()
                .any(|installer| is_subsequence(command, installer))
}

fn has_shell_expansion(word: &str) -> bool {
    word.contains("$(") || word.contains("${") || word.contains('$') || word.contains('`')
}

fn is_subsequence(candidate: &str, target: &str) -> bool {
    let mut target = target.chars();
    candidate
        .chars()
        .all(|character| target.any(|target| target == character))
}

fn executable_tokens(mut tokens: &[String]) -> &[String] {
    loop {
        while tokens.first().is_some_and(|token| is_assignment(token)) {
            tokens = &tokens[1..];
        }
        if matches!(
            tokens.first().map(String::as_str),
            Some("if" | "while" | "until" | "!" | "then" | "do" | "else" | "elif")
        ) {
            tokens = &tokens[1..];
            continue;
        }
        if matches!(
            tokens
                .first()
                .map(|token| token.rsplit('/').next().unwrap_or(token)),
            Some("sudo" | "env" | "exec")
        ) {
            let wrapper = tokens[0].rsplit('/').next().unwrap_or(&tokens[0]);
            if wrapper == "env" && env_split_payload(&tokens[1..]).is_some() {
                return tokens;
            }
            let is_exec = wrapper == "exec";
            tokens = &tokens[1..];
            while let Some(token) = tokens.first() {
                if token == "--" {
                    tokens = &tokens[1..];
                    break;
                }
                if is_exec && token == "-a"
                    || !is_exec
                        && matches!(
                            token.as_str(),
                            "-u" | "-g" | "-C" | "--unset" | "--chdir" | "--user" | "--group"
                        )
                {
                    tokens = tokens.get(2..).unwrap_or_default();
                } else if is_assignment(token) || token.starts_with('-') {
                    tokens = &tokens[1..];
                } else {
                    break;
                }
            }
            continue;
        }
        if matches!(tokens.first().map(String::as_str), Some("time")) {
            tokens = &tokens[1..];
            if tokens.first().is_some_and(|token| token == "-p") {
                tokens = &tokens[1..];
            }
            if tokens.first().is_some_and(|token| token == "--") {
                tokens = &tokens[1..];
            }
            continue;
        }
        if matches!(
            tokens.first().map(String::as_str),
            Some("command" | "builtin")
        ) {
            tokens = &tokens[1..];
            let mut is_query = false;
            while tokens.first().is_some_and(|token| token.starts_with('-')) {
                is_query |= tokens
                    .first()
                    .is_some_and(|token| token.contains('v') || token.contains('V'));
                tokens = &tokens[1..];
            }
            if is_query {
                return &[];
            }
            continue;
        }
        return tokens;
    }
}

// Bash selects arithmetic structurally: the inner parenthesis must close
// immediately before the outer one. Its arithmetic evaluator, not this lexical
// policy, decides whether the contents are a valid arithmetic expression.
// Observed Bash: adjacent `))` with `pip install requests` errors before execution;
// spaced `) )` or an inner close followed by `|| (true)` executes a subshell.
fn is_arithmetic_expression(source: &str) -> bool {
    let characters = source.chars().collect::<Vec<_>>();
    if characters.first() != Some(&'(') {
        return false;
    }
    let end = balanced_expansion_end(&characters, 1, '(', ')');
    end.next == characters.len() && end.content_end + 1 == characters.len()
}

// Ordinary segments were charged by scan_source. Arithmetic source recursively
// visited without scan_source must consume that same budget exactly once.
fn arithmetic_substitutions(
    source: &str,
    depth: usize,
    remaining: &mut usize,
    scan: &mut PolicyScan,
) -> Vec<String> {
    if source.len() > *remaining {
        scan.is_unresolved = true;
        return Vec::new();
    }
    *remaining -= source.len();
    nested_commands(source, depth, remaining, scan)
}

fn nested_commands(
    segment: &str,
    depth: usize,
    remaining: &mut usize,
    scan: &mut PolicyScan,
) -> Vec<String> {
    if depth > MAX_POLICY_DEPTH {
        scan.is_unresolved = true;
        return Vec::new();
    }
    let characters = segment.chars().collect::<Vec<_>>();
    let mut commands = Vec::new();
    let mut quote = None;
    let mut escaped = false;
    let mut index = 0;
    while index < characters.len() {
        let character = characters[index];
        if advance_shell_quote(&mut quote, &mut escaped, character) {
            // Quoted delimiters and escaped characters do not change regions.
        } else if quote != Some('\'') && character == '$' && characters.get(index + 1) == Some(&'(')
        {
            let end = balanced_expansion_end(&characters, index + 2, '(', ')');
            if end.content_end > index + 2 {
                let source: String = characters[index + 2..end.content_end].iter().collect();
                if is_arithmetic_expression(&source) {
                    commands.extend(arithmetic_substitutions(
                        &source,
                        depth + 1,
                        remaining,
                        scan,
                    ));
                } else {
                    commands.push(source);
                }
            }
            index = end.next.saturating_sub(1);
        } else if quote != Some('\'') && character == '`' {
            let start = index + 1;
            index += 1;
            while index < characters.len() && characters[index] != '`' {
                index += 1;
            }
            if index < characters.len() {
                commands.push(characters[start..index].iter().collect());
            }
        }
        index += 1;
    }
    commands
}

fn process_substitution_commands(segment: &str) -> Vec<String> {
    let characters = segment.chars().collect::<Vec<_>>();
    let mut commands = Vec::new();
    let mut quote = None;
    let mut escaped = false;
    let mut index = 0;
    while index < characters.len() {
        let character = characters[index];
        if advance_shell_quote(&mut quote, &mut escaped, character) {
            // Quoted delimiters and escaped characters do not change regions.
        } else if quote.is_none()
            && matches!(character, '<' | '>')
            && characters.get(index + 1) == Some(&'(')
        {
            let end = skip_balanced_expansion(&characters, index + 2, '(', ')');
            if end > index + 2 {
                commands.push(characters[index + 2..end - 1].iter().collect());
            }
            index = end.saturating_sub(1);
        }
        index += 1;
    }
    commands
}

fn is_group_position(mut prefix: impl DoubleEndedIterator<Item = char>) -> bool {
    let Some(last) = prefix.rfind(|c| !c.is_ascii_whitespace()) else {
        return true;
    };
    if matches!(last, ';' | '|' | '&' | ')' | '(' | '{') {
        return true;
    }
    let mut reversed = String::from(last);
    for character in prefix.by_ref().rev() {
        if character.is_ascii_whitespace() {
            break;
        }
        if reversed.len() >= 128 {
            return true;
        }
        reversed.push(character);
    }
    if [
        "if", "elif", "while", "until", "time", "coproc", "then", "do", "else", "!", "for",
    ]
    .iter()
    .any(|word| reversed.chars().rev().eq(word.chars()))
    {
        return true;
    }
    let previous: String = prefix
        .by_ref()
        .rev()
        .skip_while(|c| c.is_ascii_whitespace())
        .take_while(|c| !c.is_ascii_whitespace())
        .take(9)
        .collect();
    if previous.chars().rev().eq("function".chars())
        || matches!(reversed.as_str(), "p-" | "--") && previous.chars().rev().eq("time".chars())
    {
        return true;
    }
    let third: String = prefix
        .rev()
        .skip_while(|c| c.is_ascii_whitespace())
        .take_while(|c| !c.is_ascii_whitespace())
        .take(5)
        .collect();
    reversed == "--" && previous == "p-" && third.chars().rev().eq("time".chars())
}

fn grouped_commands(
    segment: &str,
    is_case_context: bool,
    depth: usize,
    remaining: &mut usize,
    scan: &mut PolicyScan,
) -> Vec<String> {
    let tokens = shell_tokens(segment.trim());
    if matches!(
        executable_tokens(&tokens).first().map(String::as_str),
        Some("[[")
    ) {
        return Vec::new();
    }
    let characters = segment.chars().collect::<Vec<_>>();
    let mut commands = Vec::new();
    let mut quote = None;
    let mut escaped = false;
    let mut index = 0;
    while index < characters.len() {
        let character = characters[index];
        if advance_shell_quote(&mut quote, &mut escaped, character) {
            // Quoted delimiters and escaped characters do not change regions.
        } else if quote != Some('\'') && character == '$' && characters.get(index + 1) == Some(&'(')
        {
            // Command substitutions (including arithmetic) are owned by nested_commands.
            index = skip_balanced_expansion(&characters, index + 2, '(', ')').saturating_sub(1);
        } else if quote.is_none()
            && is_case_context
            && character == '('
            && characters[..index].iter().all(|c| c.is_ascii_whitespace())
        {
            // A leading parenthesized arm pattern is not an executed subshell.
            index = skip_balanced_expansion(&characters, index + 1, '(', ')').saturating_sub(1);
        } else if quote.is_none()
            && (character == '('
                || character == '{'
                    && characters
                        .get(index + 1)
                        .is_some_and(|c| c.is_ascii_whitespace() || matches!(c, '<' | '>')))
            && is_group_position(characters[..index].iter().copied())
        {
            let closing = if character == '(' { ')' } else { '}' };
            let end = balanced_expansion_end(&characters, index + 1, character, closing);
            if end.content_end > index + 1 {
                let source: String = characters[index + 1..end.content_end].iter().collect();
                if character == '(' && is_arithmetic_expression(&source) {
                    commands.extend(arithmetic_substitutions(
                        &source,
                        depth + 1,
                        remaining,
                        scan,
                    ));
                } else {
                    commands.push(source);
                }
            }
            index = end.next.saturating_sub(1);
        }
        index += 1;
    }
    commands
}

fn strip_shell_expansions(token: &str) -> String {
    let characters = token.chars().collect::<Vec<_>>();
    let mut stripped = String::with_capacity(token.len());
    let mut index = 0;
    while index < characters.len() {
        match characters[index] {
            '$' if characters.get(index + 1) == Some(&'(') => {
                index = skip_balanced_expansion(&characters, index + 2, '(', ')');
            }
            '$' if characters.get(index + 1) == Some(&'{') => {
                index = skip_balanced_expansion(&characters, index + 2, '{', '}');
            }
            '$' => {
                index += 1;
                while characters
                    .get(index)
                    .is_some_and(|character| character == &'_' || character.is_ascii_alphanumeric())
                {
                    index += 1;
                }
            }
            '`' => {
                index += 1;
                while index < characters.len() && characters[index] != '`' {
                    index += 1;
                }
                index += usize::from(index < characters.len());
            }
            character => {
                stripped.push(character);
                index += 1;
            }
        }
    }
    stripped
}

struct BalancedEnd {
    next: usize,
    content_end: usize,
}

fn skip_balanced_expansion(
    characters: &[char],
    index: usize,
    opening: char,
    closing: char,
) -> usize {
    balanced_expansion_end(characters, index, opening, closing).next
}

fn balanced_expansion_end(
    characters: &[char],
    mut index: usize,
    opening: char,
    closing: char,
) -> BalancedEnd {
    let mut depth = 1usize;
    let mut quote = None;
    let mut escaped = false;
    while index < characters.len() && depth > 0 {
        let character = characters[index];
        if advance_shell_quote(&mut quote, &mut escaped, character) {
            // Quoted delimiters and escaped characters do not change regions.
        } else if quote.is_none() {
            if character == opening {
                depth += 1;
            } else if character == closing {
                depth -= 1;
            }
        }
        index += 1;
    }
    BalancedEnd {
        next: index,
        content_end: index - usize::from(depth == 0),
    }
}

fn is_assignment(token: &str) -> bool {
    token.split_once('=').is_some_and(|(name, _)| {
        !name.is_empty()
            && name
                .bytes()
                .all(|byte| byte == b'_' || byte.is_ascii_alphanumeric())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quoted_heredoc_bodies_are_literal_but_unquoted_expansions_are_checked() {
        let literal = "cat << 'REPORT_EOF'\nCouncil's impact is $1.5-$2 million.\nLiteral $(pip install package) text.\nREPORT_EOF";
        assert_eq!(
            GuardedToolCommandPolicy.evaluate(literal),
            Ok(CommandDisposition::Execute)
        );

        let expanding = "cat <<REPORT_EOF\n$(pip install package)\nREPORT_EOF";
        assert!(matches!(
            GuardedToolCommandPolicy.evaluate(expanding),
            Ok(CommandDisposition::Synthetic(_))
        ));
    }

    #[test]
    fn mixed_quote_heredoc_delimiter_does_not_hide_following_commands() {
        let command = "cat <<'E'OF\nliteral report text\nEOF\npip install package";
        assert!(matches!(
            GuardedToolCommandPolicy.evaluate(command),
            Ok(CommandDisposition::Synthetic(_))
        ));
    }

    #[test]
    fn unsupported_quoted_heredoc_words_fail_closed() {
        for command in [
            "cat <<'E'\\\nOF\nliteral report text\nEOF\npip install package",
            "cat <<$'EOF'\nliteral report text\nEOF\npip install package",
            "cat <<$\"EOF\"\nliteral report text\nEOF\npip install package",
        ] {
            assert!(
                !matches!(
                    GuardedToolCommandPolicy.evaluate(command),
                    Ok(CommandDisposition::Execute)
                ),
                "unsupported quoted delimiter must not hide a following command: {command:?}"
            );
        }
    }

    fn assert_installer_rejected(command: &str) {
        let Ok(CommandDisposition::Synthetic(result)) = GuardedToolCommandPolicy.evaluate(command)
        else {
            panic!("{command:?} must be rejected as an installer");
        };
        assert_eq!(result.exit_code, 127);
        assert!(
            result
                .output
                .starts_with(b"recorded-agent replay blocked an installer command"),
            "{command:?}: unexpected rejection: {:?}",
            result.output
        );
    }

    fn assert_detaching_rejected(command: &str) {
        assert!(
            refuses_containment_admission(command),
            "{command:?} must be refused at sandbox admission"
        );
        let Ok(CommandDisposition::Synthetic(result)) = GuardedToolCommandPolicy.evaluate(command)
        else {
            panic!("{command:?} must be rejected as detaching");
        };
        assert_eq!(result.exit_code, 127);
        assert!(
            result
                .output
                .starts_with(b"recorded-agent replay blocked a detaching command"),
            "{command:?}: unexpected rejection: {:?}",
            result.output
        );
    }

    /// Every refused installer verb is rejected with the exit-127
    /// synthetic observation — plain, prefixed (assignment/sudo/env/
    /// command), segmented, and nested-substitution forms.
    #[test]
    fn every_installer_verb_is_rejected_in_its_common_forms() {
        for installer in [
            "pip", "pip3", "conda", "mamba", "apt", "apt-get", "yum", "dnf", "apk",
        ] {
            assert_installer_rejected(&format!("{installer} install requests"));
        }
        for command in [
            "python -m pip install requests",
            "python3 -m pip install requests",
            "sudo pip install requests",
            "sudo -E apt-get install -y curl",
            "env PIP_INDEX_URL=https://private.example pip install requests",
            "FOO=bar pip install requests",
            "command pip install requests",
            "echo ok && pip install requests",
            "echo $(pip install requests)",
        ] {
            assert_installer_rejected(command);
        }
        assert_eq!(
            GuardedToolCommandPolicy.evaluate("command -v pip"),
            Ok(CommandDisposition::Execute),
            "command -v is a query, not an installation"
        );
        // Characterization: the whole installer verb class is refused, so
        // even a read-only query form is rejected.
        assert_installer_rejected("pip --version");
    }

    /// Shell payloads and groups must receive the installer-class observation.
    #[test]
    fn shell_payload_installer_forms_are_rejected() {
        let not_installer_refusals: Vec<&str> = [
            "bash -c 'pip install requests'",
            "sh -c 'apt-get install -y curl'",
            "zsh -c 'pip3 install requests'",
            "bash --command 'pip install requests'",
            "( pip install requests )",
            "{ pip install requests; }",
        ]
        .into_iter()
        .filter(|command| {
            !matches!(
                GuardedToolCommandPolicy.evaluate(command),
                Ok(CommandDisposition::Synthetic(result))
                    if result.exit_code == 127
                        && result
                            .output
                            .starts_with(b"recorded-agent replay blocked an installer command")
            )
        })
        .collect();
        assert!(
            not_installer_refusals.is_empty(),
            "shell-payload/grouped installer forms must get the exit-127 installer refusal: {not_installer_refusals:?}"
        );
    }

    #[test]
    fn related_shell_installer_forms_are_rejected() {
        for command in [
            "dash -c 'pip install requests'",
            "bash -euo pipefail -c 'pip install requests'",
            "bash -co pipefail 'pip install requests'",
            "bash +c 'pip install requests'",
            "bash +x -c 'pip install requests'",
            "bash +o posix -c 'pip install requests'",
            "bash +O extglob -c 'pip install requests'",
            "zsh --emulate sh -c 'pip install requests'",
            "echo $((pip install requests) )",
            "echo {; pip install requests",
            "ksh -lc 'pip install requests'",
            "bash -lc 'pip install requests'",
            "bash --command='pip install requests'",
            "env -- bash -c 'pip install requests'",
            "exec -- bash -c 'pip install requests'",
            "command -- bash -c 'pip install requests'",
            "env -S \"bash -c 'pip install requests'\"",
            "env --split-string=\"bash -c 'pip install requests'\"",
            "/usr/bin/env -u HOME bash -c 'pip install requests'",
            "exec -a nested bash -c 'pip install requests'",
            "bash -c '/usr/bin/pip install requests'",
            "bash -o errexit -c 'pip install requests'",
            "bash -c -- 'pip install requests'",
            "bash -c '( pip install requests )'",
            "cat <(bash -c 'pip install requests')",
            "cat <(pip install requests)",
            "( printf hello # )\n pip install requests\n)",
            "{ printf hello # }\n pip install requests; }",
            "( printf ')'; pip install requests )",
            "{ printf '}'; pip install requests; }",
            "bash \\\n-c 'pip install requests'",
            "bash -c 'pi\\\np install requests'",
            "bash -c 'if pip install requests; then :; fi'",
            "bash -c 'while pip install requests; do :; done'",
            "bash -c 'until pip install requests; do :; done'",
            "bash -c '! pip install requests'",
            "bash -c 'time pip install requests'",
            "bash -c 'time -p pip install requests'",
            "bash -c 'time -- pip install requests'",
            "bash -c 'time -p -- pip install requests'",
            "bash -c '> /dev/null pip install requests'",
            "bash -c '2>/dev/null pip install requests'",
            "bash >/dev/null -c 'pip install requests'",
            "bash 2>&1 -c 'pip install requests'",
            "bash >&/dev/null -c 'pip install requests'",
            "bash &>/dev/null -c 'pip install requests'",
            "bash >|/dev/null -c 'pip install requests'",
            "bash -c '2>&1 pip install requests'",
            "bash -c >/dev/null 'pip install requests'",
            "{>/dev/null pip install requests;}",
            "{ if pip install requests; then :; fi; }",
        ] {
            assert_installer_rejected(command);
        }
    }

    #[test]
    fn unresolved_nested_shell_payloads_are_rejected_without_content() {
        for command in [
            "PAYLOAD='pip install requests'; bash -c \"$PAYLOAD\"",
            "bash -c 'echo $PRIVATE_PAYLOAD'",
            "bash -c 'echo $(printf private-payload)'",
            "bash -c 'cat <(printf private-payload)'",
            "bash -c 'eval private-payload'",
            "bash -c 'time -- eval private-payload'",
            "bash -c 'case x in x) pip install requests;; esac'",
            "bash -c 'case x in x) printf hello;; esac'",
            "bash -c 'case x in x) eval private-payload;; esac'",
            "bash -c 'builtin eval private-payload'",
            "bash -c 'coproc pip install requests'",
            "bash -c '2>&1 eval private-payload'",
            "bash -c 'p{ip,ip3} install private-payload'",
            "bash -c 'if eval private-payload; then :; fi'",
            "bash -c '> /dev/null eval private-payload'",
            "{>/dev/null eval 'pip install requests';}",
            "{ echo $PRIVATE_PAYLOAD; }",
            "PAYLOAD='pip install requests'; { printf hello; eval \"$PAYLOAD\"; }",
            "( printf hello; echo $HOME )",
            "{ printf hello; eval 'pip install requests'; }",
            "( printf hello; eval 'pip install requests' )",
            "{ printf hello; # }\n eval 'pip install requests'; }",
            "( printf hello; # )\n eval 'pip install requests' )",
            "{ printf hello;# }\n eval 'pip install requests'; }",
            "(# )\n eval 'pip install requests'\n)",
            "{ printf \\ #hash; eval 'pip install requests'; }",
            "( printf ' '#hash; eval 'pip install requests' )",
        ] {
            let Ok(CommandDisposition::Synthetic(result)) =
                GuardedToolCommandPolicy.evaluate(command)
            else {
                panic!("nested payload must be refused: {command:?}");
            };
            assert_eq!(result.exit_code, 127);
            assert!(
                result
                    .output
                    .starts_with(b"recorded-agent replay blocked an installer command")
            );
            assert!(
                result
                    .output
                    .windows(b"unresolved".len())
                    .any(|word| word == b"unresolved")
            );
            assert!(
                !result
                    .output
                    .windows(b"private".len())
                    .any(|word| word == b"private")
            );
        }
    }

    #[test]
    fn unmatched_brace_characters_are_literal_without_expansion_syntax() {
        let source = format!("printf %s {}", "{".repeat(60_000));
        assert!(!has_unresolved_shell_source(&source));
    }

    #[test]
    fn function_body_authority_and_unclosed_regions_preserve_the_last_character() {
        for verb in ["disown", "setsid", "nohup"] {
            for command in [
                format!("sleep 1 & f(){{ {verb}; }}; f"),
                format!("f(){{ {verb}"),
            ] {
                assert!(refuses_containment_admission(&command), "{command:?}");
                let Ok(CommandDisposition::Synthetic(result)) =
                    GuardedToolCommandPolicy.evaluate(&command)
                else {
                    panic!("must refuse {command:?}");
                };
                assert_eq!(result, ToolCommandResult::detaching_rejected());
            }
        }
        assert_eq!(
            GuardedToolCommandPolicy.evaluate("f(){ echo; eval \"$X\"; }; f"),
            Ok(CommandDisposition::Synthetic(
                ToolCommandResult::unresolved_payload_rejected()
            ))
        );
    }

    #[test]
    fn groups_in_reserved_word_positions_keep_authority_checks() {
        for command in [
            "if ( pip install requests ); then :; fi",
            "if { pip install requests; }; then :; fi",
            "while ( pip install requests ); do break; done",
            "until ( pip install requests ); do :; done",
            "if false; then :; elif ( pip install requests ); then :; fi",
            "time ( pip install requests )",
            "time { pip install requests; }",
            "time -p ( pip install requests )",
            "function f { pip install requests; }; f",
            "coproc ( pip install requests )",
            "case x in x) ( pip install requests );; esac",
            "bash -c 'if ( pip install requests ); then :; fi'",
            "echo $((pip install requests) )",
            r"echo $((pip \install \requests) || (true))",
            "echo $((pip 'install' 'requests') || (true))",
            r#"echo $((pip "install" "requests");(true))"#,
            "echo $((pip${IFS}install${IFS}requests) || (true))",
            "echo $(({pip,install,requests}) || (true))",
            r"((pip \install \requests) || (true))",
            "((pip 'install' 'requests') || (true))",
            r"x=$((pip \install \requests) && (true))",
            "time -- ( pip install requests )",
            "time -p -- ( pip install requests )",
        ] {
            assert_installer_rejected(command);
        }
        for command in [
            "if ( nohup sleep 100 & ); then :; fi",
            "while ( setsid sleep 100 ); do break; done",
            "function f { disown; }; sleep 1 & f",
            "time ( nohup sleep 100 & )",
            "time -- ( nohup sleep 100 & )",
            "time -p -- { setsid sleep 100; }",
            r"echo $((nohup \sleep '100' &) || (true))",
            r"((setsid \sleep '100') || (true))",
        ] {
            assert!(refuses_containment_admission(command), "{command:?}");
            assert_eq!(
                GuardedToolCommandPolicy.evaluate(command),
                Ok(CommandDisposition::Synthetic(
                    ToolCommandResult::detaching_rejected()
                ))
            );
        }
        for command in [
            "if ( eval \"$X\" ); then :; fi",
            "function f { eval \"$X\"; }; f",
            "echo $((true) && (eval \"$X\"))",
            "time -- ( eval \"$X\" )",
        ] {
            assert_eq!(
                GuardedToolCommandPolicy.evaluate(command),
                Ok(CommandDisposition::Synthetic(
                    ToolCommandResult::unresolved_payload_rejected()
                ))
            );
        }
    }

    #[test]
    fn large_literal_heredoc_is_not_part_of_the_authority_budget() {
        let command = format!("cat <<'EOF'\n{}\nEOF\n", "literal data\n".repeat(10_000));
        assert_eq!(
            GuardedToolCommandPolicy.evaluate(&command),
            Ok(CommandDisposition::Execute)
        );
        assert!(!refuses_containment_admission(&command));
    }

    #[test]
    fn literal_nested_shells_and_ordinary_expansions_stay_executable() {
        for command in [
            "bash -c 'printf hello'",
            "bash -c '' 'pip install requests'",
            "printf '%s\\n' {foo,$HOME}",
            "echo {foo,bar}; printf hello",
            "echo $((1 + 2))",
            "echo $((2*3))",
            "echo $((pip install requests))",
            "case x in (a) echo a;; (*.txt) echo text;; esac",
            "echo $(( $x + 1 ))",
            "for i in 1 2 3; do echo $((i * 2)); done",
            "x=$((2*3)); echo $x",
            "echo $(( (1+2)*3 ))",
            "echo $(( 10 > 2 ? 1 : 0 ))",
            "total=$((total + x*2))",
            "echo $((${#arr[@]} - 1))",
            "echo $(( $(date +%s) - start ))",
            "for ((i=0; i<${#arr[@]}; i++)); do :; done",
            "x=$((1 + 2)); printf '%s' \"$x\"",
            "(( x = 1 + 2 ))",
            "for ((i=0; i<3; i++)); do echo hello; done",
            "[ -f setup.py ] && echo hello",
            "if [ -d .git ]; then echo hello; fi",
            "( [ -f x ] && echo y )",
            "git diff HEAD~1",
            "( git diff HEAD~1 )",
            "[[ ( $x == y ) ]]",
            "case $x in (*.txt) echo hello;; esac",
            "echo { $HOME }",
            "bash -c '[ -f setup.py ] && echo hello'",
            "bash -c 'git diff HEAD~1'",
            "dash -c 'printf hello'",
            "ksh -lc 'printf hello'",
            "{ printf hello; }",
            "{ printf 'hello'; }",
            "( printf 'hello'; printf world )",
            "( printf hello )",
            "bash -c \"printf '\\$HOME'\"",
            "echo $HOME",
            "echo $(printf hello)",
            "cat <(printf hello)",
            "printf 'pip install requests'",
            "command -v pip",
            "env printf -S '$HOME'",
            "bash -c 'printf hello # $HOME'",
            "( printf hello # $HOME\n)",
            "{ printf hello;# it's $HOME\n }",
            "bash -c 'printf literal#hash'",
            "bash -c 'printf literal\\#hash'",
        ] {
            assert_eq!(
                GuardedToolCommandPolicy.evaluate(command),
                Ok(CommandDisposition::Execute),
                "{command:?}"
            );
        }
    }

    #[test]
    fn deeply_nested_shells_fail_closed_without_stack_growth() {
        let command = format!("{}printf hello{}", "( ".repeat(80), " )".repeat(80));
        assert!(
            matches!(GuardedToolCommandPolicy.evaluate(&command), Ok(CommandDisposition::Synthetic(result)) if result.exit_code == 127)
        );
    }

    #[test]
    fn ordinary_nested_substitutions_charge_each_source_once() {
        for (bytes, levels) in [(45 * 1024, 2), (40 * 1024, 3)] {
            let command = format!(
                "echo {}printf %s {}{}",
                "$(echo ".repeat(levels),
                "x".repeat(bytes),
                ")".repeat(levels)
            );
            assert_eq!(
                GuardedToolCommandPolicy.evaluate(&command),
                Ok(CommandDisposition::Execute)
            );
            assert!(!refuses_containment_admission(&command));
        }
    }

    #[test]
    fn arithmetic_substitution_traversal_consumes_the_shared_budget() {
        std::thread::Builder::new()
            .stack_size(2 * 1024 * 1024)
            .spawn(|| {
                for depth in [100, 12_000] {
                    let command = format!("echo {}1{}", "$((".repeat(depth), "))".repeat(depth));
                    assert!(command.len() < MAX_POLICY_BYTES);
                    assert_eq!(
                        GuardedToolCommandPolicy.evaluate(&command),
                        Ok(CommandDisposition::Synthetic(
                            ToolCommandResult::unresolved_payload_rejected()
                        ))
                    );
                    assert!(refuses_containment_admission(&command));
                }
            })
            .expect("spawn bounded-stack policy thread")
            .join()
            .expect("arithmetic traversal must not overflow the worker stack");
    }

    /// Every refused detaching verb is rejected with the exit-127
    /// synthetic observation — plain, segmented, grouped, and nested forms.
    #[test]
    fn every_detaching_verb_is_rejected_in_its_common_forms() {
        for command in [
            "setsid cargo test",
            "nohup cargo build",
            "nohup cargo build &",
            "/usr/bin/setsid --fork sleep 60",
            "/bin/setsid --fork sleep 60",
            "/usr/bin/nohup sleep 60",
            "bash -c '/usr/bin/setsid --fork sleep 60'",
            "disown",
            "disown %1",
            "echo ok; nohup cargo build &",
            "echo $(nohup cargo build)",
            "bash -c 'nohup cargo build &'",
            "( setsid cargo test )",
            "cat <(nohup printf hello)",
            "cat >(setsid printf hello)",
        ] {
            assert_detaching_rejected(command);
        }
    }

    /// Benign development commands pass to the sandbox.
    #[test]
    fn benign_commands_execute() {
        for command in [
            "cargo test -p aiperf-eval-scheduler",
            "ls -la /tmp",
            "echo hello world",
            "grep -rn reward crates/eval/runs/src",
            "git status --short",
            "python3 -c 'print(1)'",
            "cat logs/verifier/reward.json",
        ] {
            assert_eq!(
                GuardedToolCommandPolicy.evaluate(command),
                Ok(CommandDisposition::Execute),
                "{command:?} must execute"
            );
        }
    }
}
