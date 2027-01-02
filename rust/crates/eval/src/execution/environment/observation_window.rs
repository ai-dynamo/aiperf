// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The bounded observation window both dispatchers give one tool call.
//!
//! The window bounds how long an observation waits for a command to settle. It
//! never determines the command's lifetime: a command still running when the
//! window elapses is reported `Running` and stays pollable, which is the
//! reference harness's never-kill semantics.

use std::time::Duration;

use aiperf_core::model::agent::spec::SHELL_COMMAND_DEFAULT_DURATION_NS;
use aiperf_core::model::agent::tool::ToolCall;

/// The hard ceiling on one observation window.
///
/// Harbor clamps a command's wait to 60 s (pin `bf991e49`,
/// `terminus_2.py:1310` `min(parsed_cmd.duration, 60)`); this is that ceiling,
/// and it also bounds every tool that authors no duration.
pub const OBSERVATION_WINDOW: Duration = Duration::from_secs(60);

/// The observation window for one call.
///
/// `bash` authors its own: the model's `duration` in seconds, absent meaning
/// Harbor's parser default of one second (`terminus_xml_plain_parser.py:337`,
/// `terminus_json_plain_parser.py:281`). The session's `command_timeout_ns`
/// stays a ceiling, so a value may shorten the wait but never outlast the
/// session's bound, and [`OBSERVATION_WINDOW`] bounds both. The ceiling applies
/// to the default too: a session below one second shortens an unauthored call
/// below Harbor's default. Harbor has no session-level bound, so that extra
/// term is a divergence whenever `command_timeout_ns < min(authored_or_1s, 60 s)`;
/// it is reachable only by an explicit non-default setting and can only shorten
/// the window, never lengthen it.
///
/// Every other tool keeps the session window. Harbor has two re-observation
/// forms and only one is waitless: an EMPTY command list authors no duration
/// and waits not at all (`terminus_2.py:1337-1353` loops zero iterations;
/// `tmux_session.py:841-866` captures the pane without sleeping), while its
/// documented wait-again idiom is a duration-bearing EMPTY KEYSTROKE command
/// (`<keystrokes duration="10.0"></keystrokes>`, `templates/terminus-xml-plain.txt:28`)
/// that `_send_non_blocking_keys` sleeps out (`tmux_session.py:765-777`). The
/// native poll is that second form with a fixed, non-model-authored window;
/// the native `bash` schema (`minLength: 1`) cannot express the first. So there
/// is no authored value for `bash_poll` to mirror, and the editor is not a
/// command.
pub fn command_observation_window(
    call: &ToolCall,
    session_ceiling_ns: Option<u64>,
    bash: Option<&BashArgs>,
) -> Duration {
    let ceiling = session_ceiling_ns
        .map(Duration::from_nanos)
        .unwrap_or(OBSERVATION_WINDOW)
        .min(OBSERVATION_WINDOW);
    if call.name != "bash" {
        return ceiling;
    }
    let authored = bash
        .and_then(|bash| bash.duration_ns)
        .unwrap_or(SHELL_COMMAND_DEFAULT_DURATION_NS);
    Duration::from_nanos(authored).min(ceiling)
}

/// The `bash` tool's arguments, parsed once per dispatch.
///
/// The window policy needs `duration` and the staging path needs `command`, and
/// both decode the same JSON object. Parsing it once here keeps one reading of
/// the model's arguments instead of two independent ones that could disagree.
pub struct BashArgs {
    /// The command text handed to the staged payload.
    pub command: String,
    /// The authored observation window in nanoseconds, or `None` when the call
    /// authors none or authors an unusable value.
    pub duration_ns: Option<u64>,
}

/// Parse a `bash` call's arguments, or `None` when they are not a usable
/// `bash` argument object.
pub fn parse_bash_args(args: &[u8]) -> Option<BashArgs> {
    let value: serde_json::Value = serde_json::from_slice(args).ok()?;
    let command = value.get("command")?.as_str()?;
    if command.is_empty() || command.contains('\0') {
        return None;
    }
    Some(BashArgs {
        command: command.to_owned(),
        duration_ns: parse_bash_duration(&value),
    })
}

/// The authored `duration` in nanoseconds, or `None` when the call authors none.
///
/// A non-numeric, negative or non-finite value is treated as absent. The runner
/// has already compiled the preset schema into a validator and refuses such a
/// value as a format error before dispatch, so this is the defensive path for
/// callers that reach the dispatcher without that validation; there, falling
/// back to the default is the safe reading. Harbor is more permissive — it
/// warns and defaults only for a non-numeric value
/// (`terminus_xml_plain_parser.py:348`) and accepts a negative as "no wait"
/// (`tmux_session.py:774-777`) — but the stricter native contract is deliberate.
/// An out-of-range value saturates, and the caller's ceiling clamps it.
fn parse_bash_duration(value: &serde_json::Value) -> Option<u64> {
    let seconds = value.get("duration")?.as_f64()?;
    if !seconds.is_finite() || seconds < 0.0 {
        return None;
    }
    Some((seconds * 1e9).min(u64::MAX as f64) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;

    fn call(name: &str, args: &str) -> ToolCall {
        ToolCall {
            call_id: aiperf_core::model::exchange::wire::ToolCallId::new("window-call").unwrap(),
            name: name.to_owned(),
            args: Bytes::copy_from_slice(args.as_bytes()),
        }
    }

    fn bash(args: &str) -> ToolCall {
        call("bash", args)
    }

    /// The window for a call, parsing its arguments the way a dispatcher does.
    fn window(call: &ToolCall, ceiling: Option<u64>) -> Duration {
        let bash = parse_bash_args(&call.args);
        command_observation_window(call, ceiling, bash.as_ref())
    }

    const SIXTY: Duration = Duration::from_secs(60);

    #[test]
    fn an_absent_duration_takes_harbors_one_second_default() {
        // Harbor's parser default (terminus_xml_plain_parser.py:337): a command
        // that authors no duration waits one second, not the session's 60.
        assert_eq!(
            window(&bash(r#"{"command":"ls"}"#), Some(60_000_000_000)),
            Duration::from_secs(1)
        );
    }

    #[test]
    fn an_authored_duration_sets_the_window() {
        assert_eq!(
            window(
                &bash(r#"{"command":"ls","duration":30}"#),
                Some(60_000_000_000)
            ),
            Duration::from_secs(30)
        );
        // A fractional value keeps its precision.
        assert_eq!(
            window(
                &bash(r#"{"command":"ls","duration":2.5}"#),
                Some(60_000_000_000)
            ),
            Duration::from_millis(2_500)
        );
    }

    #[test]
    fn an_authored_duration_is_clamped_to_harbors_sixty_seconds() {
        // Harbor bf991e49 terminus_2.py:1310 `min(parsed_cmd.duration, 60)`.
        assert_eq!(
            window(
                &bash(r#"{"command":"ls","duration":600}"#),
                Some(600_000_000_000)
            ),
            SIXTY
        );
    }

    #[test]
    fn a_zero_duration_is_allowed() {
        // Harbor clamps rather than refuses, and `min(0, 60)` is zero: the
        // observation returns immediately and the command stays pollable.
        assert_eq!(
            window(
                &bash(r#"{"command":"ls","duration":0}"#),
                Some(60_000_000_000)
            ),
            Duration::ZERO
        );
    }

    #[test]
    fn the_session_limit_bounds_an_authored_duration() {
        assert_eq!(
            window(
                &bash(r#"{"command":"ls","duration":30}"#),
                Some(2_000_000_000)
            ),
            Duration::from_secs(2)
        );
    }

    #[test]
    fn the_session_limit_bounds_the_default_too() {
        assert_eq!(
            window(&bash(r#"{"command":"ls"}"#), Some(500_000_000)),
            Duration::from_millis(500)
        );
    }

    #[test]
    fn an_absent_session_limit_takes_the_ceiling() {
        // The session limit is a bound, not the default: `bash` still takes
        // Harbor's one second when the caller authors no limit.
        assert_eq!(
            window(&bash(r#"{"command":"ls"}"#), None),
            Duration::from_secs(1)
        );
        assert_eq!(
            window(&bash(r#"{"command":"ls","duration":600}"#), None),
            SIXTY
        );
    }

    #[test]
    fn a_poll_keeps_the_session_window_and_ignores_a_duration() {
        // Harbor's re-observation authors no duration and waits not at all
        // (terminus_2.py:1337-1353, tmux_session.py:841-866), so there is
        // nothing to mirror.
        assert_eq!(
            window(&call("bash_poll", "{}"), Some(60_000_000_000)),
            SIXTY
        );
        assert_eq!(
            window(
                &call("bash_poll", r#"{"duration":5}"#),
                Some(60_000_000_000)
            ),
            SIXTY
        );
    }

    #[test]
    fn the_editor_keeps_the_session_window() {
        assert_eq!(
            window(
                &call("str_replace_editor", r#"{"command":"view","path":"/a"}"#),
                Some(60_000_000_000)
            ),
            SIXTY
        );
        assert_eq!(
            window(
                &call("str_replace_editor", r#"{"command":"view","path":"/a"}"#),
                Some(3_000_000_000)
            ),
            Duration::from_secs(3)
        );
    }

    #[test]
    fn a_malformed_duration_falls_back_to_the_default() {
        // The runner has already validated the arguments against the preset
        // schema; this is a defensive re-check, and Harbor's parser likewise
        // falls back rather than failing the command.
        for args in [
            r#"{"command":"ls","duration":"30"}"#,
            r#"{"command":"ls","duration":-5}"#,
            r#"{"command":"ls","duration":null}"#,
        ] {
            assert_eq!(
                window(&bash(args), Some(60_000_000_000)),
                Duration::from_secs(1),
                "{args}"
            );
        }
    }
}
