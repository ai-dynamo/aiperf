// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The provider-neutral shell/editor tool command contract shared by every
//! sandbox dispatcher: the staged-payload bootstraps for `bash` and
//! `str_replace_editor`, the fixed public command environment, the terminal
//! launcher's window arithmetic, the bounded head-and-tail observation merge,
//! and the label and poll aggregate both dispatchers render.
//!
//! Nothing here touches a container runtime. The Docker dispatcher in
//! `aiperf-eval-docker` and the task-runtime [`crate::execution::environment::task_dispatcher`] both
//! consume it, so the agent's observable tool surface stays one definition.

use std::time::Duration;

use aiperf_core::model::agent::tool::{ToolOutcome, ToolTermination};
use bytes::Bytes;

use crate::execution::environment::observation_window::{BashArgs, parse_bash_args};

/// The fixed public environment every sandbox command runs with. These win
/// over task-authored bindings: pagers and progress bars must never turn a
/// bounded observation into an interactive or animated stream.
pub const FIXED_COMMAND_ENVIRONMENT: [(&str, &str); 4] = [
    ("PAGER", "cat"),
    ("MANPAGER", "cat"),
    ("PIP_PROGRESS_BAR", "off"),
    ("TQDM_DISABLE", "1"),
];

/// Internal, non-catalogued terminal-only launcher. External agent walls are
/// a distinct product contract from native model-command observation waits.
/// The native preset catalog never exposes this tool to model output.
pub const TERMINAL_BASH_TOOL: &str = "bash_terminal";

/// The reserve between a terminal command's own deadline and the trial's
/// wall/budget stop. Only the terminal launcher carries it:
/// native continuing commands are never capped, but an external agent and
/// the oracle need a bounded terminal answer the freeze can verify, and an
/// exec the wall stop interrupts is cancelled — the cancellation cleanup
/// removes the container and loses the trial's work. The staged-payload
/// copy runs before the exec starts, and the exec's own deadline counts
/// from exec start, so the terminal arm debits the elapsed staging time
/// from the requested window: the reserve then covers only scheduling slack
/// plus the provider's bounded proven termination
/// (`TERMINAL_DOCKER_CLEANUP_NS`, 10 s, and the authority's 2 s proof),
/// independent of copy cost, so the proof completes — exit 124, the
/// container kept — before the stop can interrupt the exec.
pub(crate) const COMMAND_TERMINATION_RESERVE: Duration = Duration::from_secs(15);

/// With less terminal-command time than this after the reserve, the command
/// does not start: the caller waits out the wall and the trial records its
/// wall limit with the container intact.
pub const MIN_COMMAND_WINDOW: Duration = Duration::from_secs(1);

/// The terminal launcher's command window for a caller-computed wall or
/// budget: `COMMAND_TERMINATION_RESERVE` off the top, or `None` when too
/// little remains to run the command and prove its termination.
pub fn terminal_command_window(budget: Duration) -> Option<Duration> {
    budget
        .checked_sub(COMMAND_TERMINATION_RESERVE)
        .filter(|window| *window >= MIN_COMMAND_WINDOW)
}

/// The in-container path every call's payload is staged at before its
/// bootstrap runs. Native sandbox commands append their generation to isolate
/// concurrent and detached copies; container teardown owns those
/// per-generation files.
pub const STAGED_PAYLOAD_PATH: &str = "/tmp/aiperf-staged-payload";

/// The `str_replace_editor` tool (the `aiperf-shell-editor-v1` preset): a fixed
/// Python program run through the same per-call command authority as
/// `bash`. The program text holds no single quote, so it is one
/// single-quoted shell word; the model's arguments travel by staged file
/// handoff and are read from the path in `sys.argv[1]`, so no argument byte
/// is ever shell-interpreted.
const EDITOR_PROGRAM: &str = r#"import json, os, sys
def fail(message):
    print("Error: " + message)
    sys.exit(1)
try:
    args = json.load(open(sys.argv[1], encoding="utf-8"))
    command, path = args["command"], args["path"]
    if not os.path.isabs(path):
        fail("the path must be absolute.")
    if command == "view":
        if os.path.isdir(path):
            for root, dirs, files in os.walk(path):
                dirs[:] = sorted(d for d in dirs if not d.startswith("."))
                if root[len(path):].count(os.sep) >= 2:
                    dirs[:] = []
                for name in sorted(files):
                    print(os.path.join(root, name))
            sys.exit(0)
        lines = open(path, encoding="utf-8", errors="replace").read().split("\n")
        start, end = 1, len(lines)
        span = args.get("view_range")
        if span:
            start = max(1, span[0])
            end = len(lines) if span[1] == -1 else min(len(lines), span[1])
        for number in range(start, end + 1):
            print("%6d\t%s" % (number, lines[number - 1]))
    elif command == "create":
        if os.path.exists(path):
            fail(path + " already exists; use str_replace to edit it.")
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        open(path, "w", encoding="utf-8").write(args.get("file_text", ""))
        print("Created " + path)
    elif command == "str_replace":
        text = open(path, encoding="utf-8").read()
        old, new = args.get("old_str", ""), args.get("new_str", "")
        count = text.count(old) if old else 0
        if count != 1:
            fail("old_str must occur exactly once in %s; it occurs %d times." % (path, count))
        open(path, "w", encoding="utf-8").write(text.replace(old, new, 1))
        print("Replaced one occurrence in " + path)
    elif command == "insert":
        lines = open(path, encoding="utf-8").read().split("\n")
        line = args.get("insert_line")
        if line is None or line < 0 or line > len(lines):
            fail("insert_line is out of range.")
        lines[line:line] = args.get("new_str", "").split("\n")
        open(path, "w", encoding="utf-8").write("\n".join(lines))
        print("Inserted after line %d of %s" % (line, path))
    else:
        fail("unknown command.")
except SystemExit:
    raise
except Exception as error:
    fail(str(error))
"#;

// SWE task verifiers source this image-authored activation entrypoint before
// running Python/tests. Apply the same contract in each fresh agent shell, not
// a persistent session. Images without that environment retain their defaults.
// An existing environment that fails activation must not silently run elsewhere.
pub const TASK_TESTBED_ACTIVATION: &str = "if [ -f /opt/miniconda3/etc/profile.d/conda.sh ] && [ -d /opt/miniconda3/envs/testbed ]; then . /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed || exit $?; fi";

/// The shell command one tool call runs after its payload is staged by file
/// handoff, and the exact payload bytes to stage: `bash`'s command text
/// sourced from the staged file, or the editor program reading its staged
/// JSON arguments (Harbor bf991e49 has no keystroke ceiling and
/// pastes through tmux buffers; neither a schema bound nor an argv bound caps a
/// legitimate command).
pub fn staged_tool_command(tool: &str, args: &[u8]) -> Option<(String, Bytes)> {
    let bash = parse_bash_args(args);
    staged_tool_command_at(tool, args, STAGED_PAYLOAD_PATH, bash.as_ref())
}

/// Builds the bootstrap for a harness-generated staging path, never an
/// authored shell word. The payload itself remains entirely out of argv.
///
/// The caller may pass the `bash` arguments it already parsed for the
/// observation window; a caller without them (the terminal launcher, tests)
/// parses here.
pub fn staged_tool_command_at(
    tool: &str,
    args: &[u8],
    path: &str,
    bash: Option<&BashArgs>,
) -> Option<(String, Bytes)> {
    match tool {
        "bash" | TERMINAL_BASH_TOOL => {
            let command = match bash {
                Some(bash) => bash.command.clone(),
                None => parse_bash_args(args)?.command,
            };
            Some((
                format!("{TASK_TESTBED_ACTIVATION}; . {path}"),
                Bytes::from(command),
            ))
        }
        "str_replace_editor" => {
            // The runner validated the arguments against the preset schema;
            // re-check only that they are a JSON object.
            let value: serde_json::Value = serde_json::from_slice(args).ok()?;
            value.as_object()?;
            Some((
                format!("python3 -c '{EDITOR_PROGRAM}' {path}"),
                Bytes::copy_from_slice(args),
            ))
        }
        _ => None,
    }
}

/// One command generation's model-visible label line.
pub fn label_line(id: u64, termination: &ToolTermination) -> String {
    match termination {
        ToolTermination::Exited { code } => format!("[command {id}] exit {code}\n"),
        ToolTermination::Running { .. } => format!("[command {id}] running\n"),
        ToolTermination::TimedOut { .. } => format!("[command {id}] timed out\n"),
        ToolTermination::Interrupted => format!("[command {id}] interrupted\n"),
        ToolTermination::Denied { .. } => format!("[command {id}] denied\n"),
        ToolTermination::SandboxLost => format!("[command {id}] sandbox lost\n"),
        ToolTermination::ConfirmationAnswered => format!("[command {id}] confirmed\n"),
    }
}

/// The aggregate termination a poll reports for its blocks, by precedence.
///
/// A lost sandbox wins: it is a session terminal the runner acts on, and
/// folding it into an exit code would hide it. Then a still-running block, then
/// a timed-out one, then an interruption, and only then the first non-zero exit
/// — so a sibling's failure is never lost behind another block's success.
///
/// Both dispatchers report the same aggregate for the same blocks; only the
/// task route's dropped-result accounting differs, and that is its own.
pub fn polled_termination(observed: &[ToolOutcome], after_ns: u64) -> ToolTermination {
    let any = |predicate: fn(&ToolTermination) -> bool| {
        observed
            .iter()
            .any(|outcome| predicate(&outcome.termination))
    };
    if any(|t| matches!(t, ToolTermination::SandboxLost)) {
        ToolTermination::SandboxLost
    } else if any(|t| matches!(t, ToolTermination::Running { .. })) {
        ToolTermination::Running { after_ns }
    } else if any(|t| matches!(t, ToolTermination::TimedOut { .. })) {
        ToolTermination::TimedOut { after_ns }
    } else if any(|t| matches!(t, ToolTermination::Interrupted)) {
        ToolTermination::Interrupted
    } else {
        let code = observed
            .iter()
            .find_map(|outcome| match outcome.termination {
                ToolTermination::Exited { code } if code != 0 => Some(code),
                _ => None,
            })
            .unwrap_or(0);
        ToolTermination::Exited { code }
    }
}

/// A poll's model-visible body: the head summary, then every block.
///
/// Each block already names its own generation when the session allows more
/// than one live command; they are separated so two blocks can never run
/// together on one line. The summary repeats every block's own label at the
/// HEAD, before any block, because the renderer truncates a large observation
/// to its first and last 5 KB — which can drop a block's label entirely and
/// leave the model attributing one command's exit code to another.
///
/// Returns the body and the raw output bytes the blocks contributed, which
/// never counts the summary's own separators.
pub fn polled_body(observed: &[ToolOutcome]) -> (Vec<u8>, u64) {
    let separated = observed.len() > 1;
    let mut output = Vec::new();
    let mut raw_output_bytes = 0u64;
    if separated {
        output.extend_from_slice(b"[commands]");
        for outcome in observed {
            let first = outcome
                .output
                .split(|byte| *byte == b'\n')
                .next()
                .unwrap_or_default();
            // The block's own label without its `[command ` opening, so the
            // summary reads as one line and does not double the number of
            // `[command ` occurrences a reader or a test counts.
            let text = String::from_utf8_lossy(first);
            let text = text
                .strip_prefix("[command ")
                .unwrap_or(&text)
                .replacen("] ", ": ", 1);
            output.push(b' ');
            output.extend_from_slice(text.as_bytes());
        }
        output.push(b'\n');
    }
    for outcome in observed {
        output.extend_from_slice(&outcome.output);
        if separated && !output.ends_with(b"\n") {
            output.push(b'\n');
        }
        raw_output_bytes = raw_output_bytes.saturating_add(outcome.raw_output_bytes);
    }
    (output, raw_output_bytes)
}

/// Merges the bounded streams (stdout, then stderr) and bounds the merge to
/// `max` bytes as a head and a tail, respecting UTF-8 boundaries. Returns the
/// retained bytes, pre-truncation size, and exact post-UTF-8 head/tail join
/// when bytes were omitted. The head and tail are built
/// directly from the source slices — the concatenation is never materialized
/// when truncating; the stream join is treated as a hard byte boundary (the
/// streams are independent captures, so a trailing partial code point in one
/// is never completed by the other).
pub fn merge_streams_bounded(
    stdout: &[u8],
    stderr: &[u8],
    max: usize,
) -> (Vec<u8>, u64, Option<usize>) {
    let raw = (stdout.len() + stderr.len()) as u64;
    if stdout.len() + stderr.len() <= max {
        let mut merged = Vec::with_capacity(stdout.len() + stderr.len());
        merged.extend_from_slice(stdout);
        merged.extend_from_slice(stderr);
        return (merged, raw, None);
    }
    let head = max / 2;
    let tail = max - head;
    let mut bounded = Vec::with_capacity(max);
    if head <= stdout.len() {
        bounded.extend_from_slice(utf8_head(stdout, head));
    } else {
        bounded.extend_from_slice(stdout);
        bounded.extend_from_slice(utf8_head(stderr, head - stdout.len()));
    }
    let cut = bounded.len();
    if tail <= stderr.len() {
        bounded.extend_from_slice(utf8_tail(stderr, tail));
    } else {
        bounded.extend_from_slice(utf8_tail(stdout, tail - stderr.len()));
        bounded.extend_from_slice(stderr);
    }
    (bounded, raw, Some(cut))
}

/// `str::is_char_boundary` for byte slices: an index is a boundary when it is
/// an end of the input or does not point at a UTF-8 continuation byte.
const fn is_utf8_boundary(bytes: &[u8], index: usize) -> bool {
    index == 0 || index >= bytes.len() || (bytes[index] & 0b1100_0000) != 0b1000_0000
}

fn utf8_head(bytes: &[u8], max: usize) -> &[u8] {
    let mut end = max.min(bytes.len());
    while !is_utf8_boundary(bytes, end) {
        end -= 1;
    }
    &bytes[..end]
}

fn utf8_tail(bytes: &[u8], max: usize) -> &[u8] {
    let mut start = bytes.len().saturating_sub(max);
    while !is_utf8_boundary(bytes, start) {
        start += 1;
    }
    &bytes[start..]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observation_bound_keeps_head_and_tail_on_utf8_boundaries() {
        let (merged, raw, _) = merge_streams_bounded(b"stdout-", b"stderr", 100);
        assert_eq!(merged, b"stdout-stderr");
        assert_eq!(raw, 13);

        let head_bytes = vec![b'a'; 6000];
        let tail_bytes = vec![b'b'; 6000];
        let (bounded, raw, _) = merge_streams_bounded(&head_bytes, &tail_bytes, 10_000);
        assert_eq!(raw, 12_000);
        assert_eq!(bounded.len(), 10_000);
        assert!(bounded.iter().take(5000).all(|byte| *byte == b'a'));
        assert!(bounded.iter().skip(5000).all(|byte| *byte == b'b'));

        // A multi-byte code point straddling the cut is excluded, not split:
        // exact retained bytes, not just a length bound.
        let mut bytes = vec![b'x'; 49];
        bytes.extend("€".as_bytes());
        bytes.extend_from_slice(&[b'y'; 148]);
        let (bounded, raw, _) = merge_streams_bounded(&bytes, &[], 100);
        assert_eq!(raw, 200);
        let mut expected = vec![b'x'; 49];
        expected.extend_from_slice(&[b'y'; 50]);
        assert_eq!(
            bounded, expected,
            "head drops the split €, tail keeps 50 y's"
        );
        assert!(std::str::from_utf8(&bounded).is_ok());
    }

    #[test]
    fn observation_bound_builds_head_and_tail_directly_from_the_sources() {
        // The head runs past the end of stdout into stderr.
        let (bounded, raw, _) = merge_streams_bounded(&[b'a'; 4000], &[b'b'; 8000], 10_000);
        assert_eq!(raw, 12_000);
        assert_eq!(bounded.len(), 10_000);
        assert!(bounded[..4000].iter().all(|byte| *byte == b'a'));
        assert!(bounded[4000..].iter().all(|byte| *byte == b'b'));

        // The stream join is a hard boundary: a partial code point at the end
        // of stdout is kept as raw bytes when the head cut runs past it, and
        // stderr's first byte is a boundary regardless of its value.
        let mut stdout = b"prefix-".to_vec();
        stdout.extend_from_slice(&"€".as_bytes()[..2]);
        let mut stderr = vec![0xAC];
        stderr.extend_from_slice(&[b'z'; 100]);
        let (bounded, raw, _) = merge_streams_bounded(&stdout, &stderr, 20);
        assert_eq!(raw, 110);
        let mut expected = stdout.clone();
        expected.extend_from_slice(&[0xAC]);
        expected.extend_from_slice(&[b'z'; 10]);
        assert_eq!(
            bounded, expected,
            "head 10 bytes + tail 10 bytes: {bounded:?}"
        );
    }

    #[test]
    fn the_editor_and_bash_run_fixed_bootstraps_over_a_staged_payload_file() {
        let args = br#"{"command":"str_replace","path":"/testbed/a.py","old_str":"x'; rm -rf /","new_str":"y"}"#;
        let (command, payload) =
            staged_tool_command("str_replace_editor", args).expect("an editor command");
        assert_eq!(
            command,
            format!("python3 -c '{EDITOR_PROGRAM}' {STAGED_PAYLOAD_PATH}")
        );
        assert_eq!(
            EDITOR_PROGRAM.matches('\'').count(),
            0,
            "the program must stay one single-quoted shell word"
        );
        assert_eq!(
            payload.as_ref(),
            args,
            "the staged payload is the verbatim argument bytes"
        );
        assert!(
            !command.contains("rm -rf"),
            "no argument byte reaches the shell"
        );
        assert!(staged_tool_command("str_replace_editor", b"[1]").is_none());
        // An arbitrarily large edit stages whole (Harbor has no
        // keystroke ceiling, and argv never carries it).
        let large = format!(
            r#"{{"command":"create","path":"/testbed/b","file_text":"{}"}}"#,
            "x".repeat(256 * 1024)
        );
        let (large_command, large_payload) =
            staged_tool_command("str_replace_editor", large.as_bytes())
                .expect("a large edit stages whole");
        assert_eq!(large_command, command);
        assert_eq!(large_payload.as_ref(), large.as_bytes());

        let (bash_command, bash_payload) =
            staged_tool_command("bash", br#"{"command":"ls"}"#).expect("a bash command");
        assert_eq!(
            bash_command,
            format!("{TASK_TESTBED_ACTIVATION}; . {STAGED_PAYLOAD_PATH}")
        );
        assert_eq!(bash_payload.as_ref(), b"ls");
        // Command size is not a limiting factor: an 80 KiB command stages
        // whole, and the payload carries the exact bytes.
        let long = "c".repeat(80 * 1024);
        let long_call = format!(r#"{{"command":"{long}"}}"#);
        let (_, long_payload) =
            staged_tool_command("bash", long_call.as_bytes()).expect("a long command stages");
        assert_eq!(long_payload.as_ref(), long.as_bytes());
        assert!(staged_tool_command("submit", b"{}").is_none());
    }

    #[test]
    fn task_testbed_activation_preserves_defaults_without_environment() {
        let root = tempfile::tempdir().expect("temporary image root");
        let activation = TASK_TESTBED_ACTIVATION.replace(
            "/opt/miniconda3",
            root.path().to_str().expect("UTF-8 temporary path"),
        );
        let output = std::process::Command::new("/bin/sh")
            .args(["-c", &format!("{activation}; printf '%s' \"$PATH\"")])
            .env("PATH", "/image/authored/venv/bin:/usr/bin:/bin")
            .output()
            .expect("fresh shell");
        assert!(output.status.success());
        assert_eq!(output.stdout, b"/image/authored/venv/bin:/usr/bin:/bin");
    }

    #[test]
    fn task_testbed_activation_uses_authored_entrypoint_and_fails_closed() {
        let root = tempfile::tempdir().expect("temporary image root");
        std::fs::create_dir_all(root.path().join("etc/profile.d")).expect("activation directory");
        std::fs::create_dir_all(root.path().join("envs/testbed")).expect("task environment");
        let activation = TASK_TESTBED_ACTIVATION.replace(
            "/opt/miniconda3",
            root.path().to_str().expect("UTF-8 temporary path"),
        );
        std::fs::write(
            root.path().join("etc/profile.d/conda.sh"),
            "conda() { [ \"$1\" = activate ] && [ \"$2\" = testbed ] || return 19; export PATH=/image/testbed/bin:$PATH; }\n",
        )
        .expect("authored activation");
        let output = std::process::Command::new("/bin/sh")
            .args(["-c", &format!("{activation}; printf '%s' \"$PATH\"")])
            .env("PATH", "/usr/bin:/bin")
            .output()
            .expect("fresh shell");
        assert!(output.status.success());
        assert_eq!(output.stdout, b"/image/testbed/bin:/usr/bin:/bin");
        std::fs::write(root.path().join("etc/profile.d/conda.sh"), "return 17\n")
            .expect("broken activation");
        let output = std::process::Command::new("/bin/sh")
            .args(["-c", &format!("{activation}; printf should-not-run")])
            .output()
            .expect("fresh shell");
        assert_eq!(output.status.code(), Some(17));
        assert!(output.stdout.is_empty());
    }
}
