// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded UTF-8 tool observations; raw payloads remain separate trajectory blobs.

use aiperf_core::model::agent::spec::ObservationFormat;
use aiperf_core::model::agent::spec::ObservationSpec;
use aiperf_core::model::agent::tool::ToolOutcome;
use aiperf_core::model::agent::tool::ToolTermination;
use aiperf_core::model::exchange::wire::ChatMessage;
use aiperf_core::model::exchange::wire::ChatRole;

/// The fixed warning the tagged layout prints above a truncated output.
const TAGGED_TRUNCATION_WARNING: &str = "<warning>\nThe output was too long and has been truncated; only its head and tail are shown. \
Narrow the command (for example with head, tail, grep or sed -n) to see the part you need.\n</warning>\n";

/// Renders one result using the program's head/tail policy.
#[derive(Debug, Clone, Copy)]
pub struct ObservationRenderer(pub ObservationSpec);
/// Whole seconds for waits of a second or more, milliseconds below — a
/// floored "0 s" would tell the model no time passed on a sub-second window.
fn render_wait(after_ns: u64) -> String {
    if after_ns >= 1_000_000_000 {
        format!("{} s", after_ns / 1_000_000_000)
    } else {
        format!("{} ms", after_ns / 1_000_000)
    }
}

impl ObservationRenderer {
    /// Render the outcome in the program's observation layout.
    pub fn render(&self, outcome: &ToolOutcome) -> ChatMessage {
        self.render_with_cuts(outcome).0
    }

    /// Render the outcome, reporting the content's actual retained-byte cut
    /// positions (retained-head end and retained-tail start) when truncation
    /// elided a middle. An untruncated render reports no cuts: a fragment
    /// check belongs at an observed boundary, never a global needle.
    pub fn render_with_cuts(&self, outcome: &ToolOutcome) -> (ChatMessage, Vec<usize>) {
        let (content, cuts) = match self.0.format {
            ObservationFormat::Plain => self.render_plain(outcome),
            ObservationFormat::Tagged => self.render_tagged(outcome),
        };
        (
            ChatMessage {
                role: ChatRole::Tool,
                content: Some(content),
                tool_calls: vec![],
                tool_call_id: Some(outcome.call_id.clone()),
                reasoning: None,
            },
            cuts,
        )
    }

    /// Whole successful text or a bounded, labelled failure/truncation.
    fn render_plain(&self, outcome: &ToolOutcome) -> (String, Vec<usize>) {
        let text = String::from_utf8_lossy(&outcome.output);
        let text = match outcome.termination {
            // A confirmation-answered submit reads as its confirmation text,
            // exactly the clean-exit observation shape the oracle's
            // confirmation message takes; the honest "answered, not settled"
            // distinction lives on the trajectory record's termination.
            ToolTermination::Exited { code: 0 } | ToolTermination::ConfirmationAnswered => {
                text.into_owned()
            }
            other => format!("[{other:?}]\n{text}"),
        };
        let cap = usize::try_from(self.0.max_bytes).unwrap_or(usize::MAX);
        if text.len() <= cap {
            (text, Vec::new())
        } else {
            let marker = "\n[truncated]\n";
            if cap < marker.len() {
                let content = prefix(&text, cap).to_owned();
                let head_end = content.len();
                (content, vec![head_end])
            } else {
                let budget = cap - marker.len();
                let head = (self.0.head_bytes as usize).min(budget);
                let tail = (self.0.tail_bytes as usize).min(budget - head);
                let head = prefix(&text, head);
                let tail = suffix(&text, tail);
                let cuts = vec![head.len(), head.len() + marker.len()];
                (format!("{head}{marker}{tail}"), cuts)
            }
        }
    }

    /// The SWE layout: `<returncode>`, an `<exception>` for a timeout or a
    /// non-exit termination, then `<output>` within `max_bytes`, otherwise a
    /// warning plus `<output_head>`, `<elided_bytes>` and `<output_tail>`.
    ///
    /// The elided count is measured against the pre-truncation size the
    /// dispatcher reports (`raw_output_bytes`), so an output the dispatcher
    /// already bounded still states how much the model did not see.
    fn render_tagged(&self, outcome: &ToolOutcome) -> (String, Vec<usize>) {
        let mut rendered = String::new();
        match outcome.termination {
            ToolTermination::Exited { code } => {
                rendered.push_str(&format!("<returncode>{code}</returncode>\n"));
            }
            // The submit confirmation answer is presented as the call's
            // clean-exit observation in the model-facing dialect (oracle
            // parity); the honest "answered, not settled" distinction lives
            // on the trajectory record's termination.
            ToolTermination::ConfirmationAnswered => {
                rendered.push_str("<returncode>0</returncode>\n");
            }
            ToolTermination::TimedOut { after_ns } => {
                rendered.push_str("<returncode>124</returncode>\n");
                rendered.push_str(&format!(
                    "<exception>The command timed out after {} and was terminated.</exception>\n",
                    render_wait(after_ns)
                ));
            }
            ToolTermination::Running { after_ns } => {
                rendered.push_str(&format!(
                    "<status>The command is still running after {}; it was NOT terminated. Use bash_poll to observe its progress/completion.</status>\n",
                    render_wait(after_ns)
                ));
            }
            ToolTermination::Denied { reason } => {
                rendered.push_str(&format!(
                    "<exception>The command was denied: {reason:?}.</exception>\n"
                ));
            }
            ToolTermination::Interrupted => {
                rendered.push_str("<exception>The command was interrupted.</exception>\n");
            }
            ToolTermination::SandboxLost => {
                rendered.push_str("<exception>The sandbox was lost.</exception>\n");
            }
        }
        let text = String::from_utf8_lossy(&outcome.output);
        let raw = outcome.raw_output_bytes.max(text.len() as u64);
        let cap = usize::try_from(self.0.max_bytes).unwrap_or(usize::MAX);
        if raw <= self.0.max_bytes && text.len() <= cap {
            rendered.push_str("<output>\n");
            rendered.push_str(&text);
            rendered.push_str("</output>");
            return (rendered, Vec::new());
        }
        let head = prefix(&text, self.0.head_bytes as usize);
        let tail_budget = (self.0.tail_bytes as usize).min(text.len() - head.len());
        let tail = suffix(&text, tail_budget);
        let elided = raw.saturating_sub((head.len() + tail.len()) as u64);
        rendered.push_str(TAGGED_TRUNCATION_WARNING);
        rendered.push_str("<output_head>\n");
        rendered.push_str(head);
        let head_end = rendered.len();
        rendered.push_str("</output_head>\n");
        rendered.push_str(&format!("<elided_bytes>{elided}</elided_bytes>\n"));
        rendered.push_str("<output_tail>\n");
        let tail_start = rendered.len();
        rendered.push_str(tail);
        rendered.push_str("</output_tail>");
        (rendered, vec![head_end, tail_start])
    }
}
fn prefix(text: &str, bytes: usize) -> &str {
    let mut end = bytes.min(text.len());
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}
fn suffix(text: &str, bytes: usize) -> &str {
    let mut start = text.len().saturating_sub(bytes);
    while !text.is_char_boundary(start) {
        start += 1;
    }
    &text[start..]
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::exchange::wire::ToolCallId;
    use bytes::Bytes;

    fn tagged(max: u64, head: u64, tail: u64) -> ObservationRenderer {
        ObservationRenderer(ObservationSpec {
            max_bytes: max,
            head_bytes: head,
            tail_bytes: tail,
            format: ObservationFormat::Tagged,
        })
    }

    fn outcome(termination: ToolTermination, output: &str, raw: u64) -> ToolOutcome {
        ToolOutcome {
            call_id: ToolCallId::new("c").unwrap(),
            termination,
            output: Bytes::from(output.to_owned()),
            raw_output_bytes: raw,
            duration_ns: 0,
        }
    }

    fn content(message: ChatMessage) -> String {
        message.content.expect("an observation has content")
    }

    #[test]
    fn tagged_small_output_is_whole_with_its_return_code() {
        let text = content(tagged(10_000, 5_000, 5_000).render(&outcome(
            ToolTermination::Exited { code: 2 },
            "no such file\n",
            13,
        )));
        assert_eq!(
            text,
            "<returncode>2</returncode>\n<output>\nno such file\n</output>"
        );
    }

    #[test]
    fn running_renders_sub_second_waits_as_ms_and_the_second_boundary_as_s() {
        let sub = content(tagged(10_000, 5_000, 5_000).render(&outcome(
            ToolTermination::Running {
                after_ns: 500_000_000,
            },
            "working\n",
            8,
        )));
        assert!(sub.contains("still running after 500 ms"));
        let boundary = content(tagged(10_000, 5_000, 5_000).render(&outcome(
            ToolTermination::Running {
                after_ns: 1_000_000_000,
            },
            "working\n",
            8,
        )));
        assert!(boundary.contains("still running after 1 s"));
    }

    #[test]
    fn tagged_running_reports_continuation_not_a_fabricated_exit_or_kill() {
        let text = content(tagged(10_000, 5_000, 5_000).render(&outcome(
            ToolTermination::Running {
                after_ns: 60_000_000_000,
            },
            "tests are still running\n",
            24,
        )));
        assert!(text.contains("still running after 60 s"));
        assert!(text.contains("NOT terminated"));
        assert!(text.contains("bash_poll"));
        assert!(text.contains("tests are still running"));
        assert!(!text.contains("<returncode>"));
        assert!(!text.contains("<exception>"));
    }

    #[test]
    fn tagged_timeout_carries_an_exception() {
        let text = content(tagged(10_000, 5_000, 5_000).render(&outcome(
            ToolTermination::TimedOut {
                after_ns: 60_000_000_000,
            },
            "",
            0,
        )));
        assert!(text.starts_with(
            "<returncode>124</returncode>\n<exception>The command timed out after 60 s"
        ));
        assert!(text.ends_with("<output>\n</output>"));
    }

    #[test]
    fn tagged_truncation_states_elided_bytes_against_the_raw_size() {
        // The dispatcher kept 8 bytes of a 100-byte output.
        let text = content(tagged(6, 3, 3).render(&outcome(
            ToolTermination::Exited { code: 0 },
            "abcdefgh",
            100,
        )));
        assert!(text.contains(TAGGED_TRUNCATION_WARNING));
        assert!(text.contains("<output_head>\nabc</output_head>\n"));
        assert!(text.contains("<elided_bytes>94</elided_bytes>\n"));
        assert!(text.ends_with("<output_tail>\nfgh</output_tail>"));
    }

    #[test]
    fn tagged_truncation_respects_utf8_boundaries() {
        let output = "é".repeat(10);
        let text = content(tagged(4, 3, 3).render(&outcome(
            ToolTermination::Exited { code: 0 },
            &output,
            20,
        )));
        // 3 bytes of 2-byte characters round down to one character each side.
        assert!(text.contains("<output_head>\né</output_head>"));
        assert!(text.contains("<output_tail>\né</output_tail>"));
        assert!(text.contains("<elided_bytes>16</elided_bytes>"));
    }
}
