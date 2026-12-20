// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Native tokenizer failure guidance panels.
//!
//! The oracle (`tokenizer_display.py`) walks a Python
//! exception `__cause__` chain, maps the exception type onto a
//! `TokenizerErrorInsight`, and prints a rich panel with possible causes,
//! investigation steps, and suggested fixes; an ambiguous name gets its own
//! panel listing the ranked Hub matches. `_handle_tokenizer_errors` then keeps
//! those errors out of the generic exit-errors panel.
//!
//! The native tokenizer has no exception model: a failure reaches the CLI as a
//! redacted [`DiagnosticV2`] message. The class is therefore read from that
//! message. The oracle's `_detect_error` also classifies from the message for
//! the cases its chain cannot type (custom code, a missing tokenizer class, a
//! backend instantiation failure); native classification is message-only
//! because there is no chain to read. Only messages that positively identify a
//! tokenizer failure are classified — an unrelated preparation error never
//! becomes a tokenizer panel.
//!
//! Three oracle details cannot cross the native process boundary and are
//! deliberately absent here: the panel's `(N downloads)` annotation (the
//! download counts live in the Hub search result, not in the error message),
//! the fourth and fifth ambiguous-name suggestions (the oracle's own exception
//! message names three, and only the message crosses the boundary), and the
//! `--tokenizer-trust-remote-code` fix (the native tokenizer never executes
//! repository code, so that flag cannot help and suggesting it would be
//! wrong).

use aiperf_core::protocol::runner_v2::DiagnosticV2;
use aiperf_results::rich::align::AlignMethod;
use aiperf_results::rich::document::{DocPanel, DocRenderable, Document, PrintCall};
use aiperf_results::rich::markup::escape;

/// `_EXPLANATION`, the sentence every panel carries.
const EXPLANATION: &str = "[italic yellow]AIPerf needs a tokenizer for accurate client-side token \
                           counting and synthetic prompt generation.[/italic yellow]";

/// `_SERVER_TOKEN_FIX`, appended to every panel's fixes.
const SERVER_TOKEN_FIX: &str =
    "Skip tokenizer (non-synthetic data only): [green]--use-server-token-count[/green]";

/// One `TokenizerErrorInsight`: the oracle's per-class guidance.
struct Insight {
    title: &'static str,
    causes: &'static [&'static str],
    investigation: &'static [&'static str],
    fixes: &'static [&'static str],
}

/// The oracle's `_INSIGHTS` entries the native resolver can reach.
///
/// `ModuleNotFoundError`/`ImportError`/`ValueError`/`OSError` map onto
/// [`TOKENIZER_LOAD_ERROR`]; `EntryNotFoundError` (a repository without
/// tokenizer files) is the native "no native-loadable artifact" failure, whose
/// fix is a native-loadable tokenizer rather than a Python class.
const GATED_REPOSITORY: Insight = Insight {
    title: "Gated Repository",
    causes: &[
        "Model is gated - requires accepting terms on HuggingFace",
        "Repository name misspelled, private, or removed - the Hub answers 401 for these too when no token is set",
    ],
    investigation: &[
        "Visit [cyan]huggingface.co/<model>[/cyan] to request access",
        "Confirm the repository ID at [cyan]huggingface.co/models[/cyan]",
    ],
    fixes: &[
        "Accept terms, then: [green]hf auth login[/green]",
        "Or verify the name: [green]--tokenizer org-name/model-name[/green]",
    ],
};

const INVALID_REVISION: Insight = Insight {
    title: "Invalid Git Revision",
    causes: &["The specified revision (branch/tag/commit) does not exist"],
    investigation: &["Check revisions at [cyan]huggingface.co/<model>/tree[/cyan]"],
    fixes: &[
        "Remove [green]--tokenizer-revision[/green]",
        "Or use: [green]--tokenizer-revision main[/green]",
    ],
};

const REPOSITORY_NOT_FOUND: Insight = Insight {
    title: "Repository Not Found",
    causes: &["Name misspelled", "Repository private or removed"],
    investigation: &["Search [link=https://huggingface.co/models]huggingface.co/models[/link]"],
    fixes: &["Use full ID: [green]--tokenizer org-name/model-name[/green]"],
};

const OFFLINE_NOT_CACHED: Insight = Insight {
    title: "Offline - Files Not Cached",
    causes: &["Cannot connect to HuggingFace Hub and files not cached"],
    investigation: &["Test: [cyan]curl -I https://huggingface.co[/cyan]"],
    fixes: &["Pre-download online, then: [green]export HF_HUB_OFFLINE=1[/green]"],
};

const HUGGINGFACE_HUB_ERROR: Insight = Insight {
    title: "HuggingFace Hub Error",
    causes: &["Network or API error communicating with HuggingFace Hub"],
    investigation: &["Test: [cyan]curl -I https://huggingface.co[/cyan]"],
    fixes: &["Check network connectivity", "Retry later"],
};

const MISSING_TOKENIZER_FILES: Insight = Insight {
    title: "Missing Tokenizer Files",
    causes: &[
        "Repository missing tokenizer files",
        "Model-only repo without tokenizer",
    ],
    investigation: &["Check [cyan]huggingface.co/<model>/tree/main[/cyan]"],
    fixes: &["Use a different tokenizer that matches your model"],
};

const CACHE_PERMISSION: Insight = Insight {
    title: "Cache Permission Error",
    causes: &["Cannot write to cache", "Stale lock file"],
    investigation: &[
        "Check: [cyan]ls -la \"${AIPERF_CACHE_DIR:-.cache/aiperf}/tokenizers-rust/\"[/cyan]",
    ],
    fixes: &[
        "Fix: [green]chmod -R u+rw \"${AIPERF_CACHE_DIR:-.cache/aiperf}/tokenizers-rust/\"[/green]",
    ],
};

const NETWORK_TIMEOUT: Insight = Insight {
    title: "Network Timeout",
    causes: &["Network timeout", "Large files downloading slowly"],
    investigation: &["Check network speed"],
    fixes: &["Pre-download and use: [green]--tokenizer ./local-path[/green]"],
};

const NO_STANDARD_TOKENIZER: Insight = Insight {
    title: "No Standard Tokenizer",
    causes: &["Model does not expose a tokenizer AIPerf can load natively"],
    investigation: &[
        "Check [cyan]huggingface.co/<model>/tree/main[/cyan] for a tokenizer.json or a tiktoken \
         vocab file",
    ],
    fixes: &[
        "Pass a compatible text tokenizer: [green]--tokenizer builtin[/green]",
        "Pass the tokenizer subdirectory: [green]--tokenizer ./model/tokenizer[/green]",
    ],
};

const TOKENIZER_LOAD_ERROR: Insight = Insight {
    title: "Tokenizer Load Error",
    causes: &[
        "File system error",
        "Network error",
        "Invalid tokenizer files",
    ],
    investigation: &["Check error message for details"],
    fixes: &["Clear cache and retry", "Check network connectivity"],
};

/// The oracle's `_FALLBACK_INSIGHT`, for a tokenizer name that is not a
/// resolvable repository id. Its Python-only "test with transformers directly"
/// fix is replaced by the native equivalent.
const TOKENIZER_CONFIGURATION_ERROR: Insight = Insight {
    title: "Tokenizer Configuration Error",
    causes: &["Tokenizer failed to load for an unexpected reason"],
    investigation: &["Review the error message and the authored tokenizer name"],
    fixes: &[
        "Use a Hugging Face repository id: [green]--tokenizer org-name/model-name[/green]",
        "Or use a local directory: [green]--tokenizer ./local-path[/green]",
    ],
};

/// One rendered guidance panel.
pub(crate) struct Guidance {
    title: &'static str,
    body: String,
}

/// `_display_panel`: a rounded, yellow-bordered, non-expanding panel with a
/// centered bold-yellow title and `(1, 2)` padding.
fn panel(title: &str, body: String) -> DocRenderable {
    let mut panel = DocPanel::new(DocRenderable::markup(body));
    panel.title = Some(Box::new(DocRenderable::markup(format!(
        "[bold yellow]{title}[/bold yellow]"
    ))));
    panel.title_align = AlignMethod::Center;
    panel.border_style = Some("yellow".to_string());
    panel.padding = [1, 2, 1, 2];
    panel.expand = false;
    DocRenderable::Panel(panel)
}

/// `display_tokenizer_ambiguous_name`'s body.
fn ambiguous_body(name: &str, suggestions: &[String]) -> String {
    let escaped = suggestions.iter().map(|id| escape(id)).collect::<Vec<_>>();
    let listed = if escaped.is_empty() {
        "  [dim]no suggested tokenizers[/dim]".to_string()
    } else {
        escaped
            .iter()
            .map(|id| format!("  • [cyan]{id}[/cyan]"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let specify = escaped
        .first()
        .map(|first| format!("  • Specify explicitly: [green]--tokenizer {first}[/green]\n"))
        .unwrap_or_default();
    format!(
        "[bold]'[white]{name}[/white]' matched multiple HuggingFace tokenizers[/bold]\n\n\
         {EXPLANATION}\n\n\
         [bold]Did you mean one of these?[/bold]\n{listed}\n\n\
         [bold]Suggested Fixes:[/bold]\n{specify}  • {SERVER_TOKEN_FIX}"
    )
}

/// `display_tokenizer_validation_error`'s body for one insight.
fn insight_body(name: &str, insight: &Insight) -> String {
    let causes = insight
        .causes
        .iter()
        .map(|cause| format!("  • {cause}"))
        .collect::<Vec<_>>()
        .join("\n");
    let investigation = insight
        .investigation
        .iter()
        .enumerate()
        .map(|(index, step)| format!("  {}. {step}", index + 1))
        .collect::<Vec<_>>()
        .join("\n");
    let mut fixes = insight
        .fixes
        .iter()
        .map(|fix| format!("  • {fix}"))
        .collect::<Vec<_>>();
    fixes.push(format!("  • {SERVER_TOKEN_FIX}"));
    format!(
        "[bold]Failed to load tokenizer '[cyan]{name}[/cyan]'[/bold]\n\n\
         {EXPLANATION}\n\n\
         [bold]Possible Causes:[/bold]\n{causes}\n\n\
         [bold]Investigation Steps:[/bold]\n{investigation}\n\n\
         [bold]Suggested Fixes:[/bold]\n{}",
        fixes.join("\n")
    )
}

/// Split the native ambiguous-name message
/// (`'{name}' is ambiguous. Did you mean: a, b, c?`) into its name and ranked
/// suggestions. The format is owned by
/// `aiperf_workloads::tokenizer_resolution::ambiguous_tokenizer_error`.
fn parse_ambiguous(message: &str) -> Option<(String, Vec<String>)> {
    // `rsplit_once` and the trailing-quote split keep this working when the
    // diagnostic carries an outer context prefix.
    let (head, tail) = message.rsplit_once("' is ambiguous. Did you mean: ")?;
    let name = head.rsplit('\'').next()?;
    let listed = tail.strip_suffix('?')?;
    let suggestions = listed
        .split(", ")
        .filter(|id| !id.is_empty())
        .map(str::to_owned)
        .collect();
    Some((name.to_owned(), suggestions))
}

/// The authored tokenizer name a native failure message names, in the oracle's
/// `extract_tokenizer_name_from_error` spirit. The innermost occurrence wins,
/// so an outer context prefix cannot shadow it.
fn extract_name(message: &str) -> Option<String> {
    for (prefix, suffix) in [
        ("tokenizer \"", "\""),
        ("Tokenizer \"", "\""),
        ("tokenizer '", "'"),
        ("resolving tokenizer repository \"", "\""),
        ("Failed to fetch model \"", "\""),
        ("from model \"", "\""),
        ("tokenizer name \"", "\""),
        ("from \"", "\""),
    ] {
        if let Some(start) = message.rfind(prefix) {
            let rest = &message[start + prefix.len()..];
            if let Some(end) = rest.find(suffix) {
                let candidate = &rest[..end];
                if !candidate.is_empty() {
                    return Some(candidate.to_owned());
                }
            }
        }
    }
    None
}

/// The HTTP status a failure message names, in either the native
/// `DatasetError::HttpStatus` spelling (`dataset download returned HTTP 403`)
/// or the `hf-hub`/`ureq` spelling on the default download path
/// (`request error: http status: 403`).
fn http_status(message: &str) -> Option<u16> {
    // Only the two spellings the locked producers emit; a speculative match
    // would misread an unrelated message that happens to contain a number.
    for prefix in ["HTTP ", "http status: "] {
        if let Some(start) = message.rfind(prefix) {
            let rest = &message[start + prefix.len()..];
            let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
            if let Ok(code) = digits.parse() {
                return Some(code);
            }
        }
    }
    None
}

/// Messages only the tokenizer resolver/loader emits. A bare "tokenizer" is
/// not enough: a dataset fetch error preserves the origin's response body, so
/// a body that happens to mention a tokenizer must keep its own diagnostic.
const TOKENIZER_MARKERS: &[&str] = &[
    "resolving tokenizer repository",
    "downloading Hugging Face tokenizer",
    "downloading tokenizer file",
    "failed to load local tokenizer",
    "persisting tokenizer cache file",
    "decoding Hugging Face tokenizer repository metadata",
    "Hugging Face tokenizer metadata",
    "Hugging Face returned invalid tokenizer commit",
    "controller-resolved tokenizer path",
    "cannot be loaded by AIPerf's native tokenizer",
    "is not present in the AIPerf or Hugging Face tokenizer cache",
    "No tokenizer files found for model",
    "exists but contains no downloadable files",
    "must be a Hugging Face repository ID",
    "tokenizer name \"",
];

/// Whether `message` carries a resolver-owned marker.
fn names_a_tokenizer(message: &str) -> bool {
    TOKENIZER_MARKERS
        .iter()
        .any(|marker| message.contains(marker))
}

/// The insight a native tokenizer failure message belongs to, or `None` when
/// the message is not a tokenizer resolution failure.
///
/// Every arm requires a resolver-owned marker: a dataset fetch that answers
/// `403`, or a dataset file that is unreadable, must keep its own diagnostic
/// rather than be shown as a tokenizer panel.
fn detect_insight(message: &str) -> Option<&'static Insight> {
    if !names_a_tokenizer(message) {
        return None;
    }
    // A repository that ships only custom Python code has no native artifact.
    if message.contains("cannot be loaded by AIPerf's native tokenizer") {
        return Some(&NO_STANDARD_TOKENIZER);
    }
    if message.contains("is not present in the AIPerf or Hugging Face tokenizer cache") {
        return Some(&OFFLINE_NOT_CACHED);
    }
    // The default (`hf-hub`) download path reports a repository with no
    // tokenizer artifacts this way.
    if message.contains("No tokenizer files found for model")
        || message.contains("exists but contains no downloadable files")
    {
        return Some(&MISSING_TOKENIZER_FILES);
    }
    // The resolver could not establish which of the two a 404 means.
    if message.contains("could not confirm whether the repository or the pinned revision") {
        return Some(&TOKENIZER_CONFIGURATION_ERROR);
    }
    match http_status(message) {
        Some(401 | 403) => return Some(&GATED_REPOSITORY),
        Some(404) => {
            // The resolver names which of the two a 404 means; older messages
            // fall back to the pinned-revision heuristic.
            return Some(
                if message.contains("the pinned revision does not exist")
                    || (!message.contains("the repository does not exist")
                        && names_pinned_revision(message))
                {
                    &INVALID_REVISION
                } else {
                    &REPOSITORY_NOT_FOUND
                },
            );
        }
        Some(_) => return Some(&HUGGINGFACE_HUB_ERROR),
        None => {}
    }
    if message.contains("Permission denied") || message.contains("os error 13") {
        return Some(&CACHE_PERMISSION);
    }
    if message.contains("timed out")
        || message.contains("timeout")
        || message.contains("Connection refused")
        || message.contains("connection failed")
        || message.contains("no address for")
        || message.contains("ClientConnectorDNS")
        || message.contains("host not found")
    {
        return Some(&NETWORK_TIMEOUT);
    }
    if message.contains("must be a Hugging Face repository ID") {
        return Some(&TOKENIZER_CONFIGURATION_ERROR);
    }
    if message.contains("No such file or directory")
        || message.contains("os error 2")
        || message.contains("os error 5")
        || message.contains("Not a directory")
        || message.contains("Is a directory")
    {
        return Some(&TOKENIZER_LOAD_ERROR);
    }
    // Every other resolver-owned failure gets the oracle's fallback panel
    // rather than the generic exit-errors one.
    Some(&TOKENIZER_CONFIGURATION_ERROR)
}

/// Whether a message names a tokenizer revision other than the default
/// (`resolving tokenizer repository "org/name"@"rev"`).
fn names_pinned_revision(message: &str) -> bool {
    let Some(start) = message.find("\"@\"") else {
        return false;
    };
    let rest = &message[start + 3..];
    let Some(end) = rest.find('"') else {
        return false;
    };
    &rest[..end] != "main"
}

/// The guidance panel for one failed diagnostic, or `None` when the diagnostic
/// is not a tokenizer resolution failure.
pub(crate) fn guidance_for(diagnostic: &DiagnosticV2) -> Option<Guidance> {
    let message = diagnostic.message.as_str();
    if let Some((name, suggestions)) = parse_ambiguous(message) {
        return Some(Guidance {
            title: "Ambiguous Tokenizer Name",
            body: ambiguous_body(&escape(&name), &suggestions),
        });
    }
    let insight = detect_insight(message)?;
    let name = extract_name(message).unwrap_or_else(|| "<unknown>".to_owned());
    Some(Guidance {
        title: insight.title,
        body: insight_body(&escape(&name), insight),
    })
}

/// The panels for every tokenizer diagnostic, each preceded by the oracle's
/// blank line.
pub(crate) fn guidance_document(guidances: Vec<Guidance>) -> Document {
    let mut document = Document::new();
    for guidance in guidances {
        document.push(PrintCall::new(Vec::new()));
        document.push(PrintCall::new(vec![panel(guidance.title, guidance.body)]));
    }
    document
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diagnostic(message: &str) -> DiagnosticV2 {
        DiagnosticV2 {
            code: "preparation_failed".to_string(),
            message: message.to_string(),
            path: None,
        }
    }

    #[test]
    fn ambiguous_message_becomes_the_ambiguous_panel() {
        let guidance = guidance_for(&diagnostic(
            "'llama-3' is ambiguous. Did you mean: meta-llama/Llama-3.1-8B-Instruct, \
             meta-llama/Llama-3.2-1B-Instruct, meta-llama/Llama-3.2-1B?",
        ))
        .expect("ambiguous name is a tokenizer failure");
        assert_eq!(guidance.title, "Ambiguous Tokenizer Name");
        assert!(
            guidance
                .body
                .contains("'[white]llama-3[/white]' matched multiple HuggingFace tokenizers"),
            "{}",
            guidance.body
        );
        assert!(
            guidance
                .body
                .contains("  • [cyan]meta-llama/Llama-3.1-8B-Instruct[/cyan]"),
            "{}",
            guidance.body
        );
        assert!(
            guidance.body.contains(
                "  • Specify explicitly: [green]--tokenizer \
                 meta-llama/Llama-3.1-8B-Instruct[/green]"
            ),
            "{}",
            guidance.body
        );
        assert!(
            guidance.body.contains(SERVER_TOKEN_FIX),
            "{}",
            guidance.body
        );
    }

    #[test]
    fn ambiguous_message_with_an_outer_context_prefix_still_classifies() {
        let guidance = guidance_for(&diagnostic(
            "preparing the scheduled workload: 'llama-3' is ambiguous. Did you mean: \
             meta-llama/Llama-3.1-8B-Instruct, meta-llama/Llama-3.2-1B?",
        ))
        .expect("a prefixed ambiguous name is still a tokenizer failure");
        assert_eq!(guidance.title, "Ambiguous Tokenizer Name");
        assert!(
            guidance
                .body
                .contains("'[white]llama-3[/white]' matched multiple"),
            "{}",
            guidance.body
        );
    }

    #[test]
    fn gated_repository_http_status_selects_the_gated_panel() {
        let guidance = guidance_for(&diagnostic(
            "resolving tokenizer repository \"tiiuae/falcon-180B\"@\"main\": dataset download \
             returned HTTP 403: gated repo",
        ))
        .expect("403 is a tokenizer failure");
        assert_eq!(guidance.title, "Gated Repository");
        assert!(
            guidance.body.contains(
                "[bold]Failed to load tokenizer '[cyan]tiiuae/falcon-180B[/cyan]'[/bold]"
            ),
            "{}",
            guidance.body
        );
        assert!(
            guidance
                .body
                .contains("  • Accept terms, then: [green]hf auth login[/green]"),
            "{}",
            guidance.body
        );
        assert!(
            guidance.body.contains("  • "),
            "every fix is bulleted: {}",
            guidance.body
        );
    }

    #[test]
    fn pinned_revision_404_is_an_invalid_revision() {
        let guidance = guidance_for(&diagnostic(
            "resolving tokenizer repository \"org/model\"@\"v9\": dataset download returned \
             HTTP 404",
        ))
        .expect("404 is a tokenizer failure");
        assert_eq!(guidance.title, "Invalid Git Revision");
        assert!(
            guidance
                .body
                .contains("  • Or use: [green]--tokenizer-revision main[/green]"),
            "{}",
            guidance.body
        );
    }

    #[test]
    fn main_404_is_a_missing_repository() {
        let guidance = guidance_for(&diagnostic(
            "resolving tokenizer repository \"org/model\"@\"main\": dataset download returned \
             HTTP 404",
        ))
        .expect("404 is a tokenizer failure");
        assert_eq!(guidance.title, "Repository Not Found");
    }

    #[test]
    fn offline_cache_miss_and_custom_code_select_their_panels() {
        let offline = guidance_for(&diagnostic(
            "Tokenizer \"gpt2\" (revision \"main\") is not present in the AIPerf or Hugging Face \
             tokenizer cache. Run online once to populate the cache, or unset \
             HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE.",
        ))
        .expect("offline miss is a tokenizer failure");
        assert_eq!(offline.title, "Offline - Files Not Cached");

        let custom = guidance_for(&diagnostic(
            "tokenizer \"org/custom\" cannot be loaded by AIPerf's native tokenizer: the \
             repository provides neither a `tokenizer.json` nor a native tiktoken vocab file",
        ))
        .expect("custom code is a tokenizer failure");
        assert_eq!(custom.title, "No Standard Tokenizer");
        assert!(
            !custom.body.contains("--tokenizer-trust-remote-code"),
            "the native tokenizer cannot honor trust_remote_code: {}",
            custom.body
        );
    }

    #[test]
    fn other_hub_statuses_and_unclassified_resolver_failures_get_a_panel() {
        let hub = guidance_for(&diagnostic(
            "resolving tokenizer repository \"org/model\": dataset download returned HTTP 503",
        ))
        .expect("a Hub 503 is a tokenizer failure");
        assert_eq!(hub.title, "HuggingFace Hub Error");

        // The oracle's fallback insight: a tokenizer failure no arm recognizes
        // still gets a panel rather than the generic exit-errors one.
        let fallback = guidance_for(&diagnostic(
            "resolving tokenizer repository \"org/model\": decoding Hugging Face tokenizer \
             repository metadata: expected value",
        ))
        .expect("a resolver failure is a tokenizer failure");
        assert_eq!(fallback.title, "Tokenizer Configuration Error");

        // An inconclusive repository probe must not blame the revision.
        let indeterminate = guidance_for(&diagnostic(
            "resolving tokenizer repository \"org/model\"@\"v9\": could not confirm whether the \
             repository or the pinned revision is missing: dataset download returned HTTP 404",
        ))
        .expect("an indeterminate 404 is a tokenizer failure");
        assert_eq!(indeterminate.title, "Tokenizer Configuration Error");

        // A pinned-revision artifact download carries neither the metadata
        // context nor the hf-hub wording.
        let artifact = guidance_for(&diagnostic(
            "downloading tokenizer file \"tokenizer.json\" from \"org/model\"@\"abc\": dataset \
             download returned HTTP 403",
        ))
        .expect("an artifact-download 403 is a tokenizer failure");
        assert_eq!(artifact.title, "Gated Repository");
        assert!(
            artifact
                .body
                .contains("[bold]Failed to load tokenizer '[cyan]org/model[/cyan]'[/bold]"),
            "{}",
            artifact.body
        );

        // The native loader's own failure.
        let local = guidance_for(&diagnostic(
            "failed to load local tokenizer TokenizerSpec { name: \"./tok\" }: no such file",
        ))
        .expect("a local tokenizer load failure is a tokenizer failure");
        assert_eq!(local.title, "Tokenizer Configuration Error");
    }

    #[test]
    fn unrelated_preparation_errors_are_not_tokenizer_panels() {
        for message in [
            "results artifact root preflight failed: permission denied",
            "concurrency must be at least 1",
            "dataset file is missing",
            "",
            // The shared dataset fetch error must keep its own diagnostic: it
            // is the same `DatasetError::HttpStatus` a tokenizer fetch raises.
            "loading dataset https://example.com/data.jsonl: dataset download returned HTTP 403",
            "loading dataset https://example.com/data.jsonl: dataset download returned HTTP 404",
            "reading dataset ./data.jsonl: dataset I/O error: Permission denied (os error 13)",
            "fetching dataset: request timeout after 30s",
            // A dataset error preserves the origin's body; a body that happens
            // to mention a tokenizer must not capture the diagnostic.
            "loading dataset https://example.com/data.jsonl: dataset download returned HTTP 403: \
             {\"error\":\"tokenizer quota exceeded\"}",
        ] {
            assert!(
                guidance_for(&diagnostic(message)).is_none(),
                "{message:?} must not become a tokenizer panel"
            );
        }
    }

    #[test]
    fn hf_hub_download_vocabulary_selects_the_same_panels() {
        // The default (`main`) path downloads through `hf-hub`/`ureq`, whose
        // status spelling differs from `DatasetError::HttpStatus`.
        let gated = guidance_for(&diagnostic(
            "resolving tokenizer repository \"tiiuae/falcon-180B\": downloading Hugging Face \
             tokenizer: Failed to fetch model \"tiiuae/falcon-180B\" from Hugging Face: request \
             error: http status: 403. Is this a valid Hugging Face ID?",
        ))
        .expect("an hf-hub 403 is a tokenizer failure");
        assert_eq!(gated.title, "Gated Repository");
        assert!(
            gated.body.contains(
                "[bold]Failed to load tokenizer '[cyan]tiiuae/falcon-180B[/cyan]'[/bold]"
            ),
            "{}",
            gated.body
        );

        let missing = guidance_for(&diagnostic(
            "resolving tokenizer repository \"org/empty\": downloading Hugging Face tokenizer: \
             No tokenizer files found for model \"org/empty\".",
        ))
        .expect("a repository without tokenizer files is a tokenizer failure");
        assert_eq!(missing.title, "Missing Tokenizer Files");
    }

    #[test]
    fn resolver_named_404s_beat_the_pinned_revision_heuristic() {
        let repository = guidance_for(&diagnostic(
            "resolving tokenizer repository \"org/nope\"@\"locked\": the repository does not \
             exist: dataset download returned HTTP 404",
        ))
        .expect("a named repository 404 is a tokenizer failure");
        assert_eq!(repository.title, "Repository Not Found");

        let revision = guidance_for(&diagnostic(
            "resolving tokenizer repository \"org/model\"@\"v9\": the pinned revision does not \
             exist: dataset download returned HTTP 404",
        ))
        .expect("a named revision 404 is a tokenizer failure");
        assert_eq!(revision.title, "Invalid Git Revision");
    }

    #[test]
    fn configuration_error_names_the_authored_value() {
        let guidance = guidance_for(&diagnostic(
            "remote tokenizer name \"not a repo\" must be a Hugging Face repository ID",
        ))
        .expect("a malformed repository id is a tokenizer failure");
        assert_eq!(guidance.title, "Tokenizer Configuration Error");
        assert!(
            guidance
                .body
                .contains("[bold]Failed to load tokenizer '[cyan]not a repo[/cyan]'[/bold]"),
            "{}",
            guidance.body
        );
    }

    #[test]
    fn guidance_document_prints_a_blank_line_then_one_panel_per_failure() {
        let guidance = guidance_for(&diagnostic(
            "resolving tokenizer repository \"org/model\"@\"main\": dataset download returned \
             HTTP 403",
        ))
        .expect("403 is a tokenizer failure");
        let document = guidance_document(vec![guidance]);
        assert_eq!(document.prints.len(), 2);
        assert!(document.prints[0].objects.is_empty());
        assert!(matches!(
            document.prints[1].objects.as_slice(),
            [DocRenderable::Panel(_)]
        ));
    }
}
