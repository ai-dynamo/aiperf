// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Typed worker and worker group runtime policy.
//!
//! `workers` and `workers_min` emit null when unset; `workers_max` is omitted.
//!
//! The wire DTO is strict: one snake_case spelling per field and no decode-time
//! defaults. The protocol-v2 boundary's schema-driven case normalization
//! accepts the runner schema's camelCase spellings before typed decode.

use std::time::Duration;

use crate::config::model::DispatchMode;
use serde::{Deserialize, Serialize};

/// Hard upper bound on the worker groups one distributed run can address.
///
/// This is the owner of the bound because it bounds [`Runtime::worker_groups`];
/// the controller's topology
/// (`aiperf_engine::kernel::worker_group_launcher::worker_group_count_for_run`)
/// and the Kubernetes replica derivation
/// (`aiperf_kube::jobs`) both read it from here.
///
/// A run authored above it cannot be honored: the controller clamps to this
/// value, so a launcher that mints more worker tasks than this leaves the
/// surplus worker ranks with no controller-side slot. Every surface that
/// requests an allocation must refuse the count before the allocation is
/// granted instead of silently running a smaller topology, which is why
/// [`crate::config::validate::validate`] rejects it.
pub const MAX_WORKER_GROUPS: u32 = 1024;

/// Workers packed into one Kubernetes worker pod by the derived topology.
///
/// `runtime.workers_per_pod` is not an accepted authoring key — the strict
/// native [`Runtime`] DTO refuses it — so the packing factor is a constant. It
/// belongs beside [`MAX_WORKER_GROUPS`] because the same derivation decides both
/// how many pods a JobSet renders and whether a run is controller-owned.
pub const WORKERS_PER_POD: u64 = 10;

/// The effective worker-group count for a run.
///
/// One owner for the rule so the Kubernetes replica derivation and the
/// worker-group decision cannot drift: an authored `worker_groups > 1` owns the
/// topology outright; otherwise the count is the worker total packed at
/// [`WORKERS_PER_POD`], capped at [`MAX_WORKER_GROUPS`] because the controller
/// clamps to it. The worker total is the authored `runtime.workers` when it is
/// at least one, else the largest phase concurrency divided by
/// `connections_per_worker` — the same arithmetic the oracle's
/// `spec_converter.calculate_workers` performs.
pub fn effective_worker_groups(
    authored_worker_groups: u32,
    explicit_workers: Option<u32>,
    max_phase_concurrency: u64,
    connections_per_worker: Option<u32>,
) -> u32 {
    if authored_worker_groups > 1 {
        return authored_worker_groups.min(MAX_WORKER_GROUPS);
    }
    worker_pods_for_total(derived_worker_total(
        explicit_workers,
        max_phase_concurrency,
        connections_per_worker,
    ))
}

/// The logical worker-process total of the derived topology.
///
/// The authored `runtime.workers` when it is at least one, else the largest
/// phase concurrency divided by `connections_per_worker` (default 100) — the
/// oracle's `spec_converter.calculate_workers`. Never zero.
pub fn derived_worker_total(
    explicit_workers: Option<u32>,
    max_phase_concurrency: u64,
    connections_per_worker: Option<u32>,
) -> u64 {
    match explicit_workers.filter(|workers| *workers >= 1) {
        Some(workers) => u64::from(workers),
        None => {
            // `.max(1)` is a divisor guard, not a clamp: `div_ceil(0)` panics.
            let per_worker = u64::from(connections_per_worker.unwrap_or(100)).max(1);
            max_phase_concurrency.max(1).div_ceil(per_worker)
        }
    }
}

/// Pack a worker total into pods at [`WORKERS_PER_POD`], capped at
/// [`MAX_WORKER_GROUPS`] because the controller clamps there.
///
/// Split out so callers that already hold a worker total — the Kubernetes
/// replica derivation does — use the same arithmetic instead of writing a second
/// copy that can drift.
pub fn worker_pods_for_total(total_workers: u64) -> u32 {
    let pods = total_workers
        .max(1)
        .div_ceil(WORKERS_PER_POD)
        .min(u64::from(MAX_WORKER_GROUPS));
    u32::try_from(pods).unwrap_or(MAX_WORKER_GROUPS)
}

/// UI mode used to select the default live-statistics cadence.
///
/// The model default is [`UiType::Dashboard`], matching the oracle's
/// `ServiceDefaults.UI_TYPE` (`config/runtime.py`). The CLI converter downgrades
/// an unauthored run to [`UiType::None`] when stdout is not a TTY, and downgrades
/// an authored dashboard to [`UiType::Simple`] on the same condition
/// (`config/flags/_converter_runtime.py::_apply_verbosity_and_ui`); Config-only
/// consumers that never run that converter see the model default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiType {
    /// Simple terminal progress (explicit opt-in, verbosity, or a non-TTY dashboard fallback).
    Simple,
    /// Disable terminal progress without disabling live metric snapshots.
    None,
    /// Interactive dashboard. The default, and the cadence owner for a TTY run.
    #[default]
    Dashboard,
}

impl UiType {
    /// The live-statistics interval, in seconds, an unauthored
    /// `stats_interval` takes under this UI (oracle `realtime_metrics_interval`:
    /// 5s under the dashboard, 30s otherwise).
    #[must_use]
    pub const fn default_stats_interval_seconds(self) -> f64 {
        match self {
            Self::Dashboard => 5.0,
            Self::Simple | Self::None => 30.0,
        }
    }
}

/// The typed worker/worker group runtime policy.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Runtime {
    /// Fixed worker count (`null` = runner auto-selects).
    #[serde(deserialize_with = "Option::deserialize")]
    pub workers: Option<u32>,
    /// Minimum worker count for adaptive worker scaling (`null` = unset).
    #[serde(deserialize_with = "Option::deserialize")]
    pub workers_min: Option<u32>,
    /// Maximum worker count for adaptive worker scaling (present only when set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workers_max: Option<u32>,
    /// Distributed (multi-process) worker group count; `1` is the single-process path.
    pub worker_groups: u32,
    /// Admission strategy for `workers>1` scheduled execution (`runtime.dispatch`).
    /// Absent (`None`) omits the wire field; consumers resolve it through
    /// [`crate::config::model::dispatch::resolve_dispatch`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dispatch: Option<DispatchMode>,
    /// Live statistics cadence in seconds. The materializer resolves an
    /// unauthored interval to the per-UI default; an authored zero keeps the
    /// "no custom tick" semantics (live snapshots keep the per-UI cadence).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stats_interval: Option<f64>,
    /// UI mode selecting the default live cadence when no interval is authored.
    pub ui: UiType,
    /// Read-only live-observation HTTP/WebSocket bind port (`runtime.api_port`).
    /// Absent disables the local web surface; `0` is invalid rather than an
    /// ephemeral-port shortcut. The live data plane is the v2-derived
    /// projection, not the oracle's unrestricted control surface.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_port: Option<u16>,
    /// Read-only live-observation bind host (`runtime.api_host`). A host
    /// requires an effective [`Self::api_port`]; absent binds loopback.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_host: Option<String>,
    /// Controller-owned HTTP prepared-corpus service, frozen before publication.
    /// Absent retains ordinary authored-source loading outside Kubernetes.
    /// Kubernetes scheduled/WEKA native jobs automatically supply URL and bind
    /// when unauthored; literal authoring null disables that automatic delivery.
    /// Authored URLs are preserved; non-loopback/DNS or IPv6 authorities require
    /// an explicit compatible `AIPERF_DISTRIBUTED_HUB_HTTP_BIND`. Corpus bytes are
    /// unauthenticated and readable by anyone able to reach that listener.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prepared_corpus_base_url: Option<String>,
}

/// Whether `candidate` is a syntactically valid URI scheme
/// (`ALPHA *( ALPHA / DIGIT / "+" / "-" / "." )`).
///
/// The redaction only keeps text before `://` when it really is a scheme. Without
/// this check, a schemeless value whose query or fragment happens to contain
/// `://` would have everything before it — including userinfo — printed as the
/// "scheme".
fn is_uri_scheme(candidate: &str) -> bool {
    let mut characters = candidate.chars();
    matches!(characters.next(), Some(first) if first.is_ascii_alphabetic())
        && characters.all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '+' | '-' | '.')
        })
}

/// A redacted rendering of a rejected corpus URL, safe for diagnostics.
///
/// A rejected value is echoed so the author can recognize what was refused, but
/// the raw string may carry credentials this validator never inspects. Ordering
/// heuristics cannot resolve that: in `A?B@C` the `?` may end the authority (so
/// `C` holds the `@` of a query) or sit inside a password (so the `@` separates
/// userinfo). Both readings are consistent with the same characters, so any rule
/// that picks one leaks in the other case.
///
/// The rule is therefore: echo the value only when it contains no character that
/// could introduce credential structure. Otherwise print the host only when the
/// userinfo is unambiguous — exactly one `@`, inside the authority — and with
/// everything after the path removed. When even that is ambiguous, print nothing
/// from the value. Losing recognizability is the accepted cost; printing a
/// password is not.
fn redacted_corpus_url(url: &str) -> String {
    const MAX_CHARS: usize = 96;
    const WITHHELD: &str = "<withheld: the value contains characters that can form credentials>";

    let bound = |text: &str| -> String {
        let mut rendered: String = text.chars().take(MAX_CHARS).collect();
        if text.chars().count() > MAX_CHARS {
            rendered.push('…');
        }
        rendered
    };

    // No userinfo, query or fragment is possible, so the value cannot hide a
    // credential and is echoed verbatim for recognizability.
    if !url.contains(['@', '?', '#']) {
        return bound(url);
    }

    // An `@` outside the authority is exactly the ambiguous case above, so bail
    // out unless the authority holds the only `@`.
    if let Some((scheme, rest)) = url.split_once("://")
        && is_uri_scheme(scheme)
    {
        let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
        let (authority, tail) = rest.split_at(authority_end);
        let path_end = tail.find(['?', '#']).unwrap_or(tail.len());
        let path = &tail[..path_end];
        let authority_ats = authority.matches('@').count();
        if authority_ats == 1 && url.matches('@').count() == 1 {
            let host = authority.rsplit('@').next().unwrap_or(authority);
            // Bound the reconstruction too, so a long host or path is never
            // printed in full.
            return format!("{} (redacted)", bound(&format!("{scheme}://{host}{path}")));
        }
    }

    WITHHELD.to_owned()
}

/// `AIPERF_PREPARED_CORPUS_PATH` — the prepared-corpus archive a same-host
/// controller published for this run.
///
/// @env type: path
/// @env default: null
/// @env description: Path to the prepared-corpus archive the controller published for this run. A worker reads it at startup, verifies its bounded zstd framing, its AIPRI self-hash and its resolved corpus metadata, and exits non-zero rather than falling back to lowering the authored source if the archive is absent, empty or invalid. This arm has no independently authenticated announcement: it establishes structural integrity and metadata completeness, not an announced digest or length. Unset means no pre-published corpus, and the authored source is loaded as before. Kubernetes delivery uses the controller's HTTP service instead of this path.
pub const PREPARED_CORPUS_PATH_ENV: &str = "AIPERF_PREPARED_CORPUS_PATH";

/// The accepted shape, restated in every refusal. A withheld value leaves the
/// author unable to see what they typed, so each refusal also says what the field
/// accepts and which parts are not allowed.
const CORPUS_URL_SHAPE: &str = "expected `http://HOST:PORT/dataset` with an explicit \
nonzero port and no username, password, query or fragment";

/// Validate the native corpus URL without accepting credentials, redirects,
/// arbitrary paths or implicit ports. Returns its authority and explicit port.
pub fn prepared_corpus_authority(url: &str) -> anyhow::Result<(&str, u16)> {
    // Never echo the authored string itself; see `redacted_corpus_url`.
    let rejected = redacted_corpus_url(url);
    let authority = url
        .strip_prefix("http://")
        .and_then(|value| value.strip_suffix("/dataset"))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "runtime.prepared_corpus_base_url is not a corpus URL: got `{rejected}`; {CORPUS_URL_SHAPE}"
            )
        })?;
    let (host, port) = authority.rsplit_once(':').ok_or_else(|| {
        anyhow::anyhow!(
            "runtime.prepared_corpus_base_url requires an explicit HOST:PORT authority: got `{rejected}`; {CORPUS_URL_SHAPE}"
        )
    })?;
    let valid_host = if let Some(ip) = host
        .strip_prefix('[')
        .and_then(|host| host.strip_suffix(']'))
    {
        ip.parse::<std::net::Ipv6Addr>().is_ok()
    } else {
        !host.is_empty()
            && host.len() <= 253
            && host.split('.').all(|label| {
                !label.is_empty()
                    && label.len() <= 63
                    && label
                        .as_bytes()
                        .first()
                        .is_some_and(u8::is_ascii_alphanumeric)
                    && label
                        .as_bytes()
                        .last()
                        .is_some_and(u8::is_ascii_alphanumeric)
                    && label
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
            })
    };
    let port = port.parse::<u16>().ok().filter(|port| *port != 0);
    anyhow::ensure!(
        valid_host,
        "runtime.prepared_corpus_base_url must have a valid host: got `{rejected}`; {CORPUS_URL_SHAPE}"
    );
    // Host and port are reported separately so each refusal names the part that is
    // wrong; a combined test would leave the port branch unreachable.
    let port = port.ok_or_else(|| {
        anyhow::anyhow!(
            "runtime.prepared_corpus_base_url must have a nonzero port: got `{rejected}`; {CORPUS_URL_SHAPE}"
        )
    })?;
    Ok((authority, port))
}

impl Runtime {
    /// Effective live metrics cadence for a run whose runtime section may be
    /// absent. An absent section has no dashboard consumer (live sweeps and
    /// live-from-start GPU telemetry also read it as non-dashboard), so it
    /// takes the non-dashboard cadence rather than the model default's
    /// dashboard cadence.
    #[must_use]
    pub fn realtime_metrics_interval_of(runtime: Option<&Self>) -> Option<Duration> {
        runtime.map_or_else(
            || {
                Self {
                    ui: UiType::None,
                    ..Self::default()
                }
                .realtime_metrics_interval()
            },
            Self::realtime_metrics_interval,
        )
    }

    /// Effective native live metrics cadence, including the zero fallback.
    /// Returns `None` for malformed direct-wire input; validate it before use.
    pub fn realtime_metrics_interval(&self) -> Option<Duration> {
        let seconds = self
            .stats_interval
            .filter(|value| *value != 0.0)
            .unwrap_or(self.ui.default_stats_interval_seconds());
        if !seconds.is_finite() || !(0.0..=1000.0).contains(&seconds) {
            return None;
        }
        let interval = Duration::from_secs_f64(seconds);
        // A positive sub-nanosecond value rounds to Duration::ZERO; that would
        // busy-spin the controller's clock loop. Python's asyncio tick cannot
        // schedule at sub-nanosecond precision either, so keep the authored
        // value but give the native publisher a bounded 1ms effective tick.
        Some(if interval.is_zero() {
            Duration::from_millis(1)
        } else {
            interval
        })
    }
}

impl Default for Runtime {
    fn default() -> Self {
        Self {
            workers: None,
            workers_min: None,
            workers_max: None,
            worker_groups: 1,
            dispatch: None,
            stats_interval: None,
            ui: UiType::Dashboard,
            api_port: None,
            api_host: None,
            prepared_corpus_base_url: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One owner for the Kubernetes topology rule, so the replica derivation and
    /// the worker-group decision cannot disagree.
    #[test]
    fn effective_worker_groups_matches_the_oracle_derivation() {
        // An authored group count wins outright and is capped by the controller.
        assert_eq!(effective_worker_groups(4, Some(50), 1, None), 4);
        assert_eq!(
            effective_worker_groups(MAX_WORKER_GROUPS + 1, None, 1, None),
            MAX_WORKER_GROUPS
        );

        // No authored groups: the worker total packs at WORKERS_PER_POD.
        assert_eq!(effective_worker_groups(1, Some(20), 1, None), 2);
        assert_eq!(effective_worker_groups(1, Some(10), 1, None), 1);
        assert_eq!(effective_worker_groups(1, Some(11), 1, None), 2);
        // A derived total above the controller's group bound is capped too, so
        // the rendered replicas never exceed the slots the controller addresses.
        assert_eq!(
            effective_worker_groups(1, Some(20_000), 1, None),
            MAX_WORKER_GROUPS
        );
        // An authored zero is not a total: the concurrency derivation runs.
        assert_eq!(derived_worker_total(Some(0), 1_000, Some(10)), 100);

        // With no authored total, the largest phase concurrency sizes the
        // workers over `connections_per_worker`, defaulting to 100.
        assert_eq!(effective_worker_groups(1, None, 1, None), 1);
        assert_eq!(effective_worker_groups(1, None, 1_000, None), 1);
        assert_eq!(effective_worker_groups(1, None, 1_000, Some(10)), 10);
        // A zero packing factor is a divisor guard, never a panic: it becomes 1,
        // so 100 concurrency is a 100-worker total packed into 10 pods.
        assert_eq!(effective_worker_groups(1, None, 100, Some(0)), 10);
    }

    #[test]
    fn prepared_corpus_authority_is_explicit_and_absence_is_wire_inert() {
        assert!(
            serde_json::to_value(Runtime::default())
                .unwrap()
                .get("prepared_corpus_base_url")
                .is_none()
        );
        assert_eq!(
            prepared_corpus_authority("http://controller.ns.svc.cluster.local:9700/dataset")
                .unwrap(),
            ("controller.ns.svc.cluster.local:9700", 9700)
        );
        assert!(prepared_corpus_authority("http://[::1]:9700/dataset").is_ok());
        for url in [
            "https://host:9700/dataset",
            "http://user:pass@host:9700/dataset",
            "http://host/dataset",
            "http://host:0/dataset",
            "http://host:9700/dataset?x",
            "http://host:9700/dataset#fragment",
            "http://host:9700/other",
            "http://bad host:9700/dataset",
            "http://host:9700//dataset",
        ] {
            assert!(prepared_corpus_authority(url).is_err(), "{url}");
        }
    }

    #[test]
    fn rejected_corpus_urls_never_echo_credentials() {
        for (url, secret) in [
            // Secrets must not collide with the wording of the refusal itself:
            // `pass` matched inside the guidance word "password" and failed this
            // test without any leak. Keep them distinctive.
            ("http://user:s3kr3t@host:9700/dataset", "s3kr3t"),
            ("http://host:9700/dataset?token=abc123", "abc123"),
            ("http://host:9700/dataset#fragment-token", "fragment-token"),
            // Userinfo must survive none of: a missing scheme, a password holding
            // a character that delimits the authority, a `://` that appears only
            // later, or an `@` inside the query or fragment. The last two are
            // ambiguous with a password containing `?` or `#`, so the whole value
            // is withheld rather than partially printed.
            ("user:s3kr3t2@host:9700/dataset", "s3kr3t2"),
            ("http://admin:se/cret@host:9700/dataset", "cret"),
            ("http://admin:hunter2?x@host:9700/dataset", "hunter2"),
            ("http://admin:hunter3#y@host:9700/dataset", "hunter3"),
            ("//alice:hunter4@controller:9700/dataset", "hunter4"),
            ("user:hunter5@host:9700/dataset?next=http://x", "hunter5"),
            ("alice:hunter6://x@host:9700/dataset", "hunter6"),
            ("//admin:hunter7://x@host:9700/dataset", "hunter7"),
            ("//u:hunter8://a@b://c@host:9700/dataset", "hunter8"),
            (
                "http://host:9700/dataset?password=hunter9@ssword",
                "hunter9",
            ),
            (
                "http://host:9700/dataset#password=huntera@ssword",
                "huntera",
            ),
        ] {
            let error = prepared_corpus_authority(url).unwrap_err().to_string();
            assert!(
                error.contains("runtime.prepared_corpus_base_url"),
                "{url}: refusal must name the canonical key: {error}"
            );
            assert!(
                !error.contains(secret),
                "{url}: refusal leaked a credential: {error}"
            );
            assert!(
                error.contains("(redacted)") || error.contains("withheld"),
                "{url}: a value that is not printed verbatim must say so: {error}"
            );
        }
        // A value that cannot hold credential structure is echoed so the author
        // can see exactly what was rejected.
        for value in [
            "auto",
            "https://host:9700/dataset",
            "http://controller/dataset",
        ] {
            let error = prepared_corpus_authority(value).unwrap_err().to_string();
            assert!(error.contains(value), "{value} must be echoed: {error}");
            assert!(
                !error.contains("(redacted)") && !error.contains("withheld"),
                "{value}: nothing is removed, so it must not be marked: {error}"
            );
        }
        // Both rendering branches stay bounded. The reconstructing branch dropped
        // the bound once and printed an arbitrarily long host and path.
        let long = format!("http://user:secret@{}/dataset", "h".repeat(400));
        let error = prepared_corpus_authority(&long).unwrap_err().to_string();
        assert!(!error.contains("secret"), "leaked: {error}");
        assert!(
            error.contains('…'),
            "a bounded rendering must show that it was cut: {error}"
        );
        assert!(
            error.len() < 500,
            "the diagnostic must stay bounded, was {}",
            error.len()
        );
    }

    /// Exact renderings, not substring checks.
    ///
    /// A single-secret assertion cannot catch a regression that leaks only the
    /// username, or part of a credential, while still showing the marker. These
    /// pin the whole rendering for both branches.
    #[test]
    fn corpus_url_redaction_renderings_are_exact() {
        const WITHHELD: &str =
            "<withheld: the value contains characters that can form credentials>";
        for (url, expected) in [
            // Unambiguous userinfo: host and path survive, nothing before `@` does.
            (
                "http://user:s3kr3t@host:9700/dataset",
                "http://host:9700/dataset (redacted)",
            ),
            // Every ambiguous shape is withheld whole, so neither a username nor
            // part of a password, query or fragment can appear.
            ("http://host:9700/dataset?token=abc123", WITHHELD),
            ("http://host:9700/dataset#fragment-token", WITHHELD),
            ("user:s3kr3t2@host:9700/dataset", WITHHELD),
            ("http://admin:se/cret@host:9700/dataset", WITHHELD),
            ("http://admin:hunter2?x@host:9700/dataset", WITHHELD),
            ("http://admin:hunter3#y@host:9700/dataset", WITHHELD),
            ("//alice:hunter4@controller:9700/dataset", WITHHELD),
            ("user:hunter5@host:9700/dataset?next=http://x", WITHHELD),
            ("alice:hunter6://x@host:9700/dataset", WITHHELD),
            ("//admin:hunter7://x@host:9700/dataset", WITHHELD),
            ("//u:hunter8://a@b://c@host:9700/dataset", WITHHELD),
            ("http://host:9700/dataset?password=hunter9@ssword", WITHHELD),
            ("http://host:9700/dataset#password=huntera@ssword", WITHHELD),
            // Nothing to remove, so the value is echoed exactly.
            ("auto", "auto"),
            ("https://host:9700/dataset", "https://host:9700/dataset"),
            ("http://controller/dataset", "http://controller/dataset"),
            ("http://host:9700/other", "http://host:9700/other"),
        ] {
            assert_eq!(redacted_corpus_url(url), expected, "{url}");
        }
        // The reconstructing branch is bounded too: a long host is cut and the cut
        // is marked, so the printed value cannot grow with the input.
        let long_host = "h".repeat(400);
        let bounded: String = format!("http://{long_host}/dataset")
            .chars()
            .take(96)
            .collect();
        assert_eq!(
            redacted_corpus_url(&format!("http://user:s3kr3t@{long_host}/dataset")),
            format!("{bounded}… (redacted)")
        );
    }

    #[test]
    fn ui_dashboard_default_and_explicit_modes_survive_serialization() {
        assert_eq!(Runtime::default().ui, UiType::Dashboard);
        for (ui, text) in [
            (UiType::None, "none"),
            (UiType::Simple, "simple"),
            (UiType::Dashboard, "dashboard"),
        ] {
            let runtime = Runtime {
                ui,
                ..Runtime::default()
            };
            let value = serde_json::to_value(&runtime).unwrap();
            assert_eq!(value["ui"], text);
            assert_eq!(serde_json::from_value::<Runtime>(value).unwrap().ui, ui);
        }
    }

    #[test]
    fn absent_runtime_takes_the_non_dashboard_cadence() {
        assert_eq!(
            Runtime::realtime_metrics_interval_of(None),
            Some(Duration::from_secs(30))
        );
        let dashboard = Runtime::default();
        assert_eq!(
            Runtime::realtime_metrics_interval_of(Some(&dashboard)),
            Some(Duration::from_secs(5))
        );
    }

    #[test]
    fn live_interval_follows_oracle_ui_defaults_and_zero_fallback() {
        let mut runtime = Runtime::default();
        assert_eq!(
            runtime.realtime_metrics_interval(),
            Some(Duration::from_secs(5))
        );
        runtime.ui = UiType::None;
        assert_eq!(
            runtime.realtime_metrics_interval(),
            Some(Duration::from_secs(30))
        );
        runtime.ui = UiType::Dashboard;
        assert_eq!(
            runtime.realtime_metrics_interval(),
            Some(Duration::from_secs(5))
        );
        runtime.stats_interval = Some(0.0);
        assert_eq!(
            runtime.realtime_metrics_interval(),
            Some(Duration::from_secs(5))
        );
        runtime.ui = UiType::None;
        assert_eq!(
            runtime.realtime_metrics_interval(),
            Some(Duration::from_secs(30))
        );
        runtime.stats_interval = Some(0.125);
        assert_eq!(
            runtime.realtime_metrics_interval(),
            Some(Duration::from_millis(125))
        );
        runtime.stats_interval = Some(1e-10);
        assert_eq!(
            runtime.realtime_metrics_interval(),
            Some(Duration::from_millis(1)),
            "positive sub-nanosecond intervals must not become a zero-delay loop"
        );
        runtime.stats_interval = Some(0.0);
        assert_eq!(
            runtime.realtime_metrics_interval(),
            Some(Duration::from_secs(30)),
            "authored zero retains the non-dashboard polling fallback"
        );
    }

    #[test]
    fn invalid_direct_wire_interval_never_reaches_duration_constructor() {
        for seconds in [-1.0, 1000.1, f64::INFINITY, f64::NAN] {
            let runtime = Runtime {
                stats_interval: Some(seconds),
                ..Runtime::default()
            };
            assert_eq!(runtime.realtime_metrics_interval(), None);
        }
    }

    #[test]
    fn wire_runtime_rejects_authoring_case_twins() {
        let mut value = serde_json::to_value(Runtime::default()).expect("serialize default");
        for (snake, camel) in [
            ("workers_min", "workersMin"),
            ("worker_groups", "workerGroups"),
        ] {
            let mut aliased = value.clone();
            let field = aliased.as_object_mut().unwrap().remove(snake).unwrap();
            aliased[camel] = field;
            let error = serde_json::from_value::<Runtime>(aliased).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains(&format!("unknown field `{camel}`")),
                "{error}"
            );
        }
        // The protocol-v2 boundary still accepts both spellings through its
        // schema-driven normalization (the core crate's benchmark-run schema suite
        // direct-request coverage); only the typed DTO is single-spelling.
        value
            .as_object_mut()
            .unwrap()
            .insert("workersMax".into(), serde_json::json!(2));
        assert!(serde_json::from_value::<Runtime>(value).is_err());
    }

    #[test]
    fn wire_runtime_requires_materialized_fields_and_explicit_nulls() {
        let value = serde_json::to_value(Runtime::default()).expect("serialize default");
        serde_json::from_value::<Runtime>(value.clone()).expect("full wire runtime decodes");
        assert_eq!(value["workers"], serde_json::Value::Null);
        for field in ["workers", "workers_min", "worker_groups", "ui"] {
            let mut missing = value.clone();
            missing.as_object_mut().unwrap().remove(field);
            let error = serde_json::from_value::<Runtime>(missing).unwrap_err();
            assert!(error.to_string().contains(field), "{field}: {error}");
        }
    }

    #[test]
    fn true_unknown_runtime_fields_still_fail_closed() {
        for document in [
            serde_json::json!({"workerCount": 2}),
            // `workersMax` stays rejected in both spellings: the runner schema
            // deliberately omits the maximum.
            serde_json::json!({"workers_max": 2, "workersMax": 2}),
        ] {
            let error = serde_json::from_value::<Runtime>(document)
                .expect_err("unadvertised runtime keys must be rejected");
            assert!(error.to_string().contains("unknown field"), "{error}");
        }
        let error = serde_json::from_value::<Runtime>(serde_json::json!({"workersMax": 2}))
            .expect_err("workersMax alone must be rejected");
        assert!(error.to_string().contains("unknown field"), "{error}");
    }

    #[test]
    fn serialization_stays_snake_case_under_the_null_and_omission_contract() {
        let unset = serde_json::to_value(Runtime::default()).expect("serialize default");
        let object = unset.as_object().expect("runtime is an object");
        assert_eq!(object.get("workers"), Some(&serde_json::Value::Null));
        assert_eq!(object.get("workers_min"), Some(&serde_json::Value::Null));
        assert!(
            !object.contains_key("workers_max"),
            "workers_max is omitted when unset: {unset}"
        );
        for camel in ["workersMin", "workerGroups", "workersMax"] {
            assert!(
                !object.contains_key(camel),
                "serialization never emits camelCase `{camel}`: {unset}"
            );
        }

        let set = serde_json::to_value(Runtime {
            workers: Some(2),
            workers_min: Some(1),
            workers_max: Some(4),
            ..Runtime::default()
        })
        .expect("serialize populated");
        assert_eq!(set["workers"], serde_json::json!(2));
        assert_eq!(set["workers_min"], serde_json::json!(1));
        assert_eq!(set["workers_max"], serde_json::json!(4));
    }
}
