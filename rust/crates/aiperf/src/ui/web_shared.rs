// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The transport-generic serving stack of the eval live web dashboard, factored out of the
//! loopback eval-observation server (the command host's `eval::web`) so the
//! detached cluster results server serves the SAME surface:
//!
//! - [`EVAL_ASSETS`]: the explicit compile-time [`include_bytes!`] asset map —
//!   a serving edge never derives a filesystem path from a browser request,
//!   and the `vendor/*` entries alias the dashboard's pinned vendored bytes
//!   (no duplicated vendored files).
//! - [`content_security_policy_with_connect`]: the restrictive CSP riding every
//!   response, whose `connect-src` is the origin set the bound address admits,
//!   with the embedded index page's inline import map allowlisted by its exact
//!   SHA-256 computed from the embedded bytes.
//! - [`origin_allowed`]: the exact-match WebSocket `Origin` admission guard
//!   (the foreign-origin hijacking defense); anything outside the admitted set
//!   fails closed. The `Host` guard is the bind's own rule
//!   (the command host's `WebBind::admits_authority`), which a wildcard bind
//!   cannot express as a fixed list.
//! - [`event_frame`], [`gap_notice_frames`], [`resync_frame`]: the versioned
//!   read protocol's wire framing (`event`, `gap_notice`, `resync_required`),
//!   each frame bounded by the contract's event-frame limit.
//!
//! Everything here is deployment-neutral: the projector, the drain, the
//! journal repair machinery, and the evidence custody stay with the serving
//! edge that owns them; only the serving surface every edge must reproduce
//! exactly lives here.

use aiperf_eval::model::observe::bounds;
use aiperf_eval::model::observe::envelope::ObservationEnvelope;
use aiperf_eval::model::observe::error::{ObserveError, ResyncReason};
use aiperf_eval::model::observe::snapshot::GapNotice;
use anyhow::anyhow;
use base64::Engine as _;
use hyper::Request;
use hyper::body::Incoming;
use hyper::header::{HeaderValue, ORIGIN};
use tracing::warn;

/// One embedded eval-browser asset. The map is explicit and compile-time:
/// the server never derives a filesystem path from a browser request.
pub struct EvalAsset {
    pub path: &'static str,
    pub content_type: &'static str,
    pub bytes: &'static [u8],
}

pub const JAVASCRIPT: &str = "application/javascript; charset=utf-8";
pub const CSS: &str = "text/css; charset=utf-8";
pub const HTML: &str = "text/html; charset=utf-8";
pub const JSON: &str = "application/json";
const JSONL: &str = "application/x-ndjson";

/// The embedded index page; its inline import map is hashed into the CSP.
const INDEX_HTML: &[u8] = include_bytes!("../../assets/eval/index.html");

/// The eval browser asset map. The
/// `vendor/*` URLs serve the SAME pinned bytes as
/// the embedded dashboard vendor assets (the vendor UI deps
/// MANIFEST) — no vendor bytes are duplicated under `assets/eval/`.
pub const EVAL_ASSETS: &[EvalAsset] = &[
    EvalAsset {
        path: "index.html",
        content_type: HTML,
        bytes: INDEX_HTML,
    },
    EvalAsset {
        path: "app.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/eval/app.js"),
    },
    EvalAsset {
        path: "style.css",
        content_type: CSS,
        bytes: include_bytes!("../../assets/eval/style.css"),
    },
    EvalAsset {
        path: "lib/base.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/eval/lib/base.js"),
    },
    EvalAsset {
        path: "lib/client.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/eval/lib/client.js"),
    },
    EvalAsset {
        path: "lib/store.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/eval/lib/store.js"),
    },
    EvalAsset {
        path: "components/overview.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/eval/components/overview.js"),
    },
    EvalAsset {
        path: "components/overview.css",
        content_type: CSS,
        bytes: include_bytes!("../../assets/eval/components/overview.css"),
    },
    EvalAsset {
        path: "components/ribbon.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/eval/components/ribbon.js"),
    },
    EvalAsset {
        path: "components/task-table.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/eval/components/task-table.js"),
    },
    EvalAsset {
        path: "components/workbench.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/eval/components/workbench.js"),
    },
    EvalAsset {
        path: "components/workbench.css",
        content_type: CSS,
        bytes: include_bytes!("../../assets/eval/components/workbench.css"),
    },
    EvalAsset {
        path: "components/workbench/clock.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/eval/components/workbench/clock.js"),
    },
    EvalAsset {
        path: "components/workbench/deeplink.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/eval/components/workbench/deeplink.js"),
    },
    EvalAsset {
        path: "components/workbench/derive.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/eval/components/workbench/derive.js"),
    },
    EvalAsset {
        path: "components/workbench/dev-fixtures.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/eval/components/workbench/dev-fixtures.js"),
    },
    EvalAsset {
        path: "components/workbench/metadata.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/eval/components/workbench/metadata.js"),
    },
    EvalAsset {
        path: "components/workbench/observation-log.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/eval/components/workbench/observation-log.js"),
    },
    EvalAsset {
        path: "components/workbench/timeline.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/eval/components/workbench/timeline.js"),
    },
    EvalAsset {
        path: "components/workbench/transcript.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/eval/components/workbench/transcript.js"),
    },
    EvalAsset {
        path: "components/workbench/verification.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/eval/components/workbench/verification.js"),
    },
    EvalAsset {
        path: "fixtures/sample-snapshot.json",
        content_type: JSON,
        bytes: include_bytes!("../../assets/eval/fixtures/sample-snapshot.json"),
    },
    EvalAsset {
        path: "fixtures/sample-events.jsonl",
        content_type: JSONL,
        bytes: include_bytes!("../../assets/eval/fixtures/sample-events.jsonl"),
    },
    // The detached edge's session handoff: the only unauthenticated
    // eval-observation surface (see kube::roles::eval_observe's page route).
    // `login.html` carries no inline script (the CSP's script-src is 'self'
    // plus the app's hashed import map only), so its logic is a same-origin
    // module.
    EvalAsset {
        path: "login.html",
        content_type: HTML,
        bytes: include_bytes!("../../assets/eval/login.html"),
    },
    EvalAsset {
        path: "login.js",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/eval/login.js"),
    },
    // The vendor URLs resolve to the dashboard's pinned vendored bytes.
    EvalAsset {
        path: "vendor/preact.mjs",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/dashboard/vendor/preact.mjs"),
    },
    EvalAsset {
        path: "vendor/preact-hooks.mjs",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/dashboard/vendor/preact-hooks.mjs"),
    },
    EvalAsset {
        path: "vendor/htm.mjs",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/dashboard/vendor/htm.mjs"),
    },
    EvalAsset {
        path: "vendor/htm-preact.mjs",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/dashboard/vendor/htm-preact.mjs"),
    },
    EvalAsset {
        path: "vendor/signals.mjs",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/dashboard/vendor/signals.mjs"),
    },
    EvalAsset {
        path: "vendor/signals-core.mjs",
        content_type: JAVASCRIPT,
        bytes: include_bytes!("../../assets/dashboard/vendor/signals-core.mjs"),
    },
];

/// The restrictive CSP on every response: same-origin everything, WebSocket only to the same loopback
/// origin, no framing, no base-tag override. The eval `index.html` carries
/// one inline `<script type="importmap">`; it is allowlisted by its exact
/// SHA-256 (computed from the embedded bytes) rather than `unsafe-inline` for
/// scripts. Inline `style=` attributes (used by the ribbon/timeline layout)
/// require `style-src 'unsafe-inline'`; no external or inline `<style>`/`<script>`
/// content beyond the hashed import map is permitted.
/// The same CSP with an explicit `connect-src` origin set beyond `'self'`.
/// The detached cluster edge serves one page from an origin it cannot know
/// statically (a Service name, an ingress host, a port-forward), so it derives
/// the WebSocket origins from the request's own validated `Host` rather than
/// embedding loopback constants. `'self'` always remains; `connect` carries
/// only the additional exact origins.
pub fn content_security_policy_with_connect(connect: &[String]) -> anyhow::Result<HeaderValue> {
    let script_src = match importmap_sha256() {
        Some(hash) => format!("script-src 'self' 'sha256-{hash}'"),
        // The import map is a fixed embedded asset; if it ever stops parsing,
        // fall back to strict 'self' (the page loses its import map and the
        // failure is loud in the browser console, never silently insecure).
        None => "script-src 'self'".to_owned(),
    };
    let connect_src = if connect.is_empty() {
        "connect-src 'self'".to_owned()
    } else {
        format!("connect-src 'self' {}", connect.join(" "))
    };
    let value = format!(
        "default-src 'self'; {script_src}; style-src 'self' 'unsafe-inline'; \
         {connect_src}; \
         img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'"
    );
    HeaderValue::from_str(&value)
        .map_err(|err| anyhow!("the computed content-security-policy is not a header value: {err}"))
}

/// The base64 SHA-256 of the embedded index page's inline import-map script
/// body, exactly as served (CSP hash sources are byte-exact).
fn importmap_sha256() -> Option<String> {
    use sha2::Digest as _;
    const OPEN: &str = "<script type=\"importmap\">";
    let html = std::str::from_utf8(INDEX_HTML).ok()?;
    let start = html.find(OPEN)? + OPEN.len();
    let end = html[start..].find("</script>")? + start;
    let digest = sha2::Sha256::digest(html.as_bytes().get(start..end)?);
    Some(base64::engine::general_purpose::STANDARD.encode(digest))
}

/// Whether the WebSocket request's `Origin` header exactly matches one of the
/// admitted origins (foreign-origin WebSocket hijacking guard; an absent
/// origin is refused — browsers always send one).
pub fn origin_allowed(origins: &[String], request: &Request<Incoming>) -> bool {
    request
        .headers()
        .get(ORIGIN)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|origin| origins.iter().any(|allowed| allowed == origin))
}

/// One serialized `{"frame":"event","envelope":...}` wire frame. The
/// contract's bound covers the wire frame, wrapper included: the envelope's
/// own 64 KiB bound leaves the wrapper unbudgeted, and the per-client
/// unsent budget math (frames × the bound) assumes the wrapped frame fits.
/// An envelope that alone fits but whose frame exceeds the bound is the
/// oversize case the callers' drop/resync paths exist for.
pub fn event_frame(envelope: &ObservationEnvelope) -> Result<String, ObserveError> {
    let encoded = envelope.encode()?;
    let mut frame = String::with_capacity(encoded.len() + 32);
    frame.push_str("{\"frame\":\"event\",\"envelope\":");
    frame.push_str(&encoded);
    frame.push('}');
    if frame.len() > bounds::MAX_EVENT_FRAME_BYTES {
        return Err(ObserveError::Oversize {
            what: "event frame",
            limit: bounds::MAX_EVENT_FRAME_BYTES,
            actual: frame.len(),
        });
    }
    Ok(frame)
}

/// One or more serialized `{"frame":"gap_notice","notices":[…]}` wire
/// frames (client.js `onGaps`), each within the contract's event-frame
/// bound. A notice that alone exceeds the bound is dropped (warned), never
/// split or partially sent; the recorded gap stays on the projection and
/// rides the next snapshot's coalesced presentation.
pub fn gap_notice_frames(notices: &[GapNotice]) -> Vec<String> {
    const PREFIX: &str = "{\"frame\":\"gap_notice\",\"notices\":[";
    let mut frames = Vec::new();
    let mut current = String::new();
    for notice in notices {
        let encoded = match serde_json::to_string(notice) {
            Ok(encoded) => encoded,
            Err(err) => {
                // Serialization of the typed notice is total in practice; a
                // failure drops the frame, never emits a partial one.
                warn!(%err, "dropping an unserializable gap notice");
                continue;
            }
        };
        if encoded.len() + PREFIX.len() + 2 > bounds::MAX_EVENT_FRAME_BYTES {
            warn!("dropping an over-bound gap notice");
            continue;
        }
        if !current.is_empty()
            && current.len() + 1 + encoded.len() + 2 > bounds::MAX_EVENT_FRAME_BYTES
        {
            current.push_str("]}");
            frames.push(std::mem::take(&mut current));
        }
        if current.is_empty() {
            current.push_str(PREFIX);
        } else {
            current.push(',');
        }
        current.push_str(&encoded);
    }
    if !current.is_empty() {
        current.push_str("]}");
        frames.push(current);
    }
    frames
}

/// One serialized `{"frame":"resync_required","reason":...}` wire frame.
pub fn resync_frame(reason: ResyncReason) -> String {
    format!(
        "{{\"frame\":\"resync_required\",\"reason\":\"{}\"}}",
        resync_reason_kind(reason)
    )
}

/// The contract's stable reason token for a `resync_required` (the WS frame
/// and the HTTP typed error carry the same vocabulary).
pub fn resync_reason_kind(reason: ResyncReason) -> &'static str {
    match reason {
        ResyncReason::WindowEvicted => "window_evicted",
        ResyncReason::EpochChanged => "epoch_changed",
        ResyncReason::RunMismatch => "run_mismatch",
        ResyncReason::QueryChanged => "query_changed",
        ResyncReason::JournalRepaired => "journal_repaired",
    }
}
