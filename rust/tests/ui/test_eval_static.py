# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Static contracts for the eval observatory page (crates/aiperf/assets/eval/).

These mirror the operator-UI static suites (security, responsive,
accessibility) for the eval page: no external network references, import-map
integrity against the shared vendored runtime, the reduced-motion and
forced-colors accessibility rules, the single aggregated polite live region,
and the design-token table pinned as design inputs (browser-side contrast
validation is a separate harness; this module pins the inputs it validates).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EVAL_ROOT = _REPO_ROOT / "crates" / "aiperf" / "assets" / "eval"
_DASHBOARD_VENDOR = _REPO_ROOT / "crates" / "aiperf" / "assets" / "dashboard" / "vendor"
_INDEX_HTML = _EVAL_ROOT / "index.html"
_STYLE_CSS = _EVAL_ROOT / "style.css"
_OVERVIEW_CSS = _EVAL_ROOT / "components" / "overview.css"
_WORKBENCH_CSS = _EVAL_ROOT / "components" / "workbench.css"
_APP_JS = _EVAL_ROOT / "app.js"

_JS_EXTENSIONS = {".js", ".mjs"}
_CSS_EXTENSIONS = {".css"}

_REMOTE_URL_RE = re.compile(r"(?:https?:)?//[a-z0-9.-]+\.[a-z]{2,}", re.IGNORECASE)
_DYNAMIC_CODE_RE = re.compile(r"\b(?:eval\s*\(|new\s+Function\b)")
_RAW_HTML_SINK_RE = re.compile(
    r"(?:\.(?:innerHTML|outerHTML)\s*=|\binsertAdjacentHTML\s*\(|\bdangerouslySetInnerHTML\s*=)"
)
_INLINE_HANDLER_RE = re.compile(
    r"\bon(?:click|keydown|keyup|input|change|load|error)\s*=", re.IGNORECASE
)
_IMPORTMAP_RE = re.compile(
    r"<script\s+type=[\"']importmap[\"']\s*>\s*(?P<json>.*?)\s*</script>",
    re.DOTALL,
)
_IMPORT_FROM_RE = re.compile(
    r"\b(?:import|export)\b[\s\S]*?\bfrom\s*([\"'])(?P<specifier>[^\"']+)\1",
    re.MULTILINE,
)
_SIDE_EFFECT_IMPORT_RE = re.compile(r"\bimport\s*([\"'])(?P<specifier>[^\"']+)\1")
_DYNAMIC_IMPORT_RE = re.compile(r"\bimport\s*\(\s*([\"'])(?P<specifier>[^\"']+)\1\s*\)")

# The import-map specifiers the page resolves through its serving layer.
_IMPORT_MAP_SPECIFIERS = {"preact", "preact/hooks", "htm/preact", "@preact/signals"}


def _eval_files(suffixes: set[str]) -> list[Path]:
    return sorted(
        path
        for path in _EVAL_ROOT.rglob("*")
        if path.is_file() and path.suffix in suffixes
    )


def _strip_js_comments(src: str) -> str:
    without_block = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    return re.sub(r"(^|\s)//[^\n]*", r"\1", without_block)


def _strip_css_comments(src: str) -> str:
    return re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)


# Namespace identifiers are URIs but never fetched: every inline SVG data-URI
# (the plane's noise texture) must declare the SVG namespace to render.
_NEVER_FETCHED_URIS = {"http://www.w3.org"}


def test_no_external_network_references() -> None:
    """The page must render fully offline: no CDN, font, or analytics URLs.

    Raw scan (comments included): a URL in a comment is harmless to the
    browser but still worth flagging here rather than teaching the check to
    parse around string literals. The SVG XML namespace identifier is
    allowlisted: it names the vocabulary, no request is ever made for it."""
    offenders: list[str] = []
    for path in [*_eval_files(_JS_EXTENSIONS | _CSS_EXTENSIONS), _INDEX_HTML]:
        for match in _REMOTE_URL_RE.finditer(path.read_text()):
            if match.group(0) in _NEVER_FETCHED_URIS:
                continue
            offenders.append(f"{path.relative_to(_EVAL_ROOT)}: {match.group(0)}")
    assert offenders == []


def test_no_dynamic_code_or_raw_html_sinks() -> None:
    """Payload text is untrusted; the render path never interprets it."""
    for path in _eval_files(_JS_EXTENSIONS):
        src = _strip_js_comments(path.read_text())
        assert not _DYNAMIC_CODE_RE.search(src), path.name
        assert not _RAW_HTML_SINK_RE.search(src), path.name


def test_index_html_has_no_inline_event_handlers() -> None:
    """CSP-friendliness: behavior attaches from modules, not attributes."""
    assert not _INLINE_HANDLER_RE.search(_INDEX_HTML.read_text())


def test_import_map_pins_only_local_vendor_urls_and_they_exist() -> None:
    """The import map must resolve to the same pinned vendor bytes the
    serving layer maps ./vendor/* to (crates/aiperf/assets/dashboard/vendor/)."""
    match = _IMPORTMAP_RE.search(_INDEX_HTML.read_text())
    assert match, "index.html lost its import map"
    imports = json.loads(match.group("json"))["imports"]
    assert set(imports) == _IMPORT_MAP_SPECIFIERS
    for specifier, url in imports.items():
        assert url.startswith("./vendor/"), (
            f"{specifier} -> {url} is not a local vendor URL"
        )
        vendored = _DASHBOARD_VENDOR / url.removeprefix("./vendor/")
        assert vendored.is_file(), (
            f"{specifier} -> {url} has no pinned bytes at {vendored}"
        )


def test_relative_imports_resolve_and_bare_imports_are_import_mapped() -> None:
    """No dangling module specifier may hide behind the offline server."""
    for path in _eval_files(_JS_EXTENSIONS):
        src = path.read_text()
        specifiers = [
            m.group("specifier")
            for pattern in (_IMPORT_FROM_RE, _SIDE_EFFECT_IMPORT_RE, _DYNAMIC_IMPORT_RE)
            for m in pattern.finditer(src)
        ]
        for specifier in specifiers:
            if specifier.startswith("."):
                target = (path.parent / specifier).resolve()
                assert target.is_file(), f"{path.name}: unresolved import {specifier}"
            else:
                assert specifier in _IMPORT_MAP_SPECIFIERS, (
                    f"{path.name}: bare import {specifier!r} is not in the import map"
                )


def test_reduced_motion_rule_and_no_animation_outside_it() -> None:
    """No per-event motion: zero keyframes/transitions anywhere, and the
    reduced-motion guard stays as a defense for anything future-added."""
    style = _STYLE_CSS.read_text()
    assert "prefers-reduced-motion: reduce" in style
    for path in _eval_files(_CSS_EXTENSIONS):
        src = _strip_css_comments(path.read_text())
        guardless = re.sub(
            r"@media\s*\([^)]*prefers-reduced-motion[^)]*\)\s*\{.*?\n\}",
            "",
            src,
            flags=re.DOTALL,
        )
        assert "@keyframes" not in guardless, path.name
        assert not re.search(r"\btransition\s*:", guardless), path.name
        assert not re.search(r"\banimation\s*:", guardless), path.name


def test_forced_colors_fallbacks_present() -> None:
    """Charts and selection outlines keep system-color fallbacks."""
    assert "forced-colors: active" in _OVERVIEW_CSS.read_text()
    assert "forced-colors: active" in _WORKBENCH_CSS.read_text()


def test_single_aggregated_polite_live_region() -> None:
    """Screen-reader updates aggregate in one throttled polite region; a
    per-event live region is not allowed."""
    app = _APP_JS.read_text()
    assert 'aria-live="polite"' in app
    assert 'id="live-status"' in app
    for path in _eval_files(_JS_EXTENSIONS):
        if path == _APP_JS:
            continue
        # Attribute usage (`aria-live=`) only; prose mentioning the concept in
        # a doc comment is not a second live region.
        assert "aria-live=" not in path.read_text(), (
            f"per-event live region in {path.name}"
        )
    # The announcer writes to the shared region rather than creating its own.
    workbench = (_EVAL_ROOT / "components" / "workbench.js").read_text()
    assert "getElementById('live-status')" in workbench


def test_keyboard_focus_contract_in_source() -> None:
    """Focus and selection are visible states, not hover-only affordances.

    Focus lives in ONE product-wide rule in style.css (a restyled button has
    no UA ring to fall back on, so a per-component rule would leak stops);
    --focus is the selection hue in both themes."""
    style_css = _STYLE_CSS.read_text()
    assert ":focus-visible" in style_css
    assert "outline: 2px solid var(--focus)" in style_css
    for selector in (":root", '[data-theme="dark"]'):
        assert "focus" in _theme_tokens(style_css, selector), selector
    overview_css = _OVERVIEW_CSS.read_text()
    assert ".lane-label.selected" in overview_css
    assert ".task-table tr.selected" in overview_css


def test_status_tones_are_separate_from_entity_colors() -> None:
    """Status and entity color families are distinct token sets; every state
    also carries an icon + label (asserted at runtime by the browser harness)."""
    overview_css = _OVERVIEW_CSS.read_text()
    for token in (
        "--status-ok",
        "--status-fail",
        "--status-warn",
        "--status-info",
        "--status-muted",
    ):
        assert token in overview_css
    for token in ("--entity-2", "--entity-3"):
        assert token in overview_css
    for cls in (".tone-ok", ".tone-fail", ".tone-warn", ".tone-info", ".tone-muted"):
        assert cls in overview_css


def _theme_tokens(css: str, selector: str) -> dict[str, str]:
    match = re.search(rf"{re.escape(selector)}\s*\{{(?P<body>[^}}]*)\}}", css)
    assert match, f"{selector} block missing"
    return dict(
        re.findall(
            r"--(?P<name>[a-z0-9-]+)\s*:\s*(?P<value>#[0-9a-fA-F]{6})\s*;",
            match.group("body"),
        )
    )


def test_palette_tokens_match_the_design_inputs() -> None:
    """Pins the shipped palette against its design inputs.

    The values are the dark-first ops console palette (near-black navy plane,
    hairline borders, blue interactions, mint/coral/amber status accents) that
    ``crates/aiperf/assets/eval/style.css`` declares as its single token
    owner. Browser-side contrast validation of every text/graphical pair
    against both surfaces is a separate harness; this pins the inputs it
    validates."""
    light = _theme_tokens(_STYLE_CSS.read_text(), ":root")
    dark = _theme_tokens(_STYLE_CSS.read_text(), '[data-theme="dark"]')
    expected_light = {
        "plane": "#f9f9f7",
        "surface": "#ffffff",
        "text": "#19263b",
        "text-secondary": "#47576b",
        "selection": "#255fb0",
        "series-secondary": "#0e7d8a",
    }
    expected_dark = {
        "plane": "#0d1119",
        "surface": "#151d29",
        "text": "#e7edf6",
        "text-secondary": "#a6b6cb",
        "selection": "#91baff",
        "series-secondary": "#22d3ee",
    }
    for name, value in expected_light.items():
        assert light.get(name) == value, f"light --{name}: {light.get(name)} != {value}"
    for name, value in expected_dark.items():
        assert dark.get(name) == value, f"dark --{name}: {dark.get(name)} != {value}"


def test_type_scale_and_hit_height_tokens() -> None:
    """The 11/12/13/16/30px type scale and at least 32px control hit height."""
    style = _STYLE_CSS.read_text()
    for decl in (
        "--fs-micro: 11px",
        "--fs-meta: 12px",
        "--fs-body: 13px",
        "--fs-title: 16px",
        "--fs-display: 30px",
    ):
        assert decl in style
    assert "min-height: 32px" in style


def test_bundled_fixtures_are_well_formed_observe_payloads() -> None:
    """The fixtures drive the store's real apply path offline; a malformed
    fixture would silently render the empty state in browser runs."""
    snapshot = json.loads(
        (_EVAL_ROOT / "fixtures" / "sample-snapshot.json").read_text()
    )
    assert snapshot["schema"] == "aiperf.eval.observe/1"
    assert snapshot["run"]["run_id"]
    assert isinstance(snapshot["repetitions"], list) and snapshot["repetitions"]
    events_path = _EVAL_ROOT / "fixtures" / "sample-events.jsonl"
    lines = [ln for ln in events_path.read_text().splitlines() if ln.strip()]
    assert lines, "sample-events.jsonl is empty"
    for line in lines:
        envelope = json.loads(line)
        assert envelope["schema"] == "aiperf.eval.observe/1"
        assert envelope["run_id"] == snapshot["run"]["run_id"]
        assert "entity_id" in envelope and "kind" in envelope


def test_eval_fixture_loading_uses_the_store_apply_path() -> None:
    """Both offline loaders feed applySnapshot/applyEnvelope — the same code
    path a live client uses — rather than rendering fixture data directly."""
    overview = (_EVAL_ROOT / "components" / "overview.js").read_text()
    assert "applySnapshot(snap)" in overview
    assert "applyEnvelope(JSON.parse(trimmed))" in overview
    dev_fixtures = (
        _EVAL_ROOT / "components" / "workbench" / "dev-fixtures.js"
    ).read_text()
    assert "applySnapshot(snap)" in dev_fixtures
    assert "applyEnvelope(JSON.parse(trimmed))" in dev_fixtures
    # The dev loader stays opt-in behind ?dev=fixtures.
    workbench = (_EVAL_ROOT / "components" / "workbench.js").read_text()
    assert "dev=fixtures" in workbench


def test_detached_trajectory_evidence_is_labelled_producer_attested() -> None:
    """The detached push edge's trajectory evidence is producer-attested (the
    serving edge re-verifies the package digest, never the raw trajectory's
    seal): the row page carries an explicit attestation field and the
    verification tab's seal wording splits on it, so producer-attested
    content never renders the local edge's custody-verified phrasing."""
    verification = (
        _EVAL_ROOT / "components" / "workbench" / "verification.js"
    ).read_text()
    assert "producer_attested" in verification, (
        "the seal fact splits on the served page's attestation field"
    )
    assert "the trajectory digest and count verified" in verification, (
        "the custody edge keeps its locally verified phrasing"
    )
    assert "producer-attested at the detached mint" in verification, (
        "the detached edge's phrasing is producer-attested"
    )
    overview = (_EVAL_ROOT / "components" / "overview.js").read_text()
    assert "snap.run?.deployment != null" in overview, (
        "the evidence permission line splits on the deployment identity"
    )
    assert "Producer-attested trajectory evidence" in overview


def test_truncated_payloads_expand_through_published_payload_references() -> None:
    """The truncated-preview expansion journey: the serving edges publish a
    per-payload `seq:role` reference for over-preview full payloads
    (trajectory_payloads), the verification tab looks the reference up for
    the row's payload, and a truncated preview without a published reference
    says so instead of promising one."""
    verification = (
        _EVAL_ROOT / "components" / "workbench" / "verification.js"
    ).read_text()
    assert "payloadRefFor" in verification and "trajectory_payloads" in verification, (
        "truncated previews resolve their per-payload reference from the fold"
    )
    assert (
        "no" in verification and "full-content reference was published" in verification
    ), "a truncated preview without a published reference is honest about it"
    store = (_EVAL_ROOT / "lib" / "store.js").read_text()
    assert "trajectory_payloads" in store, "the store folds per-payload references"


def test_phase_end_capture_evidence_is_labelled_and_never_live() -> None:
    """Phase-end capture (an external agent's retained transcript) is a
    validated artifact, never live telemetry: the store folds the reference
    key, the publication carrier folds without displacing the trial's
    terminal row, and the evidence/artifacts rows are labelled as phase-end
    capture."""
    store = (_EVAL_ROOT / "lib" / "store.js").read_text()
    assert "'external_transcript'" in store, (
        "the store folds the external_transcript reference key"
    )
    assert "trial_evidence_published" in store, "the publication carrier is recognized"
    verification = (
        _EVAL_ROOT / "components" / "workbench" / "verification.js"
    ).read_text()
    assert "phase-end capture" in verification
    assert "never live telemetry" in verification
    metadata = (_EVAL_ROOT / "components" / "workbench" / "metadata.js").read_text()
    assert "phase-end capture" in metadata, (
        "the artifacts tab labels the phase-end capture rows"
    )


def test_no_root_absolute_serving_routes_in_eval_js() -> None:
    """Every API, navigation and WebSocket route resolves against the page's
    serving base (``lib/base.js``), so a gateway that serves the observatory
    under a path prefix keeps it. A root-absolute ``/api/...`` or ``/eval/...``
    literal would escape the prefix and hit the gateway itself."""
    root_absolute = re.compile(r"""['"`]/(?:api|eval)/""")
    offenders: list[str] = []
    for path in _eval_files(_JS_EXTENSIONS):
        source = _strip_js_comments(path.read_text(encoding="utf-8"))
        for match in root_absolute.finditer(source):
            line = source.count("\n", 0, match.start()) + 1
            offenders.append(f"{path.relative_to(_EVAL_ROOT)}:{line}: {match.group(0)}")
    assert not offenders, (
        "root-absolute serving routes escape a path prefix:\n" + "\n".join(offenders)
    )
