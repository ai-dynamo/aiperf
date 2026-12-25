#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regenerate oracle-derived expectations for the template-endpoint contract fixtures.

The fixture corpus at ``crates/core/tests/endpoints/fixtures/template_contract.json`` pins the
template endpoint's Jinja-compatible surface to the pinned Python oracle
(ai-dynamo/aiperf @ 30e1005d693c45a35c1987f4c06639f3876c97bd). This tool replicates the
oracle's render semantics with the oracle-locked toolchain and captures the expected
outcome of every case:

- ``jinja2.Environment(autoescape=True).from_string(body)`` — oracle
  ``src/aiperf/endpoints/template_endpoint.py:63``
- the template variable surface — ``template_endpoint.py:99-133`` with named-content
  grouping from ``src/aiperf/endpoints/base_endpoint.py:611-619``
- ``orjson.loads(rendered)`` then extra-fields and ``turn.extra_body`` merges —
  ``template_endpoint.py:135-150`` (non-legacy ``endpoint.template`` selection merges all
  of ``endpoint.extra``, :78-81)

The oracle itself is never imported; fidelity rests on the cited lines, which the parity
gate re-verifies against the live oracle. The toolchain is asserted against the oracle's
``uv.lock`` pins so a toolchain bump forces a conscious regeneration.

Usage (from the repository root, bytecode writes disabled per oracle-pin policy):

    PYTHONDONTWRITEBYTECODE=1 <oracle-root>/python \
        tools/generate_template_contract_fixtures.py          # rewrite expectations
    ... generate_template_contract_fixtures.py --check        # verify only, exit 1 on drift
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import jinja2
import orjson

ORACLE_PIN = "30e1005d693c45a35c1987f4c06639f3876c97bd"
PINNED_TOOLCHAIN = {"jinja2": "3.1.6", "markupsafe": "3.0.3", "orjson": "3.11.9"}
FIXTURE_PATH = (
    Path(__file__).resolve().parent.parent
    / "crates/core/tests/endpoints/fixtures/template_contract.json"
)

MEDIA_KINDS = ("texts", "images", "audios", "videos")


def check_toolchain() -> None:
    have = {
        "jinja2": jinja2.__version__,
        "markupsafe": importlib.metadata.version("markupsafe"),
        "orjson": orjson.__version__,
    }
    drift = {
        name: (have[name], want)
        for name, want in PINNED_TOOLCHAIN.items()
        if have[name] != want
    }
    if drift:
        details = ", ".join(
            f"{name} {got} != pinned {want}" for name, (got, want) in drift.items()
        )
        raise SystemExit(
            f"toolchain drift from the oracle's uv.lock pins: {details}. "
            "Regenerate with the oracle-locked toolchain or update the pin deliberately."
        )


def media(spec: dict) -> SimpleNamespace:
    return SimpleNamespace(
        name=spec.get("name") or "", contents=list(spec.get("contents") or [])
    )


def turn(spec: dict) -> SimpleNamespace:
    """Attribute-accessible stand-in for the oracle's pydantic ``Turn``.

    Jinja2 resolves ``turn.model`` via getattr; the stand-in carries exactly the fields
    the corpus exercises, spelled as the oracle's Turn spells them.
    """
    return SimpleNamespace(
        model=spec.get("model"),
        role=spec.get("role"),
        max_tokens=spec.get("max_tokens"),
        **{kind: [media(item) for item in spec.get(kind, [])] for kind in MEDIA_KINDS},
        extra_body=spec.get("turn_extra"),
    )


def extract_named_contents(items: list) -> tuple[list, dict]:
    """Oracle ``BaseEndpoint.extract_named_contents`` (base_endpoint.py:611-619)."""
    all_contents: list = []
    by_name: dict = {}
    for item in items:
        if not item.contents:
            continue
        all_contents.extend(item.contents)
        if item.name:
            by_name.setdefault(item.name, []).extend(item.contents)
    return all_contents, by_name


def oracle_variables(variables: dict) -> dict:
    """The template variable surface, per template_endpoint.py:99-133."""
    turns = [turn(spec) for spec in variables.get("prior_turns", [])]
    turns.append(turn(variables))
    current = turns[-1]
    texts, texts_by_name = extract_named_contents(current.texts)
    images, images_by_name = extract_named_contents(current.images)
    audios, audios_by_name = extract_named_contents(current.audios)
    videos, videos_by_name = extract_named_contents(current.videos)
    queries = texts_by_name.get("query", [])
    passages = texts_by_name.get("passages") or texts_by_name.get("passage", [])
    stream = bool(variables.get("stream", False))
    request_info = SimpleNamespace(
        model_endpoint=SimpleNamespace(
            primary_model_name=variables.get("primary_model", "primary-model"),
            endpoint=SimpleNamespace(streaming=stream),
        ),
        turns=turns,
    )
    return {
        "texts": texts or [],
        "images": images or [],
        "audios": audios or [],
        "videos": videos or [],
        "text": texts[0] if texts else None,
        "image": images[0] if images else None,
        "audio": audios[0] if audios else None,
        "video": videos[0] if videos else None,
        "queries": queries or [],
        "passages": passages or [],
        "query": queries[0] if queries else None,
        "passage": passages[0] if passages else None,
        "texts_by_name": texts_by_name or {},
        "images_by_name": images_by_name or {},
        "audios_by_name": audios_by_name or {},
        "videos_by_name": videos_by_name or {},
        "model": current.model or request_info.model_endpoint.primary_model_name,
        "max_tokens": current.max_tokens,
        "role": current.role,
        "turn": current,
        "turns": turns,
        "request_info": request_info,
        "stream": stream,
    }


def render_case(case: dict) -> dict:
    """Capture the oracle outcome for one case (template_endpoint.py:63,135-150)."""
    variables = case.get("variables", {})
    environment = jinja2.Environment(autoescape=True)
    try:
        template = environment.from_string(case["template"])
    except jinja2.TemplateError:
        return {"status": "compile_error"}
    try:
        rendered = template.render(**oracle_variables(variables))
    except jinja2.TemplateError:
        return {"status": "render_error"}
    try:
        payload = orjson.loads(rendered)
    except orjson.JSONDecodeError:
        return {"status": "invalid_json", "rendered": rendered}
    extra_fields = dict(variables.get("extra") or {})
    if extra_fields:
        payload.update(extra_fields)
    turn_extra = variables.get("turn_extra")
    if turn_extra:
        payload.update(turn_extra)
    return {"status": "ok", "rendered": rendered, "payload": payload}


def regenerate(fixture: dict) -> dict:
    if fixture["provenance"]["oracle_pin"] != ORACLE_PIN:
        raise SystemExit(
            f"fixture provenance pin {fixture['provenance']['oracle_pin']} does not match "
            f"the pinned oracle {ORACLE_PIN}; re-pin deliberately"
        )
    for case in fixture["cases"]:
        case["expect"] = render_case(case)
    return fixture


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the committed fixtures match regeneration; exit 1 on drift",
    )
    args = parser.parse_args()

    check_toolchain()
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    regenerated = regenerate(fixture)
    serialized = json.dumps(regenerated, indent=2, sort_keys=True) + "\n"

    if args.check:
        if serialized != FIXTURE_PATH.read_text(encoding="utf-8"):
            print(
                f"fixture drift: {FIXTURE_PATH} does not match regeneration",
                file=sys.stderr,
            )
            return 1
        print(
            f"fixtures match oracle-derived regeneration ({len(fixture['cases'])} cases)"
        )
        return 0

    FIXTURE_PATH.write_text(serialized, encoding="utf-8")
    print(f"regenerated {len(fixture['cases'])} cases into {FIXTURE_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
