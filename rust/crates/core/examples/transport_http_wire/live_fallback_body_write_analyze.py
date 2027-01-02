#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gate the live production-fallback witness evidence.

Reads the case tree written by ``live_fallback_body_write_probe.sh`` and checks
every condition the witness owns, without trusting the sender's own summary:

* every case is bound to the run's declared workload: its ``cap`` directory and
  its ``client.log`` ``max_slices`` must equal the provenance budget, and the
  independent oracle must structurally match the declared ``fragments`` and
  ``message_bytes`` (one ``{"role":"user","content":"x" * message_bytes}`` object
  per fragment);
* the sweep contains the witness classes its declared hypothesis implies: a
  non-control case, and for the fallback hypothesis at least one case above the
  default 63-slice budget whose producer representation is ``RequestBody::Wire``
  -- a sweep that never observes a fallback fails;
* the producer's recorded representation matches the declared hypothesis and the
  transport variant follows it (``views`` stays ``views`` on HTTP/1, ``wire``
  becomes ``contiguous``);
* the receiver's exact bytes equal the independent oracle body, under exactly
  one Content-Length frame with no Transfer-Encoding;
* the retained write/writev returns conserve exactly the received byte count,
  EAGAIN was exercised for every body that cannot fit the socket buffers, and no
  other negative return is tolerated.

Exit status 1 on any violation: a printed failure that returned 0 would let a
broken receipt read as a pass.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

DEFAULT_MAX_SLICES = 63
# A body at or above this size cannot fit the socket buffers, so backpressure
# (and therefore an observed EAGAIN) is required for it; a small control body may
# legitimately be accepted whole without one.
EAGAIN_BODY_THRESHOLD = 1 << 20
SOCKET = ("<socket:[", "<TCP:")
CALL = ("writev(", "write(", "sendto(", "sendmsg(", "sendmmsg(")


def parse_calls(path: Path) -> tuple[list[dict], bool]:
    calls: list[dict] = []
    text = path.read_text(errors="replace")
    if "<unfinished" in text or "resumed>" in text:
        return calls, False
    for line in text.splitlines():
        if not any(marker in line for marker in SOCKET):
            continue
        operation = next((name[:-1] for name in CALL if name in line), None)
        if operation is None:
            continue
        tail = line.rsplit("=", 1)
        if len(tail) != 2:
            continue
        value = tail[1].strip().split(" ", 1)[0]
        try:
            returned = int(value)
        except ValueError:
            continue
        eagain = "EAGAIN" in tail[1]
        calls.append(
            {
                "operation": operation,
                "returned": returned,
                "eagain": eagain,
                "unexpected_error": returned < 0 and not eagain,
            }
        )
    return calls, True


def header_values(head: bytes, wanted: str) -> list[str]:
    values: list[str] = []
    for line in head.split(b"\n"):
        line = line.removesuffix(b"\r")
        if b":" not in line:
            continue
        name, _, value = line.partition(b":")
        if name.strip().decode("latin-1").lower() == wanted:
            values.append(value.strip().decode("latin-1"))
    return values


def parse_log(path: Path) -> dict[str, str]:
    """Parse one ``key=value`` per line.

    Line-oriented on purpose: a free-text value (the ``supersedes`` label names
    other runs and can contain words like ``runs``) must not be re-split into
    tokens that overwrite the declared fields it happens to share a word with.
    """
    fields: dict[str, str] = {}
    for line in path.read_text(errors="replace").splitlines():
        key, separator, value = line.partition("=")
        if not separator:
            continue
        fields[key.strip()] = value.strip()
    return fields


def parse_tokens(path: Path) -> dict[str, str]:
    """Parse one line of whitespace-separated ``key=value`` tokens.

    Only used for the sender's own record, whose values are all single tokens.
    """
    fields: dict[str, str] = {}
    for token in path.read_text(errors="replace").split():
        key, separator, value = token.partition("=")
        if not separator:
            continue
        fields[key] = value
    return fields


def oracle_problem(body: bytes, fragments: int, message_bytes: int) -> str | None:
    """Structurally validate the independent oracle against the declared workload.

    The oracle must be exactly the declared envelope with one
    ``{"role":"user","content":"x" * message_bytes}`` object per declared
    fragment. ``None`` means it matches.
    """
    try:
        value = json.loads(body)
    except ValueError:
        return "oracle body is not valid JSON"
    if not isinstance(value, dict):
        return "oracle body is not a JSON object"
    if value.get("model") != "benchmark" or value.get("stream") is not False:
        return "oracle envelope does not match the declared model/stream fields"
    messages = value.get("messages")
    if not isinstance(messages, list):
        return "oracle has no messages array"
    if len(messages) != fragments:
        return f"oracle has {len(messages)} messages, declared {fragments}"
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            return f"oracle message {index} is not a user message"
        content = message.get("content")
        if (
            not isinstance(content, str)
            or len(content) != message_bytes
            or content.strip("x")
        ):
            return (
                f"oracle message {index} content does not match the declared "
                f"message_bytes={message_bytes}"
            )
    return None


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: live_fallback_body_write_analyze.py <run-dir>", file=sys.stderr)
        return 2
    root = Path(sys.argv[1])
    provenance = (
        parse_log(root / "provenance.txt") if (root / "provenance.txt").exists() else {}
    )

    problems: list[str] = []
    if not provenance:
        problems.append("provenance.txt missing")

    def positive_int(field: str) -> int | None:
        """A declared field must be present, parseable and positive: no defaults."""
        raw = provenance.get(field)
        if raw is None:
            problems.append(f"provenance {field} missing")
            return None
        try:
            value = int(raw)
        except ValueError:
            problems.append(f"provenance {field} is not an integer: {raw!r}")
            return None
        if value <= 0:
            problems.append(f"provenance {field} must be positive: {raw!r}")
            return None
        return value

    runs = positive_int("runs") or 0
    message_bytes = positive_int("message_bytes") or 0

    fragments: list[int] = []
    raw_fragments = provenance.get("fragments")
    if raw_fragments is None:
        problems.append("provenance fragments missing")
    else:
        for token in raw_fragments.split(","):
            token = token.strip()
            if not token:
                continue
            try:
                value = int(token)
            except ValueError:
                problems.append(f"provenance fragments is not an integer: {token!r}")
                fragments = []
                break
            if value <= 0:
                problems.append(f"provenance fragments must be positive: {token!r}")
                fragments = []
                break
            fragments.append(value)
        else:
            if not fragments:
                problems.append("provenance fragments missing")
            elif len(set(fragments)) != len(fragments):
                problems.append("provenance fragments contain duplicates")

    # `default` is the one symbolic value the runner records for "unset"; a
    # missing key is unknown, not default.
    raw_cap = provenance.get("max_slices")
    if raw_cap is None:
        cap = 0
        problems.append("provenance max_slices missing")
    elif raw_cap == "default":
        cap = DEFAULT_MAX_SLICES
    else:
        try:
            cap = int(raw_cap)
        except ValueError:
            cap = 0
            problems.append(f"provenance max_slices is not an integer: {raw_cap!r}")
        else:
            if cap <= 0:
                problems.append(f"provenance max_slices must be positive: {raw_cap!r}")

    # The sweep declares, before the run, what the non-control fragments should
    # produce and which low count must stay vectored. Two sweeps over the same
    # bodies with different budgets then discriminate a budget-driven collapse
    # from an unconditional one; the analyzer never infers the expectation from
    # the budget, because the budget counts slices while a case names messages.
    expectation = provenance.get("expectation", "")
    if expectation not in ("views", "wire"):
        problems.append(
            f"provenance expectation must be views or wire: {expectation!r}"
        )
    control = positive_int("control_fragments")
    control_fragments = control if control is not None else -1

    cases: list[dict] = []
    for client_log in sorted(root.glob("s*_cap*/run*/client.log")):
        run_dir = client_log.parent
        case_dir = run_dir.parent
        label = case_dir.name
        try:
            fragments_text, cap_text = label.removeprefix("s").split("_cap", 1)
            case_fragments = int(fragments_text)
            case_cap = DEFAULT_MAX_SLICES if cap_text == "default" else int(cap_text)
            case_run = int(run_dir.name.removeprefix("run"))
            if case_fragments <= 0 or case_cap <= 0 or case_run <= 0:
                raise ValueError
        except ValueError:
            problems.append(f"unparseable case directory: {case_dir}")
            continue
        files = {
            name: run_dir / name
            for name in (
                "client.strace",
                "received.bin",
                "expected_body.bin",
                "server.log",
            )
        }
        missing = [name for name, path in files.items() if not path.exists()]
        if missing:
            problems.append(f"{case_dir}/run{case_run} missing {', '.join(missing)}")
            continue
        calls, complete = parse_calls(files["client.strace"])
        if not complete:
            problems.append(
                f"{case_dir}/run{case_run} strace has unfinished/resumed lines"
            )
            continue
        received = files["received.bin"].read_bytes()
        expected = files["expected_body.bin"].read_bytes()
        log = parse_tokens(client_log)
        server = parse_log(files["server.log"])
        # Bind the case to the run's declared workload before judging it: a case
        # recorded under another budget, or an oracle that does not describe the
        # declared fragments/message size, is not evidence for this sweep.
        if case_cap != cap:
            problems.append(
                f"{case_dir}/run{case_run}: case cap {case_cap} != declared sweep cap {cap}"
            )
            continue
        if log.get("max_slices") != str(cap):
            problems.append(
                f"{case_dir}/run{case_run}: client max_slices "
                f"{log.get('max_slices')!r} != declared {cap}"
            )
            continue
        if log.get("fragments") != str(case_fragments):
            problems.append(
                f"{case_dir}/run{case_run}: client fragments "
                f"{log.get('fragments')!r} != directory {case_fragments}"
            )
            continue
        oracle_failure = oracle_problem(expected, case_fragments, message_bytes)
        if oracle_failure:
            problems.append(f"{case_dir}/run{case_run}: {oracle_failure}")
            continue
        try:
            head_len = int(server.get("head", "-1"))
        except ValueError:
            head_len = -1
        head = received[:head_len] if head_len >= 0 else b""
        body = received[head_len:] if head_len >= 0 else received
        # The sender's two digests must measure two different sources: the bytes
        # it handed to the transport, and the independent oracle on disk.
        if log.get("body_sha256") != hashlib.sha256(body).hexdigest():
            problems.append(
                f"{case_dir}/run{case_run}: client body_sha256 does not match the "
                "received body"
            )
            continue
        if log.get("oracle_sha256") != hashlib.sha256(expected).hexdigest():
            problems.append(
                f"{case_dir}/run{case_run}: client oracle_sha256 does not match "
                "expected_body.bin"
            )
            continue

        content_lengths = header_values(head, "content-length")
        transfer_encoding = header_values(head, "transfer-encoding")
        successful = [call for call in calls if not call["eagain"]]
        cases.append(
            {
                "fragments": case_fragments,
                "cap": case_cap,
                "run": case_run,
                "label": label,
                "log": log,
                "received_len": len(received),
                "body_len": len(body),
                "expected_len": len(expected),
                "body_matches": body == expected,
                "head_len": head_len,
                "single_frame": len(received) == head_len + len(expected),
                "content_lengths": content_lengths,
                "transfer_encoding": transfer_encoding,
                "sum_returned": sum(call["returned"] for call in successful),
                "eagain_calls": len(calls) - len(successful),
                "bad_returns": [
                    call["returned"] for call in calls if call["unexpected_error"]
                ],
                "calls": len(calls),
            }
        )

    if not cases and not problems:
        problems.append(f"no witness cases found under {root}")

    expected_cells = {
        (fragments_value, cap, run)
        for fragments_value in fragments
        for run in range(1, runs + 1)
    }
    observed_cells = {(case["fragments"], case["cap"], case["run"]) for case in cases}
    duplicate_cases = len(cases) != len(observed_cells)
    missing_cells = expected_cells - observed_cells
    extra_cells = observed_cells - expected_cells

    # A sweep must contain the witness classes its declared hypothesis implies.
    # Otherwise a control-only tree, or one where the producer never fell back,
    # would read as a pass while witnessing nothing.
    non_control = [case for case in cases if case["fragments"] != control_fragments]
    observed_representations = {
        case["log"].get("representation_before") for case in non_control
    }
    fallback_cases = [
        case
        for case in non_control
        if case["log"].get("representation_before") == "wire"
    ]
    large_non_control = [
        case for case in non_control if case["fragments"] > DEFAULT_MAX_SLICES
    ]
    witness_problems: list[str] = []
    if not non_control:
        witness_problems.append(
            "no non-control case: the sweep witnesses no fallback or views decision"
        )
    if expectation == "wire":
        if not large_non_control:
            witness_problems.append(
                "no non-control case above the default 63-message budget: the "
                "fallback hypothesis is untested"
            )
        if not fallback_cases:
            witness_problems.append(
                "no observed producer fallback (RequestBody::Wire) among the "
                "non-control cases: the sweep never witnessed the fallback"
            )
    elif expectation == "views" and "views" not in observed_representations:
        witness_problems.append(
            "no observed producer Views among the non-control cases: the sweep "
            "never witnessed the retained representation"
        )

    lines = ["# Live production-fallback witness", ""]
    lines.append(f"cases analyzed: {len(cases)}")
    lines.append(
        f"slice budget: {raw_cap} (effective {cap}); runs={runs}; "
        f"fragments={' '.join(str(value) for value in fragments)}; "
        f"message_bytes={message_bytes}"
    )
    lines.append(
        f"declared hypothesis: non-control fragments -> {expectation}; "
        f"fragments={control_fragments} (control) -> views"
    )
    lines.append(f"supersedes: {provenance.get('supersedes', 'none')}")
    lines.append("")

    lines.append("## Producer representation before conversion")
    lines.append("")
    lines.append("| fragments | cap | expected | observed | transport variant |")
    lines.append("| ---: | ---: | --- | --- | --- |")
    representation_failures: list[str] = []
    variant_failures: list[str] = []
    for key in sorted({(case["fragments"], case["cap"]) for case in cases}):
        group = [case for case in cases if (case["fragments"], case["cap"]) == key]
        observed = sorted(
            {case["log"].get("representation_before", "?") for case in group}
        )
        variants = sorted(
            {case["log"].get("transport_wire_variant", "?") for case in group}
        )
        expected = "views" if key[0] == control_fragments else expectation
        lines.append(
            f"| {key[0]} | {key[1]} | {expected} | {', '.join(observed)} | "
            f"{', '.join(variants)} |"
        )
        if observed != [expected]:
            representation_failures.append(
                f"fragments={key[0]} cap={key[1]} expected {expected}, observed {observed}"
            )
        expected_variant = "contiguous" if expected == "wire" else "views"
        if variants != [expected_variant]:
            variant_failures.append(
                f"fragments={key[0]} cap={key[1]} expected transport {expected_variant}, "
                f"observed {variants}"
            )
    problems.extend(representation_failures)
    problems.extend(variant_failures)
    lines.append("")

    lines.append("## Exact bytes, framing and write accounting")
    lines.append("")
    lines.append(
        "| fragments | run | body B | CL fields | TE | body==oracle | one frame | "
        "writes | EAGAIN | conserved |"
    )
    lines.append("| ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | --- |")
    bad_bytes: list[str] = []
    bad_framing: list[str] = []
    bad_conservation: list[str] = []
    no_eagain: list[str] = []
    bad_returns: list[str] = []
    for case in sorted(cases, key=lambda item: (item["fragments"], item["run"])):
        content_length_ok = (
            len(case["content_lengths"]) == 1
            and case["content_lengths"][0].isdigit()
            and int(case["content_lengths"][0]) == case["expected_len"]
        )
        conserved = case["sum_returned"] == case["received_len"]
        lines.append(
            f"| {case['fragments']} | {case['run']} | {case['body_len']} | "
            f"{len(case['content_lengths'])} | {len(case['transfer_encoding'])} | "
            f"{'yes' if case['body_matches'] else 'NO'} | "
            f"{'yes' if case['single_frame'] else 'NO'} | {case['calls']} | "
            f"{case['eagain_calls']} | {'yes' if conserved else 'NO'} |"
        )
        label = f"fragments={case['fragments']} run={case['run']}"
        if not case["body_matches"]:
            bad_bytes.append(label)
        if not (
            content_length_ok and not case["transfer_encoding"] and case["single_frame"]
        ):
            bad_framing.append(label)
        if not conserved:
            bad_conservation.append(label)
        if case["body_len"] >= EAGAIN_BODY_THRESHOLD and case["eagain_calls"] == 0:
            no_eagain.append(label)
        if case["bad_returns"]:
            bad_returns.append(f"{label} returns={case['bad_returns']}")
    lines.append("")

    lines.append("## Witness classes")
    lines.append("")
    lines.append(f"- non-control cases: {len(non_control)}")
    lines.append(
        "- non-control producer representations: "
        + (
            ", ".join(sorted(value for value in observed_representations if value))
            or "-"
        )
    )
    lines.append(f"- observed producer fallback cases: {len(fallback_cases)}")
    lines.append(f"- non-control cases above 63 messages: {len(large_non_control)}")
    for problem in witness_problems:
        lines.append(f"  - FAIL: {problem}")
    lines.append("")

    lines.append("## Matrix coverage")
    lines.append("")
    lines.append(
        f"- missing cells: {len(missing_cells)}; extra cells: {len(extra_cells)}; "
        f"duplicate case dirs: {len(cases) - len(observed_cells)}"
    )
    for fragments_value, cap_value, run in sorted(missing_cells):
        lines.append(
            f"  - missing: fragments={fragments_value} cap={cap_value} run={run}"
        )
    for fragments_value, cap_value, run in sorted(extra_cells):
        lines.append(
            f"  - extra: fragments={fragments_value} cap={cap_value} run={run}"
        )
    lines.append("")

    print("\n".join(lines))

    failed = bool(
        problems
        or witness_problems
        or duplicate_cases
        or missing_cells
        or extra_cells
        or bad_bytes
        or bad_framing
        or bad_conservation
        or no_eagain
        or bad_returns
    )
    if problems or witness_problems:
        print("problems:", file=sys.stderr)
        for problem in problems + witness_problems:
            print(f"  - {problem}", file=sys.stderr)
    for name, entries in (
        ("body differs from the independent oracle", bad_bytes),
        ("framing violation", bad_framing),
        ("write accounting does not conserve the received bytes", bad_conservation),
        ("no EAGAIN observed (backpressure not exercised)", no_eagain),
        ("negative return that is not EAGAIN", bad_returns),
    ):
        if entries:
            print(f"{name}: {', '.join(entries)}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
