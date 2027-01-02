# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate or check the public-dataset catalogs after committing manifest changes.

The manifest is contracts/public-datasets/v1/catalog.yaml; the Rust generator
(crates/aiperf/src/bin/generate_public_dataset_catalogs.rs) validates it
fail-closed and renders both projections. This wrapper owns byte-compare and
atomic-write policy, mirroring tools/rust_env_docs.py.
"""

from __future__ import annotations

import argparse
import difflib
import os
import re
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "contracts/public-datasets/v1/catalog.yaml"
NATIVE_CATALOG = ROOT / "crates/core/resources/public_datasets.yaml"
SNAPSHOT = ROOT / "contracts/public-datasets/v1/oracle-registry-snapshot.yaml"
COMMAND = (
    "cargo",
    "run",
    "--locked",
    "-q",
    "-p",
    "aiperf",
    "--bin",
    "generate_public_dataset_catalogs",
    "--",
)

MANIFEST_PIN = re.compile(r'^\s+pin: "([0-9a-f]{40})"$', re.MULTILINE)
SNAPSHOT_PIN = re.compile(r"^# Pin: ([0-9a-f]{40})$", re.MULTILINE)

SNAPSHOT_HEADER = """# Oracle public_dataset_loader registry snapshot. Extracted from
# ai-dynamo/aiperf src/aiperf/plugin/plugins.yaml at the pin below; the
# manifest (catalog.yaml, same directory) carries the same `oracle.pin` and
# the freshness check fails when they disagree. To bump the pin, re-extract
# with `python3 tools/public_dataset_catalogs.py --extract-snapshot <plugins.yaml>`,
# update catalog.yaml to match, and regenerate.
# Pin: {pin}
"""


def generate(mode: str) -> bytes:
    """Capture complete generator output before touching any tracked file."""
    command = (
        (os.environ["PUBLIC_DATASET_CATALOGS_BIN"], mode)
        if "PUBLIC_DATASET_CATALOGS_BIN" in os.environ
        else (*COMMAND, mode)
    )
    result = subprocess.run(command, cwd=ROOT, check=True, capture_output=True)
    return result.stdout


def write_document(document: Path, content: bytes) -> None:
    """Replace a completed document atomically; preserve the original on failure."""
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=document.parent, delete=False) as stream:
            temporary = stream.name
            stream.write(content)
        # Existing targets keep their mode; a new `--emit-oracle PATH` gets the default.
        os.chmod(
            temporary,
            stat.S_IMODE(document.stat().st_mode) if document.exists() else 0o644,
        )
        os.replace(temporary, document)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def snapshot_body(snapshot: str) -> str:
    """Strip the provenance header (`#` lines plus one blank) from the snapshot."""
    header, separator, body = snapshot.partition("\n\n")
    if not separator or not all(line.startswith("#") for line in header.splitlines()):
        raise ValueError("snapshot is missing its provenance header")
    return body


def manifest_pin() -> str:
    match = MANIFEST_PIN.search(MANIFEST.read_text(encoding="utf-8"))
    if match is None:
        raise ValueError(f"no oracle pin found in {MANIFEST}")
    return match.group(1)


def report_drift(label: str, expected: bytes, actual: bytes, remedy: str) -> None:
    """Print the first hunk of the byte diff so the failure names the drift."""
    diff = list(
        difflib.unified_diff(
            expected.decode().splitlines(),
            actual.decode().splitlines(),
            fromfile=label,
            tofile="generated",
            lineterm="",
        )
    )
    print(f"{label} disagrees with the manifest projection.", file=sys.stderr)
    for line in diff[:40]:
        print(line, file=sys.stderr)
    if len(diff) > 40:
        print(f"... ({len(diff) - 40} more diff lines)", file=sys.stderr)
    print(remedy, file=sys.stderr)


def check() -> int:
    """Fail on any drift among the manifest, the native catalog, and the snapshot."""
    native = generate("native")
    committed = NATIVE_CATALOG.read_bytes()
    if committed != native:
        report_drift(
            str(NATIVE_CATALOG.relative_to(ROOT)),
            committed,
            native,
            "After committing manifest changes, run "
            "`make generate-public-dataset-catalogs` and commit the result.",
        )
        return 1

    oracle = generate("oracle")
    body = snapshot_body(SNAPSHOT.read_text(encoding="utf-8")).encode()
    if body != oracle:
        report_drift(
            str(SNAPSHOT.relative_to(ROOT)),
            body,
            oracle,
            "The oracle projection does not match the pinned registry "
            "snapshot. If the oracle moved upstream, follow the pin-bump "
            "procedure in contracts/public-datasets/v1/README.md.",
        )
        return 1

    snapshot_pin = SNAPSHOT_PIN.search(SNAPSHOT.read_text(encoding="utf-8"))
    if snapshot_pin is None or snapshot_pin.group(1) != manifest_pin():
        print(
            f"oracle pin mismatch: manifest says {manifest_pin()}, snapshot header says "
            f"{snapshot_pin.group(1) if snapshot_pin else '<missing>'}; update them together.",
            file=sys.stderr,
        )
        return 1
    return 0


def extract_snapshot(plugins_yaml: Path, pin: str) -> int:
    """Extract the public_dataset_loader block from an oracle plugins.yaml."""
    lines = plugins_yaml.read_text(encoding="utf-8").splitlines()
    try:
        start = lines.index("public_dataset_loader:")
    except ValueError:
        print(f"{plugins_yaml}: no public_dataset_loader block found", file=sys.stderr)
        return 1
    end = len(lines)
    for index in range(start + 1, len(lines)):
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*:", lines[index]):
            end = index
            break
    block = lines[start:end]
    while block and (not block[-1].strip() or block[-1].lstrip().startswith("#")):
        block.pop()
    if len(block) < 3:
        print(f"{plugins_yaml}: public_dataset_loader block is empty", file=sys.stderr)
        return 1
    keys = [line for line in block if re.match(r"^  [a-z0-9_]+:$", line)]
    write_document(
        SNAPSHOT,
        (SNAPSHOT_HEADER.format(pin=pin) + "\n" + "\n".join(block) + "\n").encode(),
    )
    print(f"wrote {SNAPSHOT.relative_to(ROOT)}: {len(keys)} oracle keys at pin {pin}")
    print(
        "next: port any drift into contracts/public-datasets/v1/catalog.yaml, "
        "update oracle.pin, and run `make generate-public-dataset-catalogs`.",
        file=sys.stderr,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check", action="store_true", help="fail if either catalog is stale"
    )
    mode.add_argument(
        "--write",
        action="store_true",
        help="regenerate the native catalog atomically (the snapshot is "
        "oracle-extracted, never generated)",
    )
    mode.add_argument(
        "--emit-oracle",
        nargs="?",
        const="-",
        metavar="PATH",
        help="print the oracle registry block (or write it to PATH), for "
        "carrying a manifest change into an oracle-side pull request",
    )
    mode.add_argument(
        "--extract-snapshot",
        metavar="PLUGINS_YAML",
        help="re-extract the pinned registry snapshot from an oracle checkout",
    )
    parser.add_argument(
        "--pin",
        help="oracle revision for --extract-snapshot (default: the manifest's "
        "current oracle.pin)",
    )
    args = parser.parse_args()

    if args.extract_snapshot:
        pin = args.pin if args.pin is not None else manifest_pin()
        if not re.fullmatch(r"[0-9a-f]{40}", pin):
            print(
                f"--pin must be a 40-character lowercase hex revision: {pin!r}",
                file=sys.stderr,
            )
            return 1
        return extract_snapshot(Path(args.extract_snapshot), pin)
    if args.pin is not None:
        print("--pin only applies to --extract-snapshot", file=sys.stderr)
        return 1

    try:
        if args.check:
            return check()
        if args.emit_oracle is not None:
            rendered = generate("oracle")
            if args.emit_oracle == "-":
                sys.stdout.buffer.write(rendered)
            else:
                write_document(Path(args.emit_oracle), rendered)
            return 0
        write_document(NATIVE_CATALOG, generate("native"))
        return 0
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        if isinstance(error, subprocess.CalledProcessError) and error.stderr:
            sys.stderr.buffer.write(error.stderr)
        print(f"public dataset catalog generator failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
