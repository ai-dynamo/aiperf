# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate or check the native CLI and Config v2 option references after committing Rust changes."""

from __future__ import annotations

import argparse
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__:
    from .markdown_mdx import escape_mdx
    from .repo_layout import NATIVE_ROOT, PUBLISHED_NATIVE_DOCS, REPO_ROOT
else:
    # Direct and isolated (``python -I``) runs need the script's own directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from markdown_mdx import escape_mdx
    from repo_layout import NATIVE_ROOT, PUBLISHED_NATIVE_DOCS, REPO_ROOT

# Cargo runs in the native workspace; the documents live in the repository's
# docs tree and are reported relative to the repository root.
ROOT = NATIVE_ROOT
# Each tracked document and the generator argument that renders it.
DOCUMENTS = {
    PUBLISHED_NATIVE_DOCS / "cli-options.md": (),
    PUBLISHED_NATIVE_DOCS / "config-v2-options.md": ("config-v2",),
}
# The published reference renders the shipped wheel's feature set: `make
# wheel` builds `--features full` (crates/aiperf/Cargo.toml), so the committed
# document must byte-match the full-feature render.
COMMAND = (
    "cargo",
    "run",
    "--locked",
    "-q",
    "-p",
    "aiperf",
    "--bin",
    "generate_cli_docs",
    "--features",
    "full",
)


def generate(arguments: tuple[str, ...]) -> bytes:
    """Capture complete generator output before touching the tracked document."""
    command = (
        (os.environ["RUST_CLI_DOCS_BIN"],)
        if "RUST_CLI_DOCS_BIN" in os.environ
        else (*COMMAND, "--")
    )
    result = subprocess.run(
        (*command, *arguments), cwd=ROOT, check=True, capture_output=True
    )
    return escape_mdx(result.stdout)


def write_document(document: Path, content: bytes) -> None:
    """Replace a completed document atomically; preserve the original on failure."""
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=document.parent, delete=False) as stream:
            temporary = stream.name
            stream.write(content)
        if document.exists():
            os.chmod(temporary, stat.S_IMODE(document.stat().st_mode))
        os.replace(temporary, document)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="fail if docs are stale")
    mode.add_argument("--write", action="store_true", help="regenerate docs atomically")
    args = parser.parse_args()

    try:
        contents = {document: generate(argv) for document, argv in DOCUMENTS.items()}
    except (OSError, subprocess.CalledProcessError) as error:
        if isinstance(error, subprocess.CalledProcessError) and error.stderr:
            sys.stderr.buffer.write(error.stderr)
        print(f"Rust CLI documentation generator failed: {error}", file=sys.stderr)
        return 1

    if args.check:
        stale = [
            document
            for document, content in contents.items()
            if not document.exists() or document.read_bytes() != content
        ]
        for document in stale:
            print(
                f"{document.relative_to(REPO_ROOT)} is stale; after committing, "
                "run `make generate-cli-docs` and commit the result.",
                file=sys.stderr,
            )
        return 1 if stale else 0

    for document, content in contents.items():
        write_document(document, content)
        print(f"Wrote {document.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
