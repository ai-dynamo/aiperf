#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Capture the pinned oracle's ``AutoTokenizer`` backend registrations.

The native tokenizer loader keeps a repository's raw ``tokenizer.json``
pipeline for every model type the Python oracle's ``transformers`` registers to
a generic backend (``GENERIC_BACKEND_MODEL_TYPES`` in
``crates/core/src/tokenizers/class_pipeline.rs``). This script records that
registration set, with the identity of the source it was read from, in
``crates/core/tests/fixtures/oracle_tokenizer_backends.json``;
a unit test in ``class_pipeline.rs`` compares the native table with it.

The source is the exact ``transformers`` wheel the oracle's ``uv.lock`` pins.
The wheel is treated as untrusted data: it is opened as a zip archive and
``transformers/models/auto/tokenization_auto.py`` is parsed with ``ast``; no
oracle code is imported or executed. The module-level availability probes are
evaluated with the oracle environment's packages (``tokenizers`` and
``sentencepiece`` installed, ``mistral-common`` and ``g2p-en`` not installed),
which the artifact records.

Modes:

- ``--wheel PATH``: print the captured JSON to stdout.
- ``--wheel PATH --check``: compare the capture with the committed artifact and
  exit non-zero on any difference.
- ``--wheel PATH --write``: rewrite the committed artifact.

Obtain the wheel with ``pip download --no-deps --only-binary=:all:
transformers==5.15.1 -d <empty-dir>``; its SHA-256 must equal the oracle lock's.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

ORACLE_REVISION = "a56e9873"
TRANSFORMERS_VERSION = "5.15.1"
# `uv.lock` at the oracle revision: transformers 5.15.1 py3-none-any wheel.
WHEEL_SHA256 = "b7cdf238ff583e3a58dbc7fa34da1aaf091ce063141f65a30538160bd5afe93f"
SOURCE_PATH = "transformers/models/auto/tokenization_auto.py"
# Package availability in the oracle environment (its `uv.lock`).
AVAILABILITY = {
    "is_tokenizers_available": True,
    "is_sentencepiece_available": True,
    "is_mistral_common_available": False,
    "is_g2p_en_available": False,
}
# The oracle's own tuple in `AutoTokenizer.from_pretrained`. It compares a
# registration with its `Fast` suffix removed, so a `PreTrainedTokenizerFast`
# registration (stripped to `PreTrainedTokenizer`) does not take the generic
# fallback; `_is_generic` applies the same comparison.
GENERIC_BACKEND_CLASSES = (
    "TokenizersBackend",
    "PythonBackend",
    "PreTrainedTokenizerFast",
    "MistralCommonBackend",
)
# The two module-level names the capture reads. Each must be assigned exactly
# once, and the only other module-level statement that may directly rebind or
# mutate either is the fold-in loop below. The check is a direct-use guard for
# pin bumps: aliasing, passing a name to a mutating call, or `globals()` writes
# are not detected.
WATCHED_NAMES = frozenset(
    {"TOKENIZER_MAPPING_NAMES", "MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS"}
)
FOLD_IN_LOOP = """
for model_type in MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS:
    if model_type not in TOKENIZER_MAPPING_NAMES:
        TOKENIZER_MAPPING_NAMES[model_type] = "TokenizersBackend" if is_tokenizers_available() else None
"""
ARTIFACT = (
    Path(__file__).resolve().parent.parent
    / "crates/core/tests/fixtures/oracle_tokenizer_backends.json"
)


def _evaluate(node: ast.expr) -> str | None:
    """Evaluate one registration value: a literal or availability conditional."""
    if isinstance(node, ast.Constant) and (
        node.value is None or isinstance(node.value, str)
    ):
        return node.value
    if isinstance(node, ast.IfExp):
        test = node.test
        if not (
            isinstance(test, ast.Call)
            and isinstance(test.func, ast.Name)
            and test.func.id in AVAILABILITY
            and not test.args
            and not test.keywords
        ):
            raise ValueError(f"unsupported registration condition: {ast.unparse(test)}")
        return _evaluate(node.body if AVAILABILITY[test.func.id] else node.orelse)
    raise ValueError(f"unsupported registration value: {ast.unparse(node)}")


def _is_generic(registered: str | None) -> bool:
    """Whether `AutoTokenizer` falls through to `TokenizersBackend` for a type."""
    return (
        registered is not None
        and registered.removesuffix("Fast") in GENERIC_BACKEND_CLASSES
    )


def _assigned_name(statement: ast.stmt) -> str | None:
    """The single plain name a module-level assignment binds, if any."""
    if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
        target = statement.targets[0]
    elif isinstance(statement, ast.AnnAssign):
        target = statement.target
    else:
        return None
    return target.id if isinstance(target, ast.Name) else None


def _module_assignment(module: ast.Module, name: str) -> ast.expr:
    assignments = [
        statement for statement in module.body if _assigned_name(statement) == name
    ]
    if len(assignments) != 1:
        raise ValueError(f"{name} is assigned {len(assignments)} times at module level")
    value = assignments[0].value
    if value is None:
        raise ValueError(f"{name} is annotated without a value")
    return value


class _ImportTimeMutation(ast.NodeVisitor):
    """Find direct import-time rebinding or mutation of a watched name.

    Function, class and lambda bodies do not run at import, so they are skipped.
    """

    def __init__(self) -> None:
        self.found: list[str] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        return None

    visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]
    visit_ClassDef = visit_FunctionDef  # type: ignore[assignment]
    visit_Lambda = visit_FunctionDef  # type: ignore[assignment]

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in WATCHED_NAMES and not isinstance(node.ctx, ast.Load):
            self.found.append(f"line {node.lineno}: rebinds {node.id}")

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if (
            isinstance(node.value, ast.Name)
            and node.value.id in WATCHED_NAMES
            and not isinstance(node.ctx, ast.Load)
        ):
            self.found.append(f"line {node.lineno}: item-assigns {node.value.id}")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if isinstance(node.value, ast.Name) and node.value.id in WATCHED_NAMES:
            self.found.append(f"line {node.lineno}: uses {node.value.id}.{node.attr}")
        self.generic_visit(node)


def _check_no_other_mutation(module: ast.Module) -> None:
    """Require the fold-in loop verbatim and no other direct import-time mutation."""
    expected_loop = ast.dump(ast.parse(FOLD_IN_LOOP).body[0])
    loops = [
        statement for statement in module.body if ast.dump(statement) == expected_loop
    ]
    if len(loops) != 1:
        raise ValueError(
            f"expected exactly one verbatim fold-in loop, found {len(loops)}"
        )
    visitor = _ImportTimeMutation()
    for statement in module.body:
        if statement is loops[0] or _assigned_name(statement) in WATCHED_NAMES:
            continue
        visitor.visit(statement)
    if visitor.found:
        raise ValueError(
            "unexpected import-time change to the registrations: "
            + "; ".join(visitor.found)
        )


def _mapping_names(module: ast.Module) -> dict[str, str | None]:
    value = _module_assignment(module, "TOKENIZER_MAPPING_NAMES")
    if not (
        isinstance(value, ast.Call)
        and ast.unparse(value.func).split("[", 1)[0] == "OrderedDict"
        and len(value.args) == 1
        and not value.keywords
        and isinstance(value.args[0], ast.List)
    ):
        raise ValueError(
            "TOKENIZER_MAPPING_NAMES is not an OrderedDict over a list literal"
        )
    mapping: dict[str, str | None] = {}
    for element in value.args[0].elts:
        if not (isinstance(element, ast.Tuple) and len(element.elts) == 2):
            raise ValueError(f"unsupported mapping entry: {ast.unparse(element)}")
        key = element.elts[0]
        if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
            raise ValueError(f"unsupported mapping key: {ast.unparse(key)}")
        mapping[key.value] = _evaluate(element.elts[1])
    return mapping


def _string_collection(module: ast.Module, name: str) -> list[str]:
    value = _module_assignment(module, name)
    if not isinstance(value, ast.Set | ast.List):
        raise ValueError(f"{name} is not a set or list literal")
    items = []
    for element in value.elts:
        if not (isinstance(element, ast.Constant) and isinstance(element.value, str)):
            raise ValueError(f"unsupported {name} entry: {ast.unparse(element)}")
        items.append(element.value)
    return items


def capture(wheel: Path) -> dict[str, object]:
    """Read the pinned wheel and return the backend-registration record."""
    wheel_bytes = wheel.read_bytes()
    wheel_sha256 = hashlib.sha256(wheel_bytes).hexdigest()
    if wheel_sha256 != WHEEL_SHA256:
        raise ValueError(
            f"wheel SHA-256 {wheel_sha256} is not the oracle lock's {WHEEL_SHA256}"
        )
    # Parse the verified bytes, not a second read of the path.
    with zipfile.ZipFile(io.BytesIO(wheel_bytes)) as archive:
        try:
            source = archive.read(SOURCE_PATH)
        except KeyError:
            raise ValueError(f"wheel has no {SOURCE_PATH}") from None
    module = ast.parse(source.decode("utf-8"), filename=SOURCE_PATH)
    _check_no_other_mutation(module)

    mapping = _mapping_names(module)
    incorrect_hub_class = _string_collection(
        module, "MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS"
    )
    # The verbatim fold-in loop (`FOLD_IN_LOOP`, checked above): a listed type
    # without a registration is registered to `TokenizersBackend` when
    # `tokenizers` is available.
    for model_type in incorrect_hub_class:
        if model_type not in mapping:
            mapping[model_type] = (
                "TokenizersBackend" if AVAILABILITY["is_tokenizers_available"] else None
            )

    generic = sorted(
        model_type for model_type, name in mapping.items() if _is_generic(name)
    )
    return {
        "oracle_revision": ORACLE_REVISION,
        "transformers_version": TRANSFORMERS_VERSION,
        "wheel_sha256": wheel_sha256,
        "source_path": SOURCE_PATH,
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "availability": AVAILABILITY,
        "generic_backend_classes": list(GENERIC_BACKEND_CLASSES),
        "generic_backend_model_types": generic,
        "models_with_incorrect_hub_tokenizer_class": sorted(incorrect_hub_class),
        "model_ids_to_tokenizers_backend": _string_collection(
            module, "MODEL_IDS_TO_TOKENIZERS_BACKEND"
        ),
        "registrations": {"qwen2": mapping.get("qwen2")},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--wheel", type=Path, required=True, help="pinned transformers wheel"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="compare with the committed artifact"
    )
    mode.add_argument(
        "--write", action="store_true", help="rewrite the committed artifact"
    )
    args = parser.parse_args()

    try:
        rendered = json.dumps(capture(args.wheel), indent=2, sort_keys=True) + "\n"
    except (OSError, ValueError, SyntaxError, zipfile.BadZipFile) as error:
        print(f"capture failed: {error}", file=sys.stderr)
        return 2
    if args.write:
        ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
        staged = ARTIFACT.with_suffix(".json.tmp")
        staged.write_text(rendered, encoding="utf-8", newline="\n")
        os.replace(staged, ARTIFACT)
        return 0
    if args.check:
        try:
            committed = ARTIFACT.read_text(encoding="utf-8")
        except OSError as error:
            print(f"cannot read {ARTIFACT}: {error}", file=sys.stderr)
            return 2
        if committed != rendered:
            print(f"{ARTIFACT} differs from the pinned oracle capture", file=sys.stderr)
            return 1
        print(f"{ARTIFACT} matches the pinned oracle capture")
        return 0
    sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(main())
