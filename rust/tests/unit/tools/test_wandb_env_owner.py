# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source-only guards for the W&B sink's environment reads.

`aiperf-core`'s `env` module owns environment reads, so the W&B sink reads
`HOSTNAME`, `WANDB_API_KEY` and `WANDB_BASE_URL` through it rather than with
`std::env::var`. These checks cover the authored source, the dependency edge
and the generated reference -- not Rust execution, the optional SDK, or the
generated documentation's own renderer. Keep this file runnable with stdlib
unittest, independently of the application pytest/conftest environment.
"""

import re
import tomllib
import unittest
from pathlib import Path

from tools import rust_env_docs

_ROOT = Path(__file__).resolve().parents[3]
_OWNER = _ROOT / "crates/results"
# The generated environment reference, wherever the generator writes it.
_ENV_DOCS = rust_env_docs.DOCUMENT
# The W&B sink is the `export::wandb` module of `aiperf-results`; the short
# names below map onto its module paths.
_MODULE_PATHS = {
    "src/lib.rs": "src/export/wandb.rs",
    "src/online.rs": "src/export/wandb/online.rs",
    "src/tests.rs": "src/export/wandb/tests.rs",
    "src/online_tests.rs": "src/export/wandb/online_tests.rs",
}

# The ratchet's own call shapes: `std::env::var`, `var_os`, `vars`, `vars_os`.
_AMBIENT_CALL = re.compile(r"\bstd\s*::\s*env\s*::\s*vars?(?:_os)?\b")

# Full-line comments only. Every mention of `std::env` in these files is a
# `///`/`//!` doc line; a mid-line `//` can sit inside a URL literal, so
# stripping to end-of-line would be wrong.
_COMMENT_LINE = re.compile(r"^\s*//.*$", re.MULTILINE)


def _code(relative: str) -> str:
    """The owned source with full-line comments removed."""
    return _COMMENT_LINE.sub("", (_OWNER / _MODULE_PATHS[relative]).read_text())


def _item(source: str, header: str) -> str:
    """The text of one item, from `header` to the next top-level `}`."""
    start = source.index(header)
    end = source.index("\n}\n", start)
    return source[start:end]


class WandbEnvOwnerTests(unittest.TestCase):
    def test_production_sources_have_no_ambient_environment_read(self) -> None:
        for relative in ("src/lib.rs", "src/online.rs"):
            with self.subTest(source=relative):
                code = _code(relative)
                self.assertNotRegex(code, _AMBIENT_CALL)
                self.assertNotIn("use std::env", code)

    def test_every_read_goes_through_the_environment_owner(self) -> None:
        lib = _code("src/lib.rs")
        online = _code("src/online.rs")
        self.assertIn('pub(crate) const HOSTNAME_ENV: &str = "HOSTNAME";', lib)
        self.assertIn("aiperf_core::env::read_raw(HOSTNAME_ENV)", lib)
        self.assertIn('pub(crate) const API_KEY_ENV: &str = "WANDB_API_KEY";', online)
        self.assertIn('pub(crate) const BASE_URL_ENV: &str = "WANDB_BASE_URL";', online)
        self.assertIn("aiperf_core::env::read_raw(API_KEY_ENV)", online)
        self.assertIn("aiperf_core::env::read_raw(BASE_URL_ENV)", online)

    def test_declarations_document_the_three_variables(self) -> None:
        for relative, names in (
            ("src/lib.rs", ("HOSTNAME_ENV",)),
            ("src/online.rs", ("API_KEY_ENV", "BASE_URL_ENV")),
        ):
            source = (_OWNER / _MODULE_PATHS[relative]).read_text()
            for name in names:
                with self.subTest(variable=name):
                    self.assertRegex(
                        source,
                        r"(?m)^/// @env type: .+\n"
                        r"/// @env default: .+\n"
                        r"/// @env description: .+\n"
                        rf"pub\(crate\) const {name}: &str = \"[^\"]+\";",
                    )

    def test_credential_and_endpoint_reads_fail_closed_without_echo(self) -> None:
        online = _code("src/online.rs")
        key = _item(online, "fn resolve_api_key(")
        base = _item(online, "fn resolve_base_url(")
        # `read_raw`'s non-Unicode diagnostic embeds the rejected value; both
        # resolvers must replace it with a fixed message rather than propagate
        # or format it.
        self.assertIn('Err(_) => bail!("W&B WANDB_API_KEY is invalid"),', key)
        self.assertIn('Err(_) => bail!("W&B WANDB_BASE_URL is invalid"),', base)
        self.assertNotIn("error}", key)
        self.assertNotIn("error}", base)
        # Only an absent value falls back to the documented default origin.
        self.assertIn("Ok(None) => Ok(DEFAULT_WANDB_BASE_URL.to_string()),", base)
        self.assertIn("Ok(Some(value)) => Ok(value),", base)

    def test_sdk_locator_treats_invalid_unicode_as_absent(self) -> None:
        tests = _code("src/tests.rs")
        self.assertRegex(
            tests,
            r"aiperf_core::env::read_raw\(AIPERF_WANDB_PYTHON_ENV\)"
            r"\s*\.ok\(\)\s*\.flatten\(\)",
        )
        self.assertNotIn("std::env::var", tests)
        self.assertIn(
            'const AIPERF_WANDB_PYTHON_ENV: &str = "AIPERF_WANDB_PYTHON";', tests
        )

    def test_environment_owner_is_a_normal_dependency(self) -> None:
        manifest = tomllib.loads((_OWNER / "Cargo.toml").read_text())
        self.assertEqual(
            manifest["dependencies"].get("aiperf-core"), {"workspace": True}
        )

    def test_generated_reference_documents_the_three_variables(self) -> None:
        document = _ENV_DOCS.read_text()
        for name in ("HOSTNAME", "WANDB_API_KEY", "WANDB_BASE_URL"):
            with self.subTest(variable=name):
                self.assertIn(f"`{name}`", document)


if __name__ == "__main__":
    unittest.main()
