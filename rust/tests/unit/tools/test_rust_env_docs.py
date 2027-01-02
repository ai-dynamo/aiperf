# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused public-CLI tests for source-only Rust environment documentation."""

from __future__ import annotations

import importlib.util
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from tools import rust_env_docs

REPO_ROOT = Path(__file__).resolve().parents[3]
GENERATOR = REPO_ROOT / "tools/rust_env_docs.py"
# The generator resolves its native and repository roots through this helper.
LAYOUT = REPO_ROOT / "tools/repo_layout.py"
MDX_HELPER = REPO_ROOT / "tools/markdown_mdx.py"
# The generated catalog, spelled relative to the repository root. The generator
# owns its location; the fixture repositories below mirror it.
DOCUMENT = rust_env_docs.DOCUMENT.relative_to(rust_env_docs.NATIVE_ROOT.parent)
DOCUMENT_HEADER = (
    b"<!--\n"
    b"# SPDX-FileCopyrightText: Copyright (c) 2026 "
    b"NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
    b"# SPDX-License-Identifier: Apache-2.0\n"
    b"-->\n"
)


@pytest.fixture
def source_only_env(tmp_path: Path) -> tuple[dict[str, str], Path]:
    """Make every external tool unavailable and any Cargo invocation observable."""
    marker = tmp_path / "cargo-invoked"
    if os.name == "nt":
        cargo = tmp_path / "cargo.bat"
        cargo.write_text(f'@echo off\r\necho cargo>"{marker}"\r\nexit /b 97\r\n')
    else:
        cargo = tmp_path / "cargo"
        cargo.write_text(
            f"#!{sys.executable}\nfrom pathlib import Path\nPath({str(marker)!r}).touch()\n"
        )
        cargo.chmod(0o755)
    return {**os.environ, "PATH": os.fspath(tmp_path)}, marker


@pytest.fixture
def rg_only_env(
    source_only_env: tuple[dict[str, str], Path],
) -> tuple[dict[str, str], Path]:
    """Provide real ripgrep without Git or any other external discovery tool."""
    executable = shutil.which("rg")
    if executable is None:
        pytest.skip("ripgrep is unavailable for the optional discovery path")
    env, marker = source_only_env
    env["PATH"] = os.fspath(Path(executable).parent)
    return env, marker


def run_generator(
    root: Path,
    mode: str,
    source_only_env: tuple[dict[str, str], Path],
    *,
    timeout: float = 10,
) -> subprocess.CompletedProcess[str]:
    env, marker = source_only_env
    result = subprocess.run(
        [sys.executable, os.fspath(root / "tools/rust_env_docs.py"), mode],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert not marker.exists(), "the source-only generator invoked Cargo"
    return result


def run_both_discovery_modes(
    root: Path,
    mode: str,
    source_only_env: tuple[dict[str, str], Path],
    rg_only_env: tuple[dict[str, str], Path],
) -> tuple[list[subprocess.CompletedProcess[str]], bytes]:
    results = []
    outputs = []
    for discovery in (source_only_env, rg_only_env):
        results.append(run_generator(root, mode, discovery))
        outputs.append(root.parent.joinpath(DOCUMENT).read_bytes())
    assert outputs[0] == outputs[1]
    return results, outputs[0]


def make_source_repo(tmp_path: Path) -> tuple[Path, Path, Path]:
    # The real layout: the native tree under `rust/` with its own `docs/`, and the
    # repository's published docs at the repository root.
    root = tmp_path / "repo" / "rust"
    (root / "tools").mkdir(parents=True)
    (root / "docs").mkdir()
    (root.parent / "docs").mkdir()
    (root.parent / DOCUMENT).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(GENERATOR, root / "tools/rust_env_docs.py")
    shutil.copyfile(LAYOUT, root / "tools/repo_layout.py")
    shutil.copyfile(MDX_HELPER, root / "tools/markdown_mdx.py")
    (root / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["crates/aiperf", "crates/workloads", "crates/macros"]\n'
    )
    (root / "Cargo.lock").write_text("unchanged lock\n")
    for crate, package in (
        ("aiperf", "aiperf"),
        ("workloads", "aiperf-workloads"),
        ("macros", "aiperf-macros"),
    ):
        manifest = root / f"crates/{crate}/Cargo.toml"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(f'[package]\nname = "{package}"\nversion = "0.0.0"\n')

    sources = {
        "crates/macros/src/lib.rs": (
            'fn owner_spec() { if owner == "root" { OwnerSpec { path_prefix: "" } } }\n'
        ),
        "crates/macros/src/list.rs": (
            'fn list_owner_spec() { "dataset" => Some(ListOwnerSpec { path_prefix: "benchmark.datasets[]" }) }\n'
        ),
        "crates/workloads/src/resolve/options/config/env.rs": (
            'pub const SSL_VERIFY_ENV: &str = "AIPERF_HTTP_SSL_VERIFY";\n'
            "pub fn config_env_fields() -> impl Iterator<Item = &'static ConfigEnvField> {\n"
            "    root::ROOT_ENV_BINDINGS.iter().chain(dataset::DATASET_ENV_BINDINGS).chain(ENV_ONLY_FIELDS)\n"
            "}\n"
            "static ENV_ONLY_FIELDS: &[ConfigEnvField] = &[\n"
            "    ConfigEnvField {\n"
            '        path: "metrics.tdigest_compression",\n'
            '        env_var: "AIPERF_METRICS_TDIGEST_COMPRESSION",\n'
            '        type_hint: "integer (20..=10000)",\n'
            "        option_path: None,\n"
            "    },\n"
            "];\n"
        ),
        "crates/workloads/src/resolve/options/canonical_options/root.rs": (
            "canonical_options! {\n"
            "    owner = root;\n"
            "    #[option(\n"
            '        env(var = "AIPERF_RANDOM_SEED", type_hint = "u64", apply = fake),\n'
            '        yaml(canonical = "randomSeed"),\n'
            "    )]\n"
            "    random_seed: Option<u64>;\n"
            "    #[option(\n"
            '        env(var = "AIPERF_API_HOST", type_hint = "string", apply = fake),\n'
            '        yaml(canonical = "foo.APIHost"),\n'
            "    )]\n"
            "    api_host: Option<String>;\n"
            "}\n"
        ),
        "crates/workloads/src/resolve/options/canonical_options/dataset.rs": (
            "canonical_options! {\n"
            "    owner = dataset;\n"
            "    #[option(\n"
            '        env(var = r#"AIPERF_DATASET__TURNS__MEAN"#, type_hint = "f64 (finite)", apply = fake),\n'
            '        path = "turns.mean",\n'
            "    )]\n"
            "    session_turns_mean: f64;\n"
            "    #[option(\n"
            '        env(var = "AIPERF_DATASET_CASE", type_hint = "string", apply = fake),\n'
            '        yaml(canonical = "foo.APIHost"),\n'
            "    )]\n"
            "    case: String;\n"
            "}\n"
        ),
    }
    for relative, text in sources.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    source = root / "crates/aiperf/src/settings.rs"
    source.parent.mkdir(parents=True)
    source.write_text(
        "/// Test setting.\n///\n"
        "/// @env type: string | unicode ☃\n"
        "/// @env default: none\n"
        "/// @env description: First | description.\n"
        'pub const SETTING_ENV: &str = "AIPERF_STATIC_TEST_SETTING";\n'
    )
    document = root.parent / DOCUMENT
    document.write_bytes(b"original documentation\n")
    document.chmod(0o640)
    return root, source, document


def test_code_views_preserve_raw_offsets_and_original_literal_spans() -> None:
    spec = importlib.util.spec_from_file_location("rust_env_docs_code_views", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    hashes = "#" * 9
    raw = (
        'const PREFIX: &str = "☃";\r\n'
        "/// @env type: string\r\n"
        "/// @env default: none\r\n"
        "/// @env description: ☃ canonical_options! { owner = root; }\r\n"
        f'const REAL_ENV: &str = r{hashes}"AIPERF_REAL"{hashes};\r\n'
    ).encode()
    code, markers = module._rust_code_views(raw, "fixture.rs")
    assert len(code) == len(markers) == len(raw)
    assert code.count(b"\r\n") == markers.count(b"\r\n") == raw.count(b"\r\n")
    assert b"canonical_options" not in code
    assert b"canonical_options" in markers
    assert b"/// @env description:" not in code
    assert b"/// @env description:" in markers
    assert b"AIPERF_REAL" not in code

    original_text = raw.decode("utf-8")
    code_text = code.decode("utf-8")
    assert len(raw) > len(original_text)
    literal = module.STRING.search(code_text, code_text.index("const REAL_ENV"))
    assert literal is not None
    raw_literal = original_text[literal.start() : literal.end()]
    assert raw_literal == f'r{hashes}"AIPERF_REAL"{hashes}'
    assert module._decode_string(raw_literal) == "AIPERF_REAL"


@pytest.mark.parametrize("mode", [0o640, 0o644])
def test_write_check_and_meaningful_mutations(
    tmp_path: Path, source_only_env: tuple[dict[str, str], Path], mode: int
) -> None:
    root, source, document = make_source_repo(tmp_path)
    document.chmod(mode)
    lock = (root / "Cargo.lock").read_bytes()
    original_mode = stat.S_IMODE(document.stat().st_mode)
    assert original_mode & stat.S_IWRITE
    result = run_generator(root, "--write", source_only_env)
    assert result.returncode == 0, result.stderr
    content = document.read_bytes()
    text = content.decode("utf-8")
    assert content.startswith(DOCUMENT_HEADER)
    assert content.count(DOCUMENT_HEADER) == 1
    assert "regenerate after committing" not in text
    assert "regenerate with `make generate-env-vars-docs-rust` and commit" in text
    assert "source-level union" in text
    assert "target, Cargo features, and compiled role" in text
    assert (
        "| `AIPERF_STATIC_TEST_SETTING` | string \\| unicode ☃ | none | `settings.rs` | First \\| description. |"
        in text
    )
    assert "| `random_seed` | `AIPERF_RANDOM_SEED` | u64 |" in text
    assert "| `foo.a_p_i_host` | `AIPERF_API_HOST` | string |" in text
    assert (
        "| `dataset.turns.mean` | `AIPERF_DATASET__TURNS__MEAN` | f64 (finite) |"
        in text
    )
    assert "| `dataset.foo._a_p_i_host` | `AIPERF_DATASET_CASE` | string |" in text
    assert (
        "| `metrics.tdigest_compression` | `AIPERF_METRICS_TDIGEST_COMPRESSION` | integer (20..=10000) |"
        in text
    )
    assert run_generator(root, "--check", source_only_env).returncode == 0
    assert stat.S_IMODE(document.stat().st_mode) == original_mode
    if os.name != "nt":
        assert original_mode == mode

    source.write_text(
        source.read_text()
        .replace("default: none", 'default: "none"')
        .replace("First |", "Changed |")
    )
    (root / "crates/aiperf/src/null_default.rs").write_text(
        "/// @env type: string\n/// @env default: null\n"
        "/// @env description: Null sentinel declaration.\n"
        'const NULL_DEFAULT_ENV: &str = "AIPERF_NULL_DEFAULT";\n'
    )
    stale = run_generator(root, "--check", source_only_env)
    assert stale.returncode == 1
    assert "stale" in stale.stderr
    assert document.read_bytes() == content
    assert run_generator(root, "--write", source_only_env).returncode == 0
    text = document.read_text(encoding="utf-8")
    assert (
        "| `AIPERF_STATIC_TEST_SETTING` | string \\| unicode ☃ | `none` | `settings.rs` | Changed \\| description. |"
        in text
    )
    assert (
        "| `AIPERF_NULL_DEFAULT` | string | none | `null_default.rs` | Null sentinel declaration. |"
        in text
    )
    assert run_generator(root, "--check", source_only_env).returncode == 0
    assert (root / "Cargo.lock").read_bytes() == lock
    assert list(document.parent.iterdir()) == [document]


def test_raw_multiline_const_and_duplicate_names_across_files(
    tmp_path: Path, source_only_env: tuple[dict[str, str], Path]
) -> None:
    root, source, document = make_source_repo(tmp_path)
    source.write_text(
        source.read_text().replace(
            'pub const SETTING_ENV: &str = "AIPERF_STATIC_TEST_SETTING";',
            'pub(crate) const SETTING_ENV:\n    &\'static str =\n    r#"AIPERF_STATIC_TEST_SETTING"#;',
        )
    )
    (source.parent / "other.rs").write_text(
        "/// @env type: string\n"
        '/// @env default: "none"\n'
        "/// @env description: Second independent declaration.\n"
        'const OTHER_ENV: &str = "AIPERF_STATIC_TEST_SETTING";\n'
    )
    result = run_generator(root, "--write", source_only_env)
    assert result.returncode == 0, result.stderr
    rows = [
        line
        for line in document.read_text().splitlines()
        if "AIPERF_STATIC_TEST_SETTING`" in line
    ]
    assert len(rows) == 2
    assert "`other.rs`" in rows[0] and "`settings.rs`" in rows[1]
    assert rows[0].count("`none`") == 1


def test_doc_metadata_unescapes_quotes(
    tmp_path: Path, source_only_env: tuple[dict[str, str], Path]
) -> None:
    root, source, document = make_source_repo(tmp_path)
    source.write_text(source.read_text().replace("type: string", 'type: \\"string\\"'))
    result = run_generator(root, "--write", source_only_env)
    assert result.returncode == 0, result.stderr
    assert (
        '| `AIPERF_STATIC_TEST_SETTING` | "string" \\| unicode ☃ |'
        in document.read_text()
    )


def test_shared_const_alias_is_unique_and_source_bound(
    tmp_path: Path, source_only_env: tuple[dict[str, str], Path]
) -> None:
    root, source, document = make_source_repo(tmp_path)
    (source.parent / "constants.rs").write_text(
        'pub const SHARED_ENV: &\'static str = "AIPERF_SHARED_SETTING";\n'
    )
    source.write_text(
        source.read_text()
        + (
            "/// @env type: bool\n/// @env default: false\n"
            "/// @env description: Shared declaration alias.\n"
            "pub const ALIAS_ENV: &str = crate::SHARED_ENV;\n"
        )
    )
    result = run_generator(root, "--write", source_only_env)
    assert result.returncode == 0, result.stderr
    assert "`AIPERF_SHARED_SETTING`" in document.read_text()
    (source.parent / "ambiguous.rs").write_text(
        'pub const SHARED_ENV: &str = "AIPERF_OTHER_SETTING";\n'
    )
    original = document.read_bytes()
    ambiguous = run_generator(root, "--write", source_only_env)
    assert ambiguous.returncode == 1
    assert "uniquely resolve" in ambiguous.stderr
    assert document.read_bytes() == original


def test_noncode_constructs_are_ignored_with_discovery_parity(
    tmp_path: Path,
    source_only_env: tuple[dict[str, str], Path],
    rg_only_env: tuple[dict[str, str], Path],
) -> None:
    root, source, _ = make_source_repo(tmp_path)
    hashes = "#" * 9
    source.write_text(
        'const TEXT: &str = r##"ignored\n'
        "#[cfg(unix)]\nmod fake {\n"
        "/// @env type: string\n"
        "/// @env default: none\n"
        "/// @env description: Fake annotation.\n"
        'const FAKE_ENV: &str = "AIPERF_FAKE_ENV";\n'
        '#[doc = "@env type: string"]\n'
        "canonical_options! {\n"
        "owner = root;\n"
        "#[option(\n"
        'env(var = "AIPERF_FAKE_CONFIG", type_hint = "u64", apply = fake),\n'
        'yaml(canonical = "fakeConfig"),\n'
        ")]\n"
        "fake_config: Option<u64>;\n"
        '}\n"##;\n'
        "/// @env type: string\n"
        "/// @env default: none\n"
        "/// @env description: Real declaration.\n"
        f'const SETTING_ENV: &str = r{hashes}"AIPERF_STATIC_TEST_SETTING"{hashes};\n'
    )
    results, content = run_both_discovery_modes(
        root, "--write", source_only_env, rg_only_env
    )
    for result in results:
        assert result.returncode == 0, result.stderr
    assert (
        b"| `AIPERF_STATIC_TEST_SETTING` | string | none | `settings.rs` | Real declaration. |"
        in content
    )
    assert b"AIPERF_FAKE_ENV" not in content
    assert b"AIPERF_FAKE_CONFIG" not in content


def test_doc_description_code_example_does_not_emit_config_fields(
    tmp_path: Path,
    source_only_env: tuple[dict[str, str], Path],
    rg_only_env: tuple[dict[str, str], Path],
) -> None:
    root, source, _ = make_source_repo(tmp_path)
    source.write_text(
        "/// @env type: string\n"
        "/// @env default: none\n"
        "/// @env description: Unicode ☃ example: canonical_options! { owner = root; "
        '#[option(env(var = "AIPERF_FAKE_CONFIG", type_hint = "u64", apply = fake), '
        'yaml(canonical = "fakeConfig"))] fake_config: Option<u64>; }\n'
        'const SETTING_ENV: &str = "AIPERF_STATIC_TEST_SETTING";\n'
    )
    results, content = run_both_discovery_modes(
        root, "--write", source_only_env, rg_only_env
    )
    for result in results:
        assert result.returncode == 0, result.stderr
    assert b"| `AIPERF_STATIC_TEST_SETTING` | string | none |" in content
    assert b"| `fake_config` | `AIPERF_FAKE_CONFIG` | u64 |" not in content
    assert b"Unicode \xe2\x98\x83 example: canonical_options!" in content


def test_raw_string_alias_does_not_define_constant_with_discovery_parity(
    tmp_path: Path,
    source_only_env: tuple[dict[str, str], Path],
    rg_only_env: tuple[dict[str, str], Path],
) -> None:
    root, source, document = make_source_repo(tmp_path)
    source.write_text(
        'const TEXT: &str = r##"ignored\n'
        'pub const SHARED_ENV: &str = "AIPERF_FAKE_ALIAS";\n'
        '"##;\n'
        "/// @env type: string\n"
        "/// @env default: none\n"
        "/// @env description: Alias must not resolve into a string literal.\n"
        "pub const ALIAS_ENV: &str = crate::SHARED_ENV;\n"
    )
    original = document.read_bytes()
    results, content = run_both_discovery_modes(
        root, "--write", source_only_env, rg_only_env
    )
    for result in results:
        assert result.returncode == 1
        assert "cannot uniquely resolve" in result.stderr
    assert content == original


def test_nested_block_annotation_fails_closed_with_discovery_parity(
    tmp_path: Path,
    source_only_env: tuple[dict[str, str], Path],
    rg_only_env: tuple[dict[str, str], Path],
) -> None:
    root, source, document = make_source_repo(tmp_path)
    source.write_text(
        "/*\n/* nested comment */\n"
        "/// @env type: string\n"
        "/// @env default: none\n"
        "/// @env description: Fake annotation.\n"
        'const FAKE_ENV: &str = "AIPERF_FAKE_SETTING";\n'
        "*/\n"
    )
    original = document.read_bytes()
    results, content = run_both_discovery_modes(
        root, "--write", source_only_env, rg_only_env
    )
    for result in results:
        assert result.returncode == 1
        assert "block comment" in result.stderr
    assert content == original
    assert b"AIPERF_FAKE_SETTING" not in content


def test_noncode_fixed_source_declarations_are_ignored_with_discovery_parity(
    tmp_path: Path,
    source_only_env: tuple[dict[str, str], Path],
    rg_only_env: tuple[dict[str, str], Path],
) -> None:
    root, _, _ = make_source_repo(tmp_path)
    macros = root / "crates/macros/src/lib.rs"
    macros.write_text(
        'const TEXT: &str = r##"\n'
        'fn owner_spec() { if owner == "fake" { OwnerSpec { path_prefix: "fake" } } }\n'
        '"##;\n' + macros.read_text()
    )
    config = root / "crates/workloads/src/resolve/options/config/env.rs"
    config.write_text(
        'const TEXT: &str = r##"\n'
        'pub const SSL_VERIFY_ENV: &str = "AIPERF_FAKE_SSL";\n'
        "pub fn config_env_fields() { fake::FAKE_ENV_BINDINGS; }\n"
        "static ENV_ONLY_FIELDS: &[ConfigEnvField] = &[\n"
        "ConfigEnvField {\n"
        'path: "fake", env_var: "AIPERF_FAKE_CONFIG", type_hint: "fake",\n'
        "}];\n"
        '"##;\n' + config.read_text()
    )
    results, content = run_both_discovery_modes(
        root, "--write", source_only_env, rg_only_env
    )
    for result in results:
        assert result.returncode == 0, result.stderr
    assert b"AIPERF_HTTP_SSL_VERIFY" in content
    assert b"| `random_seed` | `AIPERF_RANDOM_SEED` | u64 |" in content
    assert b"AIPERF_FAKE_SSL" not in content
    assert b"AIPERF_FAKE_CONFIG" not in content


def test_non_env_alias_fails_with_specific_diagnostic(
    tmp_path: Path, source_only_env: tuple[dict[str, str], Path]
) -> None:
    root, source, document = make_source_repo(tmp_path)
    (source.parent / "constants.rs").write_text(
        'pub const SHARED_NAME: &str = "AIPERF_SHARED_SETTING";\n'
    )
    source.write_text(
        source.read_text()
        + (
            "/// @env type: bool\n/// @env default: false\n"
            "/// @env description: Unsupported alias.\n"
            "pub const ALIAS_ENV: &str = crate::SHARED_NAME;\n"
        )
    )
    result = run_generator(root, "--write", source_only_env)
    assert result.returncode == 1
    assert "SHARED_NAME must use an _ENV-suffixed constant" in result.stderr
    assert document.read_bytes() == b"original documentation\n"


def test_adjacent_const_defaults_track_literal_and_keep_dynamic_prose(
    tmp_path: Path, source_only_env: tuple[dict[str, str], Path]
) -> None:
    root, source, document = make_source_repo(tmp_path)
    adjacent = source.parent / "adjacent.rs"
    adjacent.write_text(
        "/// @env type: u32\n/// @env default: const\n"
        "/// @env description: Runtime-owned retry default.\n"
        'const RETRIES_ENV: &str = "AIPERF_CONST_RETRIES";\n'
        "/// The adjacent owner; same-named constants elsewhere are irrelevant.\n"
        "pub(crate) const DEFAULT_RETRIES: u32 = 1_000u32;\n"
        "/// @env type: bool\n/// @env default: const\n"
        "/// @env description: Runtime-owned boolean default.\n"
        'const ENABLED_ENV: &str = "AIPERF_CONST_ENABLED";\n'
        "const DEFAULT_ENABLED: bool = true;\n"
        "/// @env type: string\n/// @env default: const\n"
        "/// @env description: Runtime-owned string default.\n"
        'const LABEL_ENV: &str = "AIPERF_CONST_LABEL";\n'
        'const DEFAULT_LABEL: &str = "token";\n'
        "/// @env type: string\n/// @env default: const\n"
        "/// @env description: Runtime-owned empty-string default.\n"
        'const EMPTY_ENV: &str = "AIPERF_CONST_EMPTY";\n'
        'const DEFAULT_EMPTY: &str = "";\n'
        "/// @env type: string\n/// @env default: derived from the selected UI\n"
        "/// @env description: Computed defaults retain their prose.\n"
        'const DYNAMIC_ENV: &str = "AIPERF_DYNAMIC_DEFAULT";\n'
    )
    (source.parent / "other.rs").write_text("const DEFAULT_RETRIES: u32 = 9_999;\n")
    result = run_generator(root, "--write", source_only_env)
    assert result.returncode == 0, result.stderr
    text = document.read_text()
    assert "| `AIPERF_CONST_RETRIES` | u32 | `1000` |" in text
    assert "`9999`" not in text
    assert "| `AIPERF_CONST_ENABLED` | bool | `true` |" in text
    assert "| `AIPERF_CONST_LABEL` | string | `token` |" in text
    assert "| `AIPERF_CONST_EMPTY` | string | `` |" in text
    assert (
        "| `AIPERF_DYNAMIC_DEFAULT` | string | `derived from the selected UI` |" in text
    )

    adjacent.write_text(adjacent.read_text().replace("1_000u32", "2_000u32"))
    result = run_generator(root, "--write", source_only_env)
    assert result.returncode == 0, result.stderr
    text = document.read_text()
    assert "| `AIPERF_CONST_RETRIES` | u32 | `2000` |" in text
    assert "| `AIPERF_CONST_RETRIES` | u32 | `1000` |" not in text


@pytest.mark.parametrize(
    "declaration,diagnostic",
    [
        (
            '#[cfg(feature = "optional")]\nconst DEFAULT_RETRIES: u32 = 1_000;\n',
            "expected adjacent",
        ),
        ("const DEFAULT_RETRIES: u32 = 500 + 500;\n", "single-line scalar"),
        ('const DEFAULT_LABEL: &str = "first\nsecond";\n', "single-line scalar"),
        ("const OTHER: u32 = 1_000;\n", "expected adjacent"),
        ("const RETRIES_DEFAULT: u32 = 1_000;\n", "expected adjacent"),
        ("const DEFAULT_RETRIES:\n    u32 = 1_000;\n", "expected adjacent"),
    ],
)
def test_unsupported_adjacent_defaults_fail_closed(
    tmp_path: Path,
    source_only_env: tuple[dict[str, str], Path],
    declaration: str,
    diagnostic: str,
) -> None:
    root, source, document = make_source_repo(tmp_path)
    (source.parent / "adjacent.rs").write_text(
        "/// @env type: u32\n/// @env default: const\n"
        "/// @env description: Invalid adjacent default declaration.\n"
        'const RETRIES_ENV: &str = "AIPERF_CONST_RETRIES";\n' + declaration
    )
    result = run_generator(root, "--write", source_only_env)
    assert result.returncode == 1
    assert diagnostic in result.stderr
    assert document.read_bytes() == b"original documentation\n"


@pytest.mark.parametrize(
    "marker", ["const crate::DEFAULT_RETRIES", "const\t", " const", "const "]
)
def test_malformed_default_markers_fail_closed(
    tmp_path: Path, source_only_env: tuple[dict[str, str], Path], marker: str
) -> None:
    root, source, document = make_source_repo(tmp_path)
    (source.parent / "adjacent.rs").write_text(
        f"/// @env type: u32\n/// @env default: {marker}\n"
        "/// @env description: The marker must be exactly const.\n"
        'const RETRIES_ENV: &str = "AIPERF_CONST_RETRIES";\n'
        "const DEFAULT_RETRIES: u32 = 1_000;\n"
    )
    result = run_generator(root, "--write", source_only_env)
    assert result.returncode == 1
    assert "exactly 'const'" in result.stderr
    assert document.read_bytes() == b"original documentation\n"


def test_new_workspace_product_crate_is_included(
    tmp_path: Path,
    source_only_env: tuple[dict[str, str], Path],
    rg_only_env: tuple[dict[str, str], Path],
) -> None:
    root, _, document = make_source_repo(tmp_path)
    manifest = root / "Cargo.toml"
    manifest.write_text(
        manifest.read_text().replace(
            '"crates/macros"]', '"crates/macros", "crates/nested/new"]'
        )
    )
    (root / "crates/nested/new/Cargo.toml").parent.mkdir(parents=True)
    (root / "crates/nested/new/Cargo.toml").write_text(
        '[package]\nname = "aiperf-new"\nversion = "0.0.0"\n'
    )
    (root / "crates/nested/new/src").mkdir()
    (root / "crates/nested/new/src/lib.rs").write_text(
        "/// @env type: bool\n/// @env default: true\n"
        "/// @env description: New workspace product declaration.\n"
        'const NEW_PRODUCT_ENV: &str = "AIPERF_NEW_PRODUCT";\n'
    )
    result = run_generator(root, "--write", source_only_env)
    assert result.returncode == 0, result.stderr
    expected = document.read_bytes()
    assert "## aiperf-new\n" in document.read_text()
    assert "AIPERF_NEW_PRODUCT" in document.read_text()

    accelerated = run_generator(root, "--write", rg_only_env)
    assert accelerated.returncode == 0, accelerated.stderr
    assert document.read_bytes() == expected


def test_workspace_member_glob_fails_closed(
    tmp_path: Path, source_only_env: tuple[dict[str, str], Path]
) -> None:
    root, _, document = make_source_repo(tmp_path)
    manifest = root / "Cargo.toml"
    manifest.write_text(manifest.read_text().replace('"crates/macros"', '"crates/*"'))
    result = run_generator(root, "--write", source_only_env)
    assert result.returncode == 1
    assert "unsupported workspace member glob" in result.stderr
    assert document.read_bytes() == b"original documentation\n"


def test_test_named_production_modules_are_preserved(
    tmp_path: Path, source_only_env: tuple[dict[str, str], Path]
) -> None:
    root, _, document = make_source_repo(tmp_path)
    declarations = {
        "tests.rs": ("TEST_MODULE_ENV", "AIPERF_TEST_MODULE"),
        "load_test.rs": ("LOAD_TEST_ENV", "AIPERF_LOAD_TEST"),
        "tests/prod.rs": ("PROD_ENV", "AIPERF_PROD_MODULE"),
    }
    for relative, (constant, name) in declarations.items():
        path = root / "crates/aiperf/src" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "/// @env type: bool\n/// @env default: true\n"
            f"/// @env description: Production declaration for {name}.\n"
            f'const {constant}: &str = "{name}";\n'
        )
    result = run_generator(root, "--write", source_only_env)
    assert result.returncode == 0, result.stderr
    text = document.read_text()
    for _, name in declarations.values():
        assert name in text


@pytest.mark.parametrize(
    "old,new",
    [
        ("/// @env", "//! @env"),
        ("/// @env", "///  @env"),
        (
            "/// @env description: First | description.",
            "///   @env description: First | description.",
        ),
        (
            "/// @env description: First | description.",
            "///\t@env description: First | description.",
        ),
        (
            "/// @env description: First | description.",
            "///@env description: First | description.",
        ),
        ("/// @env default: none", "/// @env type: duplicate"),
        ("/// @env description: First | description.\n", ""),
        ('= "AIPERF_STATIC_TEST_SETTING";', '= format!("AIPERF_STATIC_TEST_SETTING");'),
        ('= "AIPERF_STATIC_TEST_SETTING";', '= r#"AIPERF_STATIC_TEST_SETTING";'),
        ("/// @env default: none", '/// @env default: "none'),
        ('= "AIPERF_STATIC_TEST_SETTING";', '= "lowercase";'),
        ('= "AIPERF_STATIC_TEST_SETTING";', '= "AIPERF\\u{41}_SETTING";'),
        ('= "AIPERF_STATIC_TEST_SETTING";', '= "AIPERF_STATIC_TEST_SETTING"'),
    ],
)
def test_malformed_annotations_fail_closed(
    tmp_path: Path, source_only_env: tuple[dict[str, str], Path], old: str, new: str
) -> None:
    root, source, document = make_source_repo(tmp_path)
    source.write_text(source.read_text().replace(old, new))
    original = document.read_bytes()
    result = run_generator(root, "--write", source_only_env)
    assert result.returncode == 1
    assert "generator failed" in result.stderr
    assert "Traceback" not in result.stderr
    assert document.read_bytes() == original
    assert list(document.parent.iterdir()) == [document]


@pytest.mark.parametrize(
    "wrapper,succeeds,rendered",
    [
        ("#[cfg(test)]\n{}", True, False),
        ('#[cfg(feature = "optional")]\n{}', False, False),
        ('#[cfg(feature = "a]b")]\n{}', False, False),
        ('#[cfg(feature = r#"a]b"#)]\n{}', False, False),
        ('#[cfg_attr(test, doc = "docs [link]")]\n{}', False, False),
        (
            '#[cfg(test)]\n#[allow(dead_code, reason = "use [macro]")]\n{}',
            True,
            False,
        ),
        (
            '#[cfg(unix)]\n#[allow(dead_code, reason = "use [macro]")]\n{}',
            False,
            False,
        ),
        ('#[cfg(test)]\n#[doc = "See [the docs]"]\n{}', True, False),
        ('#[cfg(unix)]\n#[doc = "See [the docs]"]\n{}', False, False),
        ("#[cfg(test)]\nmod tests {{\n{}\n}}\n", True, False),
        ("#[cfg(unix)]\nmod platform {{\n{}\n}}\n", False, False),
        ("/// Documentation mentions `#[cfg(test)]`.\n{}", True, True),
    ],
)
def test_annotation_cfg_and_feature_handling(
    tmp_path: Path,
    source_only_env: tuple[dict[str, str], Path],
    wrapper: str,
    succeeds: bool,
    rendered: bool,
) -> None:
    root, source, document = make_source_repo(tmp_path)
    body = source.read_text()
    if wrapper.startswith("#[cfg"):
        body = (
            "\n".join("    " + line if line else line for line in body.splitlines())
            + "\n"
            if "mod " in wrapper
            else body
        )
    source.write_text(wrapper.format(body))
    result = run_generator(root, "--write", source_only_env)
    assert (result.returncode == 0) == succeeds, result.stderr
    if succeeds:
        assert ("`AIPERF_STATIC_TEST_SETTING`" in document.read_text()) == rendered
    else:
        assert "conditional" in result.stderr
        assert document.read_bytes() == b"original documentation\n"


@pytest.mark.parametrize("predicate", ["test", 'feature = "optional"'])
def test_conditional_braceless_item_does_not_taint_later_declaration(
    tmp_path: Path, source_only_env: tuple[dict[str, str], Path], predicate: str
) -> None:
    """A cfg on a `;`-terminated item must not claim the next block's body.

    Taking the first `{` after any earlier cfg attribute as that item's body
    would classify a production annotation inside a later block as test-only
    (or reject it as conditional).
    """
    root, source, document = make_source_repo(tmp_path)
    body = "\n".join(
        "    " + line if line else line for line in source.read_text().splitlines()
    )
    source.write_text(
        "pub mod labels {\n"
        f"    #[cfg({predicate})]\n"
        '    pub const PARENT: &str = "aiperf.nvidia.com/parent";\n'
        "    pub const SWEEP: [u8; 2] = [0; 2];\n"
        "}\n\n"
        "pub mod sidecar {\n" + body + "\n}\n"
    )
    result = run_generator(root, "--write", source_only_env)
    assert result.returncode == 0, result.stderr
    assert "`AIPERF_STATIC_TEST_SETTING`" in document.read_text()


@pytest.mark.parametrize(
    "predicate,succeeds",
    [("test", True), ('feature = "optional"', False)],
)
def test_conditional_item_macro_body_encloses_its_declarations(
    tmp_path: Path,
    source_only_env: tuple[dict[str, str], Path],
    predicate: str,
    succeeds: bool,
) -> None:
    """Braces nested in an item macro's parentheses belong to the attached item.

    A braceless-item scan that stops at the macro's closing `;` would classify a
    declaration inside `#[cfg(test)] wrap!(mod settings { ... });` as
    production.
    """
    root, source, document = make_source_repo(tmp_path)
    body = "\n".join(
        "    " + line if line else line for line in source.read_text().splitlines()
    )
    source.write_text(
        f"#[cfg({predicate})]\nwrap!(mod settings {{\n" + body + "\n});\n"
    )
    result = run_generator(root, "--write", source_only_env)
    assert (result.returncode == 0) == succeeds, result.stderr
    if succeeds:
        assert "AIPERF_STATIC_TEST_SETTING" not in document.read_text()
    else:
        assert "conditional" in result.stderr


@pytest.mark.parametrize("predicate", ["test", 'feature = "optional"'])
def test_conditional_negation_is_not_an_item_macro(
    tmp_path: Path, source_only_env: tuple[dict[str, str], Path], predicate: str
) -> None:
    """`!(...)` after `=` is logical negation, not a macro body.

    Treating `const FLAG: bool = !(false);` as an invocation whose
    parenthesized body encloses the next block would classify a later
    production annotation as conditional.
    """
    root, source, document = make_source_repo(tmp_path)
    body = "\n".join(
        "    " + line if line else line for line in source.read_text().splitlines()
    )
    source.write_text(
        f"#[cfg({predicate})]\nconst FLAG: bool = !(false);\n\n"
        "pub mod settings {\n" + body + "\n}\n"
    )
    result = run_generator(root, "--write", source_only_env)
    assert result.returncode == 0, result.stderr
    assert "`AIPERF_STATIC_TEST_SETTING`" in document.read_text()


def test_unrelated_conditional_function_does_not_taint_declaration(
    tmp_path: Path, source_only_env: tuple[dict[str, str], Path]
) -> None:
    root, source, document = make_source_repo(tmp_path)
    source.write_text(
        '#[cfg(any(feature = "optional", test))]\n'
        "fn optional_helper() {}\n\n"
        '#[allow(dead_code, reason = "documented without the feature")]\n'
        + source.read_text()
    )
    result = run_generator(root, "--write", source_only_env)
    assert result.returncode == 0, result.stderr
    assert "AIPERF_STATIC_TEST_SETTING" in document.read_text()


@pytest.mark.parametrize(
    "predicate,succeeds",
    [("test", True), ('feature = "optional"', False), ("any()", False)],
)
def test_conditional_canonical_option_is_skipped_or_rejected(
    tmp_path: Path,
    source_only_env: tuple[dict[str, str], Path],
    predicate: str,
    succeeds: bool,
) -> None:
    root, _, document = make_source_repo(tmp_path)
    options = root / "crates/workloads/src/resolve/options/canonical_options/root.rs"
    options.write_text(
        options.read_text().replace(
            "}\n",
            "    #[cfg(" + predicate + ")]\n"
            '    #[option(env(var = "AIPERF_TEST_ONLY", type_hint = "bool", apply = fake))]\n'
            "    test_only: Option<bool>;\n"
            "}\n",
            1,
        )
    )
    result = run_generator(root, "--write", source_only_env)
    assert (result.returncode == 0) == succeeds, result.stderr
    if succeeds:
        assert "AIPERF_TEST_ONLY" not in document.read_text()
    else:
        assert "conditional" in result.stderr
        assert document.read_bytes() == b"original documentation\n"


def test_malformed_config_declarations_preserve_document(
    tmp_path: Path, source_only_env: tuple[dict[str, str], Path]
) -> None:
    root, _, document = make_source_repo(tmp_path)
    options = root / "crates/workloads/src/resolve/options/canonical_options/root.rs"
    options.write_text(options.read_text().replace(", apply = fake", ""))
    result = run_generator(root, "--check", source_only_env)
    assert result.returncode == 1
    assert "unsupported env declaration" in result.stderr
    assert document.read_bytes() == b"original documentation\n"


def test_optional_rg_discovery_matches_stdlib_fallback(
    tmp_path: Path,
    source_only_env: tuple[dict[str, str], Path],
    rg_only_env: tuple[dict[str, str], Path],
) -> None:
    root, _, document = make_source_repo(tmp_path)
    fallback = run_generator(root, "--write", source_only_env)
    assert fallback.returncode == 0, fallback.stderr
    expected = document.read_bytes()
    document.write_bytes(b"original documentation\n")
    accelerated = run_generator(root, "--write", rg_only_env)
    assert accelerated.returncode == 0, accelerated.stderr
    assert document.read_bytes() == expected

    (root / ".gitignore").write_text("crates/aiperf/src/untracked.rs\n")
    (root / "crates/aiperf/src/untracked.rs").write_text(
        "/// @env type: bool\n/// @env default: false\n"
        "/// @env description: Ignored-file declaration.\n"
        'const UNTRACKED_ENV: &str = "AIPERF_UNTRACKED_SETTING";\n'
    )
    fallback = run_generator(root, "--write", source_only_env)
    assert fallback.returncode == 0, fallback.stderr
    expected = document.read_bytes()
    document.write_bytes(b"original documentation\n")
    accelerated = run_generator(root, "--write", rg_only_env)
    assert accelerated.returncode == 0, accelerated.stderr
    assert document.read_bytes() == expected
    assert "AIPERF_UNTRACKED_SETTING" in document.read_text()


@pytest.mark.skipif(
    os.name == "nt", reason="the instrumented ripgrep wrapper requires a Unix shebang"
)
def test_rg_ignores_config_and_discovers_binary_sources(
    tmp_path: Path, rg_only_env: tuple[dict[str, str], Path]
) -> None:
    root, _, document = make_source_repo(tmp_path)
    executable = shutil.which("rg")
    assert executable is not None
    arguments = tmp_path / "rg-arguments"
    script = tmp_path / "rg"
    script.write_text(
        f"#!{sys.executable}\n"
        "import os\n"
        "import sys\n"
        "from pathlib import Path\n"
        f"Path({str(arguments)!r}).write_text('\\0'.join(sys.argv[1:]))\n"
        f"os.execv({executable!r}, [{executable!r}, *sys.argv[1:]])\n"
    )
    script.chmod(0o755)
    config = tmp_path / "rg-config"
    config.write_text("--not-a-real-ripgrep-option\n")
    env = {
        **rg_only_env[0],
        "PATH": os.fspath(tmp_path),
        "RIPGREP_CONFIG_PATH": os.fspath(config),
    }
    (root / "crates/aiperf/src/binary.rs").write_bytes(
        b"/// @env type: bool\n/// @env default: true\n"
        b"/// @env description: Binary-suffixed declaration.\n"
        b'const BINARY_ENV: &str = "AIPERF_BINARY_SETTING";\n\0tail\n'
    )
    result = run_generator(root, "--write", (env, rg_only_env[1]))
    assert result.returncode == 0, result.stderr
    assert "AIPERF_BINARY_SETTING" in document.read_text()
    invoked = arguments.read_text().split("\0")
    assert "--no-config" in invoked
    assert "--text" in invoked


def test_rg_and_fallback_have_identical_canonical_ordering(
    tmp_path: Path,
    source_only_env: tuple[dict[str, str], Path],
    rg_only_env: tuple[dict[str, str], Path],
) -> None:
    root, _, document = make_source_repo(tmp_path)
    base = root / "crates/workloads/src/resolve/options/canonical_options"
    for filename, name in (
        ("z_second.rs", "AIPERF_ORDER_SECOND"),
        ("a_first.rs", "AIPERF_ORDER_FIRST"),
    ):
        (base / filename).write_text(
            "canonical_options! {\nowner = root;\n#[option(\n"
            f'env(var = "{name}", type_hint = "u64", apply = fake),\n'
            'yaml(canonical = "orderValue"),\n)]\norder_value: Option<u64>;\n}\n'
        )
    fallback = run_generator(root, "--write", source_only_env)
    assert fallback.returncode == 0, fallback.stderr
    expected = document.read_bytes()
    accelerated = run_generator(root, "--write", rg_only_env)
    assert accelerated.returncode == 0, accelerated.stderr
    assert document.read_bytes() == expected


def test_symlinked_files_are_skipped_and_source_roots_fail_closed(
    tmp_path: Path,
    source_only_env: tuple[dict[str, str], Path],
    rg_only_env: tuple[dict[str, str], Path],
) -> None:
    root, source, document = make_source_repo(tmp_path)
    source_root = source.parent
    target = tmp_path / "outside.rs"
    target.write_text(
        "/// @env type: bool\n/// @env default: true\n"
        "/// @env description: External symlink target.\n"
        'const LINKED_ENV: &str = "AIPERF_LINKED_SETTING";\n'
    )
    try:
        (source_root / "link.rs").symlink_to(target)
    except OSError:
        pytest.skip("symlinks are unavailable")
    for discovery in (source_only_env, rg_only_env):
        result = run_generator(root, "--write", discovery)
        assert result.returncode == 0, result.stderr
        assert "AIPERF_LINKED_SETTING" not in document.read_text()

    member = source_root.parent
    outside_member = tmp_path / "outside-member"
    member.rename(outside_member)
    member.symlink_to(outside_member, target_is_directory=True)
    for discovery in (source_only_env, rg_only_env):
        result = run_generator(root, "--write", discovery)
        assert result.returncode == 1
        assert "symlinked workspace member path" in result.stderr
    member.unlink()
    outside_member.rename(member)

    outside = tmp_path / "outside-src"
    source_root.rename(outside)
    source_root.symlink_to(outside, target_is_directory=True)
    for discovery in (source_only_env, rg_only_env):
        result = run_generator(root, "--write", discovery)
        assert result.returncode == 1
        assert "symlinked source root" in result.stderr


@pytest.mark.parametrize("kind", ["workspace", "member", "fixed-source"])
def test_symlinked_required_files_fail_closed(
    tmp_path: Path,
    source_only_env: tuple[dict[str, str], Path],
    rg_only_env: tuple[dict[str, str], Path],
    kind: str,
) -> None:
    root, _, document = make_source_repo(tmp_path)
    path = {
        "workspace": root / "Cargo.toml",
        "member": root / "crates/aiperf/Cargo.toml",
        "fixed-source": root / "crates/macros/src/lib.rs",
    }[kind]
    outside = tmp_path / f"outside-{kind}"
    path.rename(outside)
    try:
        path.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are unavailable")
    for discovery in (source_only_env, rg_only_env):
        result = run_generator(root, "--write", discovery)
        assert result.returncode == 1
        assert "symlinked required file" in result.stderr
        assert document.read_bytes() == b"original documentation\n"


def test_empty_product_source_roots_fail_closed(
    tmp_path: Path,
    source_only_env: tuple[dict[str, str], Path],
    rg_only_env: tuple[dict[str, str], Path],
) -> None:
    root, _, document = make_source_repo(tmp_path)
    (root / "Cargo.toml").write_text('[workspace]\nmembers = ["crates/macros"]\n')
    for discovery in (source_only_env, rg_only_env):
        result = run_generator(root, "--write", discovery)
        assert result.returncode == 1
        assert "no product source roots" in result.stderr
        assert document.read_bytes() == b"original documentation\n"


def test_invalid_utf8_has_source_diagnostic_in_both_modes(
    tmp_path: Path,
    source_only_env: tuple[dict[str, str], Path],
    rg_only_env: tuple[dict[str, str], Path],
) -> None:
    root, source, document = make_source_repo(tmp_path)
    (source.parent / "bad.rs").write_bytes(b"/// @env type: string\n\xff\n")
    for discovery in (source_only_env, rg_only_env):
        result = run_generator(root, "--write", discovery)
        assert result.returncode == 1
        assert "crates/aiperf/src/bad.rs:2: invalid UTF-8" in result.stderr
        assert "Traceback" not in result.stderr
        assert document.read_bytes() == b"original documentation\n"


def test_incidental_env_prose_is_not_rejected(
    tmp_path: Path, source_only_env: tuple[dict[str, str], Path]
) -> None:
    root, source, _ = make_source_repo(tmp_path)
    (source.parent / "prose.rs").write_text(
        "/** This explains the @env type: string marker. */\n"
        "/* Ordinary prose\n * explains the @env default: null marker inline.\n */\n"
        '#[doc = "Ordinary prose mentions @env conventions."]\n'
        'const PROSE: &str = "not metadata";\n'
    )
    result = run_generator(root, "--write", source_only_env)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "declaration",
    [
        "//! @env type: string\n",
        "/** @env type: string */\n",
        "/* @env type: string */\n",
        "/**\n * @env type: string\n */\n",
        '#[doc = "@env type: string"]\n',
        '#[doc = "prefix @env type: string"]\n',
        '#[doc = "array[0] @env type: string"]\n',
        '#[doc = r#"array[0] @env type: string"#]\n',
        '#[doc = concat!("prefix ", "@env type: string")]\n',
        '#[doc = concat!("array[0] ", "@env type: string")]\n',
        '#[doc = concat!(\n"prefix ",\n"@env type: string"\n)]\n',
    ],
)
def test_marker_only_file_fails_in_both_discovery_modes(
    tmp_path: Path,
    source_only_env: tuple[dict[str, str], Path],
    rg_only_env: tuple[dict[str, str], Path],
    declaration: str,
) -> None:
    root, _, document = make_source_repo(tmp_path)
    (root / "crates/aiperf/src/bad.rs").write_text(declaration)
    fallback = run_generator(root, "--write", source_only_env)
    assert fallback.returncode == 1
    assert "unsupported @env marker" in fallback.stderr

    accelerated = run_generator(root, "--write", rg_only_env)
    assert accelerated.returncode == 1
    assert "unsupported @env marker" in accelerated.stderr
    assert document.read_bytes() == b"original documentation\n"


def test_real_document_has_direct_alias_and_config_positive_controls(
    source_only_env: tuple[dict[str, str], Path],
) -> None:
    # The full-workspace scan needs more than the small fixtures' 10s budget
    # under parallel CI, so it gets a larger, still-bounded allowance.
    result = run_generator(REPO_ROOT, "--check", source_only_env, timeout=60)
    assert result.returncode == 0, result.stderr
    text = (REPO_ROOT.parent / DOCUMENT).read_text(encoding="utf-8")
    representatives = {
        "aiperf": "AIPERF_CHAT_CONNECT_TIMEOUT",
        "aiperf-core": "AIPERF_ALLOCATION_TIMEOUT_SECONDS",
        "aiperf-engine": "AIPERF_DISTRIBUTED_ARTIFACT_UPLOAD_TIMEOUT",
        "aiperf-kube": "AIPERF_ADMISSION_WEBHOOK_CERT_FILE",
        "aiperf-results": "AIPERF_ACCURACY_GPQA_ANSWER_WINDOW",
        "aiperf-workloads": "AIPERF_ACCURACY_LCB_RELEASE_TAG",
    }
    sections = {
        line[3:]
        for line in text.splitlines()
        if line.startswith("## ") and line != "## Config-v2 environment overlay fields"
    }
    assert sections == set(representatives)
    for package, name in representatives.items():
        section = text.split(f"## {package}\n", 1)[1].split("\n## ", 1)[0]
        assert f"| `{name}` |" in section
    assert "| `AIPERF_CHAT_CONNECT_TIMEOUT` | f64 seconds | `10.0` |" in text
    assert "| `AIPERF_COMPRESSION_GZIP_LEVEL` | u32 (1..=9) | `6` |" in text
    assert "| `random_seed` | `AIPERF_RANDOM_SEED` | u64 |" in text
    assert "source-level union" in text


def test_missing_document_is_stale_and_write_creates_it(
    tmp_path: Path, source_only_env: tuple[dict[str, str], Path]
) -> None:
    root, _, document = make_source_repo(tmp_path)
    document.unlink()
    assert run_generator(root, "--check", source_only_env).returncode == 1
    assert not document.exists()
    result = run_generator(root, "--write", source_only_env)
    assert result.returncode == 0, result.stderr
    assert document.read_bytes().startswith(DOCUMENT_HEADER)
    assert list(document.parent.iterdir()) == [document]
    assert document.parent == root.parent / DOCUMENT.parent
    written = [
        path
        for docs in (root / "docs", root.parent / "docs")
        for path in docs.rglob("*")
        if path.is_file()
    ]
    assert written == [document]
