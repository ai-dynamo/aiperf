# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The new-doc tag gate must not report success without checking anything.

It exists to stop a new guide landing untagged. A gate that returns an empty
candidate list when git fails is worse than no gate: it prints a success line
and a reviewer reasonably believes the docs were inspected.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest
from pytest import param

REPO_ROOT = Path(__file__).resolve().parents[3]
TOOL = REPO_ROOT / "tools/check_docs_e2e_tags.py"


@pytest.fixture(autouse=True)
def _contain_tools_import_side_effects():
    """Undo what importing the gate does to this interpreter.

    Distinct from the shared conftest fixture, which guards the harness
    directory: this one guards ``tools/``. A same-named fixture here would
    shadow that one rather than run alongside it.

    The gate puts the docs-e2e harness directory on ``sys.path`` so it can
    import the harness's flat modules (``parser``, ``utils``, ``constants``).
    Those names are generic, so once imported they shadow any same-named module
    for the rest of the xdist worker -- a later test importing ``parser`` would
    get the harness's rather than its own.
    """
    saved_path = list(sys.path)
    saved_modules = set(sys.modules)
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    try:
        yield
    finally:
        sys.path[:] = saved_path
        for name in set(sys.modules) - saved_modules:
            del sys.modules[name]


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def _repo_with_one_committed_doc(tmp_path: Path) -> Path:
    """A throwaway repo holding a single committed doc, so a doc added on top
    of it is what ``--diff-filter=A`` reports."""
    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True)
    _git(repo.parent, "init", "-q", "-b", "main", str(repo))
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "docs" / "existing.md").write_text("# Existing\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    return repo


def _stage_new_doc(repo: Path, name: str, body: str) -> None:
    (repo / "docs" / name).write_text(body)
    _git(repo, "add", "-A")


UNTAGGED_DOC = "# New\n\n```bash\naiperf profile --model m --url u\n```\n"
TAGGED_DOC = (
    "# New\n\n"
    "<!-- aiperf-run-vllm-default-openai-endpoint-server -->\n"
    "```bash\naiperf profile --model m --url u\n```\n"
    "<!-- /aiperf-run-vllm-default-openai-endpoint-server -->\n"
)


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(TOOL), *args],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )


def test_an_unusable_base_ref_fails_the_gate() -> None:
    result = _run("--base", "definitely-not-a-ref")
    assert result.returncode != 0, (
        "a failed diff must fail the gate; returning no candidates makes it "
        "print success having inspected nothing"
    )
    assert "Refusing to report success" in (result.stdout + result.stderr)


def test_a_usable_base_ref_reaches_a_verdict() -> None:
    """Exit 1 alone proves nothing: a failed diff exits 1 too.

    Assert the run reached a verdict about the docs, so this test cannot pass
    on the very failure the test above is about.

    ``HEAD`` rather than ``origin/main``: the unit-test job checks the branch
    out without a remote-tracking ref, so ``origin/main`` is a bad revision
    there and this would assert on an unavailable base instead of on the gate.
    The earlier version accepted exit 1, which is also what that failure
    returns, so it passed in CI without the tool having inspected one file.
    """
    result = _run("--base", "HEAD")
    output = result.stdout + result.stderr
    assert result.returncode in (0, 1), f"unexpected crash: {result.stderr}"
    assert "Refusing to report success" not in output, (
        f"the diff failed rather than checking any docs: {output}"
    )
    assert "docs-e2e tags" in output, f"no verdict about the docs was printed: {output}"


def test_main_fails_on_a_newly_added_untagged_doc(tmp_path, monkeypatch) -> None:
    """The gate's whole point, exercised through ``main``.

    Every other test here calls a helper directly, so none of them notice if
    the pieces stop being wired together -- a candidate list that never reached
    the offender check would leave all of them green.
    """
    import check_docs_e2e_tags as gate

    repo = _repo_with_one_committed_doc(tmp_path)
    _stage_new_doc(repo, "untagged.md", UNTAGGED_DOC)
    monkeypatch.setattr(gate, "REPO_ROOT", repo)
    monkeypatch.setattr(sys, "argv", ["check_docs_e2e_tags.py", "--base", "HEAD"])

    with pytest.raises(SystemExit) as excinfo:
        gate.main()
    assert excinfo.value.code == 1


def test_main_passes_once_the_same_doc_is_tagged(tmp_path, monkeypatch, capsys) -> None:
    import check_docs_e2e_tags as gate

    repo = _repo_with_one_committed_doc(tmp_path)
    _stage_new_doc(repo, "untagged.md", TAGGED_DOC)
    monkeypatch.setattr(gate, "REPO_ROOT", repo)
    monkeypatch.setattr(sys, "argv", ["check_docs_e2e_tags.py", "--base", "HEAD"])

    gate.main()  # no SystemExit
    assert "carry docs-e2e tags" in capsys.readouterr().out


def test_a_native_binary_guide_is_not_demanded_to_carry_a_tag(
    tmp_path, monkeypatch
) -> None:
    """Pages under ``docs/rust/`` document the native binary, which the
    docs-e2e harness does not install, so a tag there could not be honored."""
    import check_docs_e2e_tags as gate

    repo = _repo_with_one_committed_doc(tmp_path)
    (repo / "docs" / "rust").mkdir()
    _stage_new_doc(repo, "rust/native.md", UNTAGGED_DOC)
    monkeypatch.setattr(gate, "REPO_ROOT", repo)
    monkeypatch.setattr(sys, "argv", ["check_docs_e2e_tags.py", "--base", "HEAD"])

    gate.main()  # no SystemExit


@pytest.mark.parametrize(
    ("rel", "exempt"),
    [
        param(PureWindowsPath("docs\\rust\\native.md"), True, id="windows-native-page"),
        param(PureWindowsPath("docs\\environment-variables.md"), True, id="windows-allowlisted"),
        param(PureWindowsPath("docs\\tutorials\\new.md"), False, id="windows-tutorial"),
        param(PurePosixPath("docs/rust/native.md"), True, id="posix-native-page"),
    ],
)  # fmt: skip
def test_is_exempt_compares_paths_in_posix_form(rel, exempt) -> None:
    """A Windows checkout yields backslash paths; exemption must not depend on
    the host separator."""
    import check_docs_e2e_tags as gate

    assert gate._is_exempt(rel) is exempt


def test_a_kubernetes_guide_is_not_demanded_to_carry_a_tag(
    tmp_path, monkeypatch
) -> None:
    """The harness has no cluster, so ``aiperf kube`` is not runnable here.

    Treating every ``aiperf`` line as runnable made the gate block any new page
    under ``docs/kubernetes/`` until it carried a tag the suite could not act
    on.
    """
    import check_docs_e2e_tags as gate

    repo = _repo_with_one_committed_doc(tmp_path)
    _stage_new_doc(
        repo, "kube.md", "# K\n\n```bash\naiperf kube deploy -f job.yaml\n```\n"
    )
    monkeypatch.setattr(gate, "REPO_ROOT", repo)
    monkeypatch.setattr(sys, "argv", ["check_docs_e2e_tags.py", "--base", "HEAD"])

    gate.main()  # no SystemExit


def test_an_env_prefixed_command_still_counts(tmp_path) -> None:
    """``AIPERF_X=1 aiperf profile ...`` is a profile run, not prose."""
    import check_docs_e2e_tags as gate

    doc = tmp_path / "env.md"
    doc.write_text(
        "# E\n\n```bash\n"
        "AIPERF_HTTP_VIDEO_POLL_INTERVAL=0.5 aiperf profile --model m\n```\n"
    )
    assert gate.has_runnable_command(doc)


def test_added_file_paths_survive_whitespace(tmp_path, monkeypatch) -> None:
    """``--name-only`` quotes paths with spaces; splitting on whitespace shears
    them into fragments that resolve to nothing, silently skipping the very
    file being added."""
    import check_docs_e2e_tags as gate

    captured = {}

    class _Result:
        stdout = "docs/a b.md\x00docs/plain.md\x00"

    def _fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        return _Result()

    monkeypatch.setattr(gate.subprocess, "run", _fake_run)
    files = gate.added_markdown_files("origin/main")

    assert "-z" in captured["cmd"], "must request NUL-delimited output"
    assert Path("docs/a b.md") in files, f"lost the spaced path: {files}"
    assert Path("docs/plain.md") in files


def test_tilde_fenced_commands_are_detected(tmp_path) -> None:
    """CommonMark allows ``~~~``; missing it let a guide slip through untagged."""
    import check_docs_e2e_tags as gate

    doc = tmp_path / "tilde.md"
    doc.write_text("# T\n\n~~~bash\naiperf profile --model m\n~~~\n")
    assert gate.has_runnable_command(doc)


def test_a_shorter_fence_does_not_close_a_longer_one(tmp_path) -> None:
    """A backtick run inside a tilde fence must not end the block early."""
    import check_docs_e2e_tags as gate

    doc = tmp_path / "nested.md"
    doc.write_text("# N\n\n~~~~bash\n```\naiperf profile --model m\n```\n~~~~\n")
    assert gate.has_runnable_command(doc)


def test_prose_outside_a_fence_is_not_a_command(tmp_path) -> None:
    import check_docs_e2e_tags as gate

    doc = tmp_path / "prose.md"
    doc.write_text("# P\n\naiperf profile is the command you run.\n")
    assert not gate.has_runnable_command(doc)


def test_tagging_a_non_aiperf_block_does_not_satisfy_the_gate(tmp_path) -> None:
    """The parser categorises a block by its tag without reading the body.

    A doc could therefore tag an ``echo ok`` block and pass while its real
    ``aiperf profile`` command sat untagged beside it.
    """
    import check_docs_e2e_tags as gate

    doc = tmp_path / "loophole.md"
    doc.write_text(
        "# L\n\n"
        "<!-- aiperf-run-vllm-default-openai-endpoint-server -->\n"
        "```bash\necho ok\n```\n"
        "<!-- /aiperf-run-vllm-default-openai-endpoint-server -->\n\n"
        "```bash\naiperf profile --model m\n```\n"
    )
    assert gate.tagged_run_count(doc) == 0, (
        "a tagged block with no aiperf command must not count as coverage"
    )


def test_editing_an_untagged_backlog_doc_does_not_fail_the_gate(
    tmp_path, monkeypatch
) -> None:
    """``--diff-filter=A`` is load-bearing and nothing else pins it.

    69 committed docs carry runnable commands without tags, tracked separately
    as backlog. Dropping the filter widens the gate from added files to every
    modified one, so a PR that merely edits a prose line in any of them starts
    failing on a tag it was never asked to add.
    """
    import check_docs_e2e_tags as gate

    repo = _repo_with_one_committed_doc(tmp_path)
    (repo / "docs" / "existing.md").write_text(UNTAGGED_DOC)
    _git(repo, "add", "-A")
    monkeypatch.setattr(gate, "REPO_ROOT", repo)
    monkeypatch.setattr(sys, "argv", ["check_docs_e2e_tags.py", "--base", "HEAD"])

    gate.main()  # modified, not added: no SystemExit


def test_an_uppercase_md_extension_is_still_collected(tmp_path, monkeypatch) -> None:
    """``entry.endswith(".md")`` skipped ``.MD`` outright, so a new doc named
    that way escaped the gate however it was written."""
    import check_docs_e2e_tags as gate

    repo = _repo_with_one_committed_doc(tmp_path)
    _stage_new_doc(repo, "Shouty.MD", UNTAGGED_DOC)
    monkeypatch.setattr(gate, "REPO_ROOT", repo)
    monkeypatch.setattr(sys, "argv", ["check_docs_e2e_tags.py", "--base", "HEAD"])

    with pytest.raises(SystemExit) as excinfo:
        gate.main()
    assert excinfo.value.code == 1


@pytest.mark.parametrize(
    "command",
    [
        param("$ aiperf profile --model m", id="shell-prompt"),
        param("uv run aiperf profile --model m", id="uv-run"),
        param("$ uv run aiperf profile --model m", id="prompt-and-uv-run"),
        param("FOO=1 uv run aiperf profile --model m", id="env-then-uv-run"),
    ],
)  # fmt: skip
def test_a_decorated_invocation_still_counts(tmp_path, command: str) -> None:
    """A prompt or a runner in front of the command does not make it prose."""
    import check_docs_e2e_tags as gate

    doc = tmp_path / "decorated.md"
    doc.write_text(f"# D\n\n```bash\n{command}\n```\n")
    assert gate.has_runnable_command(doc)


def test_a_command_split_across_a_continuation_counts(tmp_path) -> None:
    """``aiperf \\`` with ``profile`` on the next line is one command, and
    neither line alone reads as a profile run."""
    import check_docs_e2e_tags as gate

    doc = tmp_path / "wrapped.md"
    doc.write_text("# W\n\n```bash\naiperf \\\n    profile \\\n    --model m\n```\n")
    assert gate.has_runnable_command(doc)


def test_a_non_profile_subcommand_survives_prefix_stripping(tmp_path) -> None:
    """Stripping prefixes must not turn ``aiperf kube`` into a profile run."""
    import check_docs_e2e_tags as gate

    doc = tmp_path / "kube.md"
    doc.write_text("# K\n\n```bash\n$ uv run aiperf kube deploy --name x\n```\n")
    assert not gate.has_runnable_command(doc)
