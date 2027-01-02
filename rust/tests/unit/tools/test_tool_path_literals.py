# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every *non-exempt rooted* repository path fragment in ``tools/**/*.py`` resolves.

A tool that names a ``crates/<x>`` path has two ways to react when that path
does not exist: it fails loudly, or it silently does less. This test makes the second impossible **for the fragments it can extract,
classify as rooted, and is not exempting** -- and only those. It is not a
guarantee that every runtime path a tool builds is checked; the limits below are
part of the contract, not caveats on it.

It scans every string literal in every ``tools/**/*.py`` file -- docstrings
included, since a stale docstring path is drift a reader will trust -- plus
every statically composed ``/`` chain, and asserts:

* every **non-exempt rooted** fragment that names ``crates/<x>/...`` resolves in
  the tree;
* every non-exempt rooted fragment whose **complete** glob syntax the grammar
  supports matches at least one tracked path (a file, or a directory holding a
  tracked file). A glob the grammar cannot read -- ``crates/kept/leaf?.rs``,
  truncated at ``?`` -- is inventoried rather than matched, so it is outside
  this bullet;
* the allowlists stay honest: every entry carries a reason, every entry in
  :data:`ABSENT_PATHS`, :data:`DEFERRED_DEFECTS` and
  :data:`DOCSTRING_EXAMPLES` is genuinely absent, every deferred defect names
  an owner and a completion condition, and every docstring example appears
  **only** in a docstring.

**Exempt from the resolution check**, and named here because a green run would
otherwise look like more than it is: a structural template (``crates/<x>``, a
``<...>`` placeholder) is not a path at all; and a token listed in
:data:`ABSENT_PATHS`, :data:`DEFERRED_DEFECTS` or :data:`DOCSTRING_EXAMPLES` is
bypassed rather than resolved. So a green run means **non-exempt extracted
rooted fragments** hold up.

Three further things are deliberately outside that guarantee, and each has a
test that shows it: a fully dynamic path (no static ``crates/`` prefix) is
invisible; an embedded fragment is not checked as a repository path; and a
deferred defect is allowlisted rather than resolved. Nothing more is claimed.

A ``<...>`` placeholder is a template, not a path, so it is skipped
structurally rather than listed: ``crates/<topic>/[<sub-topic>/]<crate>/`` is
not a path any tool resolves, and a list would have to grow with every new
placeholder a tool writes.

:data:`DOCSTRING_EXAMPLES` is the narrower case of a layout illustration with
no placeholder -- ``crates/a/b/Cargo.toml`` in the ancestor-rule docstring.
Each such token must appear *only* inside a docstring, so an example can never
hide a path that code actually resolves.

What this scan sees, and what it does not -- stated, not assumed:

* adjacent string literals that Python concatenates at parse time **are**
  covered: the AST holds the joined value;
* statically composed ``/`` chains **are** covered -- ``ROOT / "crates" /
  "a" / "b.rs"`` and ``Path("crates") / "a" / "b.rs"`` both yield
  ``crates/a/b.rs`` -- but only the run of *consecutive literal* components; a
  variable component ends the run, so ``Path("crates") / name / "Cargo.toml"``
  yields nothing;
* a path assembled at runtime is **partially** covered, and the split is between
  *rooted* and *embedded* fragments. **The implementation's rule:** a fragment
  is rooted iff no **separate contribution** precedes it in the value the
  expression builds. A single literal whose own text mentions a repository path
  is a *reference*, not a fragment, so words before the mention do not embed it
  -- the same rationale the docstring case uses, and the reason a code string
  like ``"See crates/x for the rule"`` is checked. A separate readable literal,
  an unknown substitution, a padding conversion or a joined component *does*
  embed it. So ``f"crates/missing/{name}"``, ``"crates/missing/" + name``,
  ``"%s" % f"crates/missing/{name}"``, ``"" + "crates/missing/x"`` and
  ``"See crates/missing/x"`` are rooted, while
  ``f"{root}/crates/missing/{name}"``, ``name + "crates/missing/"``,
  ``os.path.join("fixtures", "crates/missing/y")`` and
  ``"fixtures/{}".format("crates/missing/y")`` are embedded. A rooted fragment
  is checked as a repository-root path; an embedded one is not, because
  reporting it would reject a path that exists.

  **A preceding contribution counts only when it comes from a value
  composition.** The scanner tracks *where* a contribution comes from, not
  merely that one exists. Text contributed by a composition -- the parts of an
  f-string, the elements of a join, the operands of ``+`` -- precedes the
  fragment inside the value the expression builds, so
  ``"fixtures/" + str(Path("crates/x"))`` and
  ``f'fixtures/{Path("crates/x")}'`` embed it. A call *argument* or *keyword*
  contributes nothing to its own position, so a path constructor there is read
  from an empty prefix and **is** rooted: ``foo(default=Path("crates/x"))`` is a
  configured path. A plain literal is a different case, and the two positions
  differ: ``foo("crates/x")`` in **positional** argument position *is* the value
  passed, so it is rooted, while ``foo(path="crates/x")`` in **keyword**
  argument position is embedded -- a keyword is read as argument position rather
  than as a value composition, **unless its role makes it an operand** (below).
  A composition that *starts inside* an argument
  establishes its own state at that boundary, so the argument's position does
  not reach through it: ``foo(default=f'fixtures/{Path("crates/x")}')`` embeds
  the fragment. The same reset happens at a **consumption** boundary: a reader's
  receiver and a library call's input argument are independent of the text the
  call returns, so ``"fixtures/" + str(Path("crates/x").read_text())`` and
  ``"fixtures/" + str(os.stat(Path("crates/x")).st_size)`` keep ``crates/x``
  rooted. That independence covers the enclosing **output transformation** as
  well as the enclosing composition, so ``repr`` and ``format`` do not suppress
  the check either: ``"fixtures/" + repr(Path("crates/x").read_text())`` is
  rooted too, and only the text ``repr`` returns is rewritten. A **producer**'s
  operand -- ``str(Path(...))``, ``Path(...).as_posix()``, ``os.fspath(...)`` --
  keeps both the composition and the abstention, so it is embedded.

  **A keyword's role is a property of the parameter, not of its position.** A
  keyword is read as an operand only when it *is* one, and which keywords those
  are is per callee. ``str``'s ``object=`` supplies the value ``str`` returns,
  so ``"fixtures/" + str(object=Path("crates/x"))`` is embedded with the
  producer's operand; its ``encoding=`` and ``errors=`` decode the *input* bytes
  and never reach the result, so ``str(b"abc", errors="crates/x")`` stays
  embedded as an independent input -- rooting it would report a missing path
  where runtime returns ``'abc'``. On the consumer side the same question has
  the opposite answer: the scanner already models ``open`` as a consumer, so
  ``open("crates/x")`` positionally is checked, and ``open(file="crates/x")``
  names the same input and is checked too, while ``open``'s ``encoding=`` is not
  a path role and stays in argument position. The roles are listed in
  ``_PRODUCER_VALUE_KEYWORDS`` and ``_CONSUMER_PATH_KEYWORDS``; the tables are
  deliberately minimal and are not an attempt to enumerate the standard library,
  so an unlisted role keeps the conservative abstention rather than being
  guessed at. ``foo(path="crates/x")`` is unlisted and stays embedded.

  **A role also requires the binding it assumes.** A table key is a callee
  *name*, so the role applies only when the module's binding is the one the role
  names. A dotted role needs the corresponding module import with **no
  rebinding**: ``shutil.copy(src="crates/missing/x")`` is embedded without an
  import, rooted with ``import shutil``, and embedded again with either
  ``shutil = Sink()`` or ``import os as shutil`` -- the first binds the name to
  something else and the second imports a different module under it. A builtin
  role needs the name **unbound**: binding ``open`` makes its listed ``file=``
  role abstain. The collection is **module-wide** and flat -- it does not track
  scopes -- so it treats ambiguity as abstention rather than resolving it: a
  name bound anywhere in the module, an import that binds a name to something
  other than the module of that name, a ``from X import *`` wildcard whose
  exported names are unknown, and an ``exec`` whose string can bind anything all
  make the name ambiguous. Missing a binding form would be a false proof, so the
  forms are enumerated in the regression suite rather than sampled, and what
  stays outside the model -- a name bound by mutating ``globals()`` by key, by
  ``setattr`` on the module, or by a C extension -- is disclosed in
  ``_module_bindings`` rather than guessed at.

  **The rule is a conservative approximation, not runtime equivalence.** An
  unsupported transformation abstains, and padding is one of the abstained
  cases: ``"%20s" % "crates/missing/y"`` is *padded* to
  ``'    crates/missing/y'``, while ``"%20s" % "crates/missing-r14/y"`` happens
  to be unchanged at that width and abstains anyway. Abstaining is deliberate: a
  wrong answer and an honest abstention are different, and only one is a defect.
  Abstention is only for a transformation the scanner **recognises** as one -- an
  unmodelled method on a non-string receiver is a consuming/library call, not a
  transformation, and keeps its operands rooted (see the boundary below). The
  committed matrix ``_PREFIX_MATRIX`` is the specification, one row per
  expression shape and required scanner classification; no expression is
  evaluated.

  **One residual, and its remedy.** Treating a single literal's own text as a
  reference means a plain literal that *prefixes* a mention and is used as a
  **path** -- ``"prefix/crates/x"`` -- is read as a reference to ``crates/x``.
  No such literal exists in the scanned ``tools/**/*.py`` surface today. The
  remedy is to write the composition explicitly, so the separate contribution is
  visible: ``Path("prefix") / "crates/x"`` abstains, and so does
  ``"prefix/" + "crates/x"``. Do **not** create an unrelated repository-root path
  and do not allowlist the token -- an allowlist entry silences the fragment
  instead of classifying it.

  Embedded fragments are collected by :func:`unresolved_fragments` -- an
  **internal inventory of the scan**, not a contributor-facing diagnostic.
  Nothing prints it: it is asserted by
  ``test_the_real_tree_has_no_unresolved_path_fragments``, so
  a contributor inspects it by reading that test or calling the function. It
  exists so an embedded fragment is visible to the suite rather than silently
  dropped, and so a *new* one fails a test until it is explained;
* **unsupported transformations abstain rather than guess, but only a
  transformation the scanner recognises as one abstains.** The boundary is:
  recognised path **transformers** (``with_name``, ``with_suffix``,
  ``with_stem``, ``relative_to``) and path-valued **properties** (``parent``,
  ``parents``, ``name``, ``stem``, ``suffix``, ``suffixes``, ``parts``,
  ``anchor``, ``drive``, ``root``) abstain; recognised **readers** and
  **producers** retain their checks; **every other method on a non-string
  receiver is a consuming/library call**, so its receiver and arguments keep
  their rooted checks -- ``root.glob("crates/**/*.rs")``,
  ``(here / "crates/x").read_text()``, ``os.stat(Path("crates/x"))`` and
  ``Path("crates/x").absolute()`` are all checked, and only the *modelled*
  transformers abstain. ``str.format`` and
  ``%`` are modelled only for a plain positional substitution with nothing
  before it; a conversion or format spec, a mapping key, a width or precision, a
  literal ``%%``, attribute or index access in a field, and ``.format_map`` are
  read as embedded rather than asserted to begin the value. That is about the
  **substituted arguments**: a ``.format``/``.format_map`` **receiver** is
  ordinary text and is read normally, because it does begin the result. Every
  other method on a string value -- ``.replace``, ``.removeprefix``,
  ``.removesuffix``, ``.upper``, a slice, a repeat -- embeds its receiver and
  arguments, as does the unbound form (``str.removeprefix(text, prefix)``). A
  glob the grammar cannot read -- ``crates/kept/leaf?.rs``, truncated at ``?``
  -- is likewise inventoried, not checked as the ordinary path it would
  otherwise appear to be;
* a path with no static ``crates/`` prefix at all, such as a fully dynamic
  chain, is invisible;
* **not** covered: a ``bytes`` literal (the grammar is ``str``), Python outside
  ``tools/``, and non-Python configuration, such as ``Makefile``'s
  ``cargo install --path crates/aiperf``.

**Adding a filesystem input to a test in this directory?** Read the "Adding a
filesystem input to a test" section of ``tests/README.md``. The CI job that runs
this file is selected by a hand-maintained list of patterns in the
``detect-changes`` filter of ``.github/workflows/rust-ci.yml``; a new input is
not watched until it is added there and to
``test_a_layout_only_change_selects_the_layout_job_alone`` in
``tests/unit/tools/test_rust_makefile.py``. That obligation applies to adding an
input to an **existing** test, with no workflow step changing at all -- which is
how ``llms.txt``, ``docs/invariants.md`` and ``.cargo/config.toml`` were each
missed.
"""

from __future__ import annotations

import ast
import importlib.util
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath
from typing import NamedTuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]

# A ``crates/`` path token. The first character after ``crates/`` may be a
# glob star or a ``<placeholder>`` opener so ``crates/*/Cargo.toml`` and
# ``crates/<name>/Cargo.toml`` are seen rather than skipped. Brackets, braces
# and ``?`` are deliberately excluded: in this tree they only ever come from
# regex prose (``crates/[a-z]/``) and markdown links, never from a real path.
_CRATE_PATH = re.compile(r"crates/[A-Za-z0-9_*<][A-Za-z0-9_./*<>-]*")

_GLOB_CHARACTERS = "*[?"

# ``Path("crates")`` is a literal component of a ``/`` chain, not a dynamic one.
_PATH_CONSTRUCTORS = frozenset({"Path", "PurePath", "PosixPath"})

# ``os.path.join`` / ``Path.joinpath``: the first argument is the base and every
# later one is a component beneath it, so a readable base makes them embedded.
_JOIN_ATTRIBUTES = frozenset({"join", "joinpath"})

# A ``<...>`` placeholder makes a token a template rather than a path, so it is
# neither resolved nor asserted absent.
_PLACEHOLDER_CHARACTERS = "<>"

# Layout illustrations with no placeholder that appear only in docstrings, each
# with the reason it is prose rather than a configured path. The
# docstring-only test asserts every one of them stays out of code.
DOCSTRING_EXAMPLES: dict[str, str] = {
    "crates/Cargo.toml": (
        "ancestor-rule example in tools/workspace_packages.py: the manifests "
        "above crates/a/b/c/Cargo.toml"
    ),
    "crates/a/Cargo.toml": (
        "ancestor-rule example in tools/workspace_packages.py: see crates/Cargo.toml"
    ),
    "crates/a/b/Cargo.toml": (
        "ancestor-rule example in tools/workspace_packages.py: see crates/Cargo.toml"
    ),
    "crates/a/b/c/Cargo.toml": (
        "ancestor-rule example in tools/workspace_packages.py: the manifest "
        "whose ancestors the rule walks"
    ),
    "crates/target/Cargo.toml": (
        "name-based-exclusion example in tools/workspace_packages.py: a package "
        "that would be invisible if a directory named target were special"
    ),
}

# Paths that must NOT exist in the tree, each with the reason it is absent.
# The absent-allowlist test asserts every one of them is still absent.
ABSENT_PATHS: dict[str, str] = {}

# A deferred defect must name its owner and completion condition. Resolved
# defects are removed rather than retained as missing-path exceptions.
DEFERRED_DEFECTS: dict[str, dict[str, str]] = {}


def _path_part(node: ast.AST) -> str | None:
    """The literal component of a ``/``-chain operand, or ``None`` if dynamic."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if (
        isinstance(node, ast.Call)
        and _call_kind(node) == "path"
        and len(node.args) == 1
        and not node.keywords
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    ):
        return node.args[0].value
    return None


def _div_chain_parts(node: ast.AST) -> list[str | None]:
    """Flatten a ``/`` chain into its components, ``None`` for a dynamic one."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _div_chain_parts(node.left) + _div_chain_parts(node.right)
    return [_path_part(node)]


def _run_tokens(run: list[str]) -> list[tuple[int, str]]:
    """Tokens from one run of consecutive literal components, with their offset."""
    for index, part in enumerate(run):
        if part == "crates" and index + 1 < len(run):
            return [(index, "/".join(run[index:]))]
    return []


def _chain_tokens(parts: list[str | None]) -> list[tuple[str, bool]]:
    """Tokens from a flattened ``/`` chain, each with whether it is rooted.

    A dynamic component ends the run. An **absolute** component resets it:
    ``Path("crates") / "a" / "/tmp" / "b.rs"`` is ``/tmp/b.rs``, so a textual
    join would report ``crates/a//tmp/b.rs`` -- a path the expression never
    builds.

    Rootedness comes from the same question the prefix walk asks: a composed
    token is rooted only when nothing readable precedes its ``crates`` component
    in the chain. ``ROOT / "crates" / "x"`` is rooted; ``Path("fixtures") /
    "crates" / "x"`` is not, because the chain already contributed ``fixtures``.
    """
    # Anything before the last absolute component is discarded: pathlib resets
    # the value there, so ``Path("crates") / "a" / "/tmp" / "b.rs"`` is
    # ``/tmp/b.rs`` and ``crates/a`` is not a path the expression builds.
    start_index = 0
    for position, component in enumerate(parts):
        if component is not None and PurePosixPath(component).is_absolute():
            start_index = position
    parts = parts[start_index:]

    tokens: list[tuple[str, bool]] = []
    index = 0
    while index < len(parts):
        if parts[index] is None:
            index += 1
            continue
        start = index
        run: list[str] = []
        while index < len(parts) and parts[index] is not None:
            run.append(parts[index])
            index += 1
        for offset, token in _run_tokens(run):
            before = "".join(
                component
                for component in parts[: start + offset]
                if component is not None
            )
            tokens.append((token, not before))
    return tokens


def _docstring_nodes(tree: ast.AST) -> set[int]:
    """The identity of every module, class or function docstring constant.

    Keyed on the AST node, not on the lines it occupies: ``\"\"\"docs\"\"\";
    SOURCE = "crates/a/b/Cargo.toml"`` puts executable code on a docstring's
    start line, and a line-keyed test would call that code a docstring.
    """
    nodes: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            continue
        body = getattr(node, "body", [])
        if not body:
            continue
        first = body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            nodes.add(id(first.value))
    return nodes


class _Bindings(NamedTuple):
    """The names a module binds, split by how it binds them.

    ``modules`` holds names an ``import`` binds to the module *of that name* --
    ``import shutil``, ``import shutil.path``, ``import shutil as shutil``.
    ``rebound`` holds every other name the module binds: any non-import binding
    form, and an import that binds a name to something else, such as
    ``import os as shutil`` or ``from os import path as shutil``. A role name is
    proven only when the binding it needs is the one it has, so a name that is
    rebound -- or, for a builtin, bound to a module -- is ambiguous and abstains.

    ``opaque`` records a binding the collector **cannot see**: a
    ``from X import *`` wildcard, whose exported names are unknown, or an
    ``exec`` whose string can bind anything. Either makes *every* role name
    ambiguous, so the proof abstains rather than guessing. A wildcard is not an
    ordinary bound identifier: ``from shadow import *`` adds no name the
    collector can check, so filing it as one would leave every name it might
    have replaced looking proven.
    """

    modules: frozenset[str] = frozenset()
    rebound: frozenset[str] = frozenset()
    opaque: bool = False

    def proves(self, name: str | None) -> bool:
        """Whether ``name``'s binding is the one the role table assumes.

        A dotted role (``shutil.copy``) needs its receiver to be the module of
        that name and nothing else; a bare role (``open``, ``str``) is a
        builtin, so it needs the name bound by nothing at all. An opaque module
        proves nothing.
        """
        if name is None or self.opaque:
            return False
        base, dot, _ = name.partition(".")
        if base in self.rebound:
            return False
        return base in self.modules if dot else base not in self.modules


def _module_bindings(tree: ast.AST) -> _Bindings:
    """The names ``tree`` binds, so a role name can be proven unshadowed.

    A role-table entry names a callee -- ``shutil.copy``, ``open``, ``str`` --
    and the traversal has no module scope of its own. Identifying a module by
    its *spelling* alone would let any object assigned to ``shutil`` inherit the
    real module's path-keyword classification, so ``shutil = Sink()`` followed
    by ``shutil.copy(src="crates/x")`` would report a missing path for a keyword
    that is neither a path nor part of the returned value. This pass collects
    what the module actually binds so the lookup can require the binding it
    assumes.

    Every binding form is collected, not just the common ones: an ``import``
    introduces a name, and an assignment, a ``def``/``class``, a parameter, a
    ``for`` or ``with`` target, an ``except`` name, a comprehension target, a
    walrus, a ``del``, a ``global``/``nonlocal`` declaration or a ``match``
    capture rebinds one. Missing a form would be a **false proof**, so the
    regression suite covers each of them.

    An import counts as *proving* only when it binds the name to the module of
    that name. ``import os as shutil`` and ``from os import path as shutil``
    bind ``shutil`` to something else, so they are rebindings like any other --
    reading them as proof would be the same false proof the pass exists to
    prevent, one step further out.

    Two mechanisms bind a name without the collector seeing which: a
    ``from X import *`` wildcard, whose exported names are unknown, and an
    ``exec``, whose string can bind anything. Both set ``opaque``, which proves
    nothing. A wildcard is **not** filed as an ordinary bound identifier --
    ``from shadow import *`` exports no name the collector can check, so filing
    it as one would leave every name it might have replaced looking proven,
    which is how ``import shutil`` followed by ``from shadow import *`` kept
    ``shutil.copy`` proven while the call went to a sink.

    Outside the model, and disclosed rather than guessed at: a name bound by
    mutating ``globals()`` by key, by ``setattr`` on the module, or by a C
    extension. Those need a running interpreter, which this pass does not have.
    """
    modules: set[str] = set()
    rebound: set[str] = set()
    opaque = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    bound, target = alias.asname, alias.name
                else:
                    bound = target = alias.name.split(".")[0]
                (modules if bound == target else rebound).add(bound)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    opaque = True
                    continue
                # A member of another module, never the module of its own name;
                # a relative import is a sibling module, not the stdlib one.
                rebound.add(alias.asname or alias.name)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "exec"
        ):
            opaque = True
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            # An assignment, a loop or ``with`` target, a comprehension target,
            # a walrus or a ``del``. A ``Store`` on an attribute or subscript
            # leaves its base a ``Load``, so ``a.b = 1`` does not rebind ``a``.
            rebound.add(node.id)
        elif isinstance(node, ast.arg):
            rebound.add(node.arg)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            rebound.update(node.names)
        else:
            declared = _declared_name(node)
            if declared:
                rebound.add(declared)
    return _Bindings(frozenset(modules), frozenset(rebound), opaque)


def _declared_name(node: ast.AST) -> str | None:
    """The name a ``def``/``class``/``except``/``match`` node binds, if any.

    Spelled out per node type rather than read generically: ``ast.alias`` also
    carries a ``name``, and a generic read would file ``import shutil`` as a
    *rebinding* of ``shutil`` and destroy the very proof it is part of.
    """
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name
    if isinstance(node, ast.ExceptHandler):
        return node.name or None
    if isinstance(node, (ast.MatchAs, ast.MatchStar)):
        return node.name or None
    if isinstance(node, ast.MatchMapping):
        return node.rest or None
    return None


class _Scope(NamedTuple):
    """The module-scoped context one walk carries.

    ``docstrings`` is the set of docstring node ids and ``bindings`` is what the
    module binds. Both are properties of the *module*, not of a node's position,
    so they ride together through the recursion rather than as separate
    parameters -- a parameter every recursive call had to forward would silently
    fall back to a default wherever one forward was missed.
    """

    docstrings: frozenset[int]
    bindings: _Bindings


# A prefix is the sequence of contributions that precede a node in the value
# its expression builds: ``None`` for an unknown contribution, a ``str`` for
# readable text. ``abstained`` says an enclosing transformation the scanner does
# not model produces this value, so nothing inside it may be asserted to begin
# the enclosing value. A fragment is rooted iff its prefix is empty **and**
# nothing enclosing abstained. Position in the syntax is not the question.
Prefix = tuple[str | None, ...]

# Methods that return a string. Used to classify a call by its **return type**,
# not by its receiver: ``Path("crates/x").as_posix()`` is a string even though
# its receiver is a path, and ``os.fspath(Path("crates/x"))`` is a string even
# though its argument is a path.
_STRING_METHODS = frozenset(
    {
        "format",
        "format_map",
        "join",
        "replace",
        "removeprefix",
        "removesuffix",
        "upper",
        "lower",
        "casefold",
        "capitalize",
        "title",
        "swapcase",
        "strip",
        "lstrip",
        "rstrip",
        "center",
        "ljust",
        "rjust",
        "zfill",
        "expandtabs",
        "partition",
        "rpartition",
        "split",
        "rsplit",
        "splitlines",
        "translate",
        "encode",
        "decode",
    }
)

_STRING_RETURNING_CALLS = frozenset({"str", "format", "repr", "ascii"})

# Path methods that *transform* the path, so the receiver's fragments do not
# begin the result.
_PATH_TRANSFORMERS = frozenset({"with_name", "with_suffix", "with_stem", "relative_to"})

# Path-valued *properties* that transform the path, so the receiver's fragments
# do not begin the result.
_PATH_PROPERTIES = frozenset(
    {
        "parent",
        "parents",
        "name",
        "stem",
        "suffix",
        "suffixes",
        "parts",
        "anchor",
        "drive",
        "root",
    }
)

# The declared property set, written out a second time on purpose. The property
# regression is parameterized over ``_PATH_PROPERTIES``, so removing an entry
# there would take its own case with it and leave the suite green. This literal
# is the pin: a removal or an addition fails the coverage test until the two
# agree.
_DECLARED_PATH_PROPERTIES = frozenset(
    {
        "parent",
        "parents",
        "name",
        "stem",
        "suffix",
        "suffixes",
        "parts",
        "anchor",
        "drive",
        "root",
    }
)

# Builtins that rewrite a string argument: ``format("crates/x", ">40")`` pads it
# and ``repr("crates/x")`` quotes it. ``str`` is not here -- it returns the text
# unchanged, so ``str(Path("crates/x"))`` still begins with the path.
_TRANSFORMING_BUILTINS = frozenset({"format", "repr", "ascii"})

# Methods that build their value from their **receiver's** text, so the receiver
# contributes to the enclosing value. Every other method on a non-string
# receiver consumes it as an input instead.
_VALUE_PRODUCER_METHODS = frozenset({"as_posix", "as_uri"})

# Keyword parameters that **supply the value a producer builds**, by callee. Only
# these keywords are read as operands -- the same state a positional operand
# gets. ``str``'s ``object`` is the value ``str`` returns; its ``encoding`` and
# ``errors`` decode the *input* bytes and never reach the result, so they are
# independent inputs and stay in argument position. Reading every producer
# keyword as produced text rooted ``str(b"abc", errors="crates/x")`` and
# reported a missing path where runtime returns ``'abc'`` -- a false positive,
# the opposite of the conservative direction.
_PRODUCER_VALUE_KEYWORDS = {"str": frozenset({"object"})}

# Keyword parameters that **name a path a modelled consumer reads**, by callee.
# A consumer's positional operand is read independently of the enclosing value,
# so a keyword operand naming the same input is read the same way rather than as
# argument position. The table is deliberately minimal: it covers the calls
# whose keyword roles are known, and **every other keyword stays in argument
# position** as the documented conservative abstention. It is not an attempt to
# enumerate the standard library -- an unknown role is left as the abstention
# rather than guessed at.
_CONSUMER_PATH_KEYWORDS = {
    "open": frozenset({"file"}),
    "shutil.copy": frozenset({"src", "dst"}),
}

# The declared producer-method set, written out a second time on purpose. The
# composition regression below is parameterized over ``_VALUE_PRODUCER_METHODS``,
# so removing an entry there would take its own case with it and leave the suite
# green: deleting only ``as_posix`` would change
# ``"fixtures/" + Path("crates/x").as_posix()`` from unresolved to rooted with
# every other test still passing. This literal is the pin: a removal or an
# addition fails the coverage test until the two agree.
_DECLARED_VALUE_PRODUCER_METHODS = frozenset({"as_posix", "as_uri"})

# Producer *calls* that build their value from an argument's text. ``os.fspath``
# is recognised inside :func:`_consumes_operands` by receiver name, so it is not
# a member of a method set and needs its own pin; deleting only its recognition
# left ``"fixtures/" + os.fspath(Path("crates/x"))`` rooted with the suite
# green.
_DECLARED_PRODUCER_CALLS = ("os.fspath",)


def _known_text(node: ast.AST) -> str | None:
    """The node's value when the scanner can read it as text, else ``None``.

    A path constructor folds only when it has **no keyword**. Folding is what
    lets an enclosing concatenation read the constructor's text as one
    contribution, and it reads only the positional arguments -- so folding one
    that carries a keyword bypassed the traversal of that keyword entirely:
    ``Path("crates/x", foo="crates/y") + ""`` kept ``crates/y`` out of the
    inventory, while the unfurled form inventoried it as unresolved. Refusing
    the fold leaves the constructor to contextual traversal, which does visit
    the keywords.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if (
        isinstance(node, ast.Call)
        and _call_kind(node) == "path"
        and node.args
        and not node.keywords
    ):
        parts = [_known_text(argument) for argument in node.args]
        if all(part is not None for part in parts):
            return "/".join(part for part in parts if part is not None)
    return None


def _extend(prefix: Prefix, contribution: str | None) -> Prefix:
    """Append a contribution to a prefix.

    An empty literal contributes no text, so it leaves the prefix unchanged --
    which is what makes ``"" + "crates/x"`` rooted. An unknown contribution
    still counts as preceding text, because it may be anything.
    """
    if contribution is None:
        return prefix + (None,)
    if contribution == "":
        return prefix
    return prefix + (contribution,)


def _contribution(node: ast.AST) -> str | None:
    """What ``node`` contributes to the prefix of whatever follows it."""
    if isinstance(node, ast.FormattedValue):
        # ``!r``/``!a`` wrap the value and a format spec pads it, so the value
        # does not begin the output. Without either, the substituted value sits
        # exactly where the part sits.
        if node.conversion != -1 or node.format_spec is not None:
            return None
        return _known_text(node.value)
    return _known_text(node)


def _is_string_value(node: ast.AST) -> bool:
    """Whether an expression's value is a string, judged by its **return type**.

    Judging by the receiver gets this wrong both ways: ``Path("crates/x")`` has
    a string argument but is a path, while ``Path("crates/x").as_posix()`` and
    ``os.fspath(Path("crates/x"))`` are strings despite their path receiver and
    argument.
    """
    if isinstance(node, ast.JoinedStr):
        return True
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
        return True
    if isinstance(node, ast.Subscript):
        return _is_string_value(node.value)
    if isinstance(node, ast.IfExp):
        # Either alternative can be the value, so a string alternative makes the
        # conditional a string.
        return _is_string_value(node.body) or _is_string_value(node.orelse)
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name):
            return func.id in _STRING_RETURNING_CALLS
        if isinstance(func, ast.Attribute):
            if func.attr == "join":
                return _is_string_value(func.value)
            if func.attr in _STRING_METHODS:
                return True
            if func.attr in {"as_posix", "as_uri"}:
                return True
            if (
                func.attr == "fspath"
                and isinstance(func.value, ast.Name)
                and func.value.id == "os"
            ):
                return True
    return False


def _path_base_text(node: ast.AST) -> str | None:
    """The text a ``/`` chain accumulates, or ``None`` when it is unreadable.

    Reading only the immediate left operand loses the base of a nested chain:
    ``Path("fixtures") / "sub" / "crates/x"`` has another ``BinOp`` on the left
    of the final ``/``, so ``fixtures/sub`` would disappear and the unreadable
    ``ROOT`` convention would take over, reporting a path that exists.
    """
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left = _path_base_text(node.left)
        right = _known_text(node.right)
        if left is None or right is None:
            return None
        if right.startswith("/"):
            return right
        return f"{left}/{right}" if left else right
    return _known_text(node)


def _folded_fragments(
    text: str, line: int, prefix: Prefix, abstained: bool, scope: _Scope
) -> list[tuple[int, str, bool, bool]]:
    """Fragments of a folded literal concatenation.

    A fold is a **composition**: the operands contributed to one value, so a
    fragment's offset within the folded text decides whether it begins the
    value. Scanning the fold as a single literal would treat the composition as
    a reference and report ``"fixtures/" + "crates/x"`` as a repository path.
    """
    out: list[tuple[int, str, bool, bool]] = []
    for match in _CRATE_PATH.finditer(text):
        token = match.group(0).rstrip(".-/")
        if not token:
            continue
        if _truncated(text, match.end()):
            out.append((line, token, False, False))
            continue
        out.append(
            (line, token, False, not prefix and not abstained and match.start() == 0)
        )
    return out


def _fold_concat(node: ast.AST) -> str | None:
    """Fold a chain of ``+`` string literals, so ``"crates/" + "x/y"`` reads.

    Python evaluates this to ``crates/x/y``, and the implicit-concatenation form
    (``"crates/" "x/y"``) is already one constant in the AST. Folding makes the
    explicit form behave the same.
    """
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _fold_concat(node.left)
        right = _fold_concat(node.right)
        if left is None or right is None:
            return None
        return left + right
    return _known_text(node)


def _truncated(text: str, end: int) -> bool:
    """Whether a match was cut short by a glob character the grammar excludes.

    ``_CRATE_PATH`` stops at ``?`` and ``[``, which ``_GLOB_CHARACTERS`` treats
    as glob syntax. A glob that matches nothing would otherwise become an
    ordinary path that matches something -- ``crates/kept/leaf?.rs`` truncating
    to the existing ``crates/kept/leaf``. Braces are *not* included: ``{}`` is a
    format field, not a glob.
    """
    return end < len(text) and text[end] in "?["


_PERCENT_CONVERSION = re.compile(
    r"%(?:\(([^)]*)\))?([-+ #0]*)(\d*)(?:\.(\d+))?([hlL]*)([diouxXeEfFgGcrsa%])"
)
_FORMAT_FIELD = re.compile(r"\{\{|\}\}|\{([^{}]*)\}")


def _percent_leading(fmt: str) -> str | None:
    """Text before a ``%`` format's first substitution, or ``None`` if unsupported.

    Unsupported: a mapping key, flags, a width, a precision, a length modifier,
    a conversion other than a bare ``%s``, or a literal ``%%`` first. Each of
    those changes what precedes the substituted value, and guessing would be a
    wrong answer rather than an abstention.
    """
    index = fmt.find("%")
    if index < 0:
        return None
    match = _PERCENT_CONVERSION.match(fmt, index)
    if match is None:
        return None
    key, flags, width, precision, length, conversion = match.groups()
    if key or flags or width or precision or length or conversion != "s":
        return None
    return fmt[:index]


def _format_field(fmt: str) -> tuple[int, str] | None:
    """``str.format``'s first field index and the text before it, else ``None``.

    Unsupported: a conversion or a format spec, a keyword or attribute field, or
    a field reached through a mapping key. The values of those do not begin the
    output in a way the scanner can read.
    """
    for match in _FORMAT_FIELD.finditer(fmt):
        field = match.group(1)
        if field is None:  # ``{{`` or ``}}``
            continue
        if field.startswith("!") or ":" in field:
            return None
        # Only an empty field or one of digits is a plain positional field.
        # ``{0[0]}`` and ``{0.attr}`` reach into the argument, so the argument's
        # value is not what the field substitutes.
        if field == "":
            return 0, fmt[: match.start()]
        if field.isdigit():
            return int(field), fmt[: match.start()]
        return None
    return None


def _is_module_receiver(node: ast.AST) -> bool:
    """Whether a join's receiver is a dotted module path, as ``os.path`` is.

    A module receiver carries no path text, so an unreadable one is the ``ROOT``
    convention; a *receiver-based* join whose receiver is an unreadable
    expression is a different thing, and its components abstain.
    """
    return isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)


def _callee_name(node: ast.Call) -> str | None:
    """The callee's dotted name, when the scanner can read one.

    ``open`` and ``shutil.copy`` are the two shapes the keyword-role tables key
    on. A plain-name receiver yields the **whole dotted name**, so
    ``someobj.copy(...)`` returns ``"someobj.copy"`` -- a different key from
    ``"shutil.copy"``, which is why it cannot match the module role. Only a
    receiver that is *not* a plain name -- ``(a / b).read_text()``, or a call
    such as ``getattr(mod, "copy")(...)`` -- yields no name at all.
    """
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return f"{func.value.id}.{func.attr}"
    return None


def _operand_keywords(
    node: ast.Call, *, consumes: bool, bindings: _Bindings
) -> frozenset[str]:
    """The keywords of ``node`` read as operands rather than as argument position.

    A producer's keyword is an operand only when it *supplies the produced
    value* (``str``'s ``object=``); a consumer's keyword is an operand only when
    it *names a path the call reads* (``open``'s ``file=``, ``shutil.copy``'s
    ``src=``/``dst=``). Everything else is an independent input in argument
    position, which is the documented conservative abstention.

    The role applies only when the module's binding is the one the role assumes.
    A table key is a *name*, so matching on spelling alone would let any object
    assigned to ``shutil`` inherit the real module's classification; a shadowed
    or ambiguous binding abstains.
    """
    name = _callee_name(node)
    if name is None or not bindings.proves(name):
        return frozenset()
    table = _CONSUMER_PATH_KEYWORDS if consumes else _PRODUCER_VALUE_KEYWORDS
    return table.get(name, frozenset())


def _call_kind(node: ast.Call) -> str:
    """Classify a call by how its arguments relate to its value."""
    func = node.func
    if isinstance(func, ast.Name) and func.id in _PATH_CONSTRUCTORS:
        return "path"
    if isinstance(func, ast.Attribute) and func.attr in _PATH_CONSTRUCTORS:
        # ``pathlib.Path(...)`` and ``os.path.PurePath(...)``.
        return "path"
    if isinstance(func, ast.Attribute) and func.attr in _JOIN_ATTRIBUTES:
        # ``"".join(...)`` joins strings with that separator; ``os.path.join``
        # and ``Path.joinpath`` join path components.
        if func.attr == "joinpath" or not _is_string_value(func.value):
            return "pathjoin"
        return "strjoin"
    return "other"


def _consumes_operands(node: ast.Call) -> bool:
    """Whether a call takes its operands as inputs rather than building its value from them.

    A **producer** builds its value from an operand's text, so that operand
    contributes to the enclosing value: ``str(Path("crates/x"))``,
    ``Path("crates/x").as_posix()`` and ``os.fspath(Path("crates/x"))`` all put
    the path into the string they return. A **consumer** takes its operands as
    independent inputs, so an enclosing output-composition prefix does not apply
    to them: ``os.stat(Path("crates/x"))`` and
    ``Path("crates/x").read_text()`` read the path rather than returning it. The
    distinction is what keeps a reader's consumed receiver rooted while a
    producer's operand under a composition still abstains.
    """
    if _call_kind(node) != "other":
        return False
    func = node.func
    if isinstance(func, ast.Name):
        return func.id not in _STRING_RETURNING_CALLS
    if isinstance(func, ast.Attribute):
        produces = func.attr in _VALUE_PRODUCER_METHODS or (
            func.attr == "fspath"
            and isinstance(func.value, ast.Name)
            and func.value.id == "os"
        )
        return not produces
    return False


def _mod_fragments(
    node: ast.BinOp,
    prefix: Prefix,
    abstained: bool,
    scope: _Scope,
    composed: bool = True,
) -> list[tuple[int, str, bool, bool]]:
    """Fragments of a ``%`` format's substitutions."""
    fmt = _known_text(node.left)
    leading = None if fmt is None else _percent_leading(fmt)
    right = node.right
    elements = list(right.elts) if isinstance(right, (ast.Tuple, ast.List)) else [right]
    out: list[tuple[int, str, bool, bool]] = []
    for index, element in enumerate(elements):
        if index == 0 and leading is not None:
            out.extend(_fragments(element, _extend(prefix, leading), abstained, scope))
        else:
            out.extend(_fragments(element, prefix, True, scope, composed=composed))
    return out


def _format_fragments(
    node: ast.Call,
    prefix: Prefix,
    abstained: bool,
    scope: _Scope,
    composed: bool = True,
) -> list[tuple[int, str, bool, bool]]:
    """Fragments of a ``str.format`` call with a literal receiver.

    The receiver's own text is read normally -- it begins the result. The
    **substituted arguments** are modelled only for a plain positional field
    with nothing before it; every other field, and ``format_map``, abstains.
    """
    func = node.func
    assert isinstance(func, ast.Attribute)
    out: list[tuple[int, str, bool, bool]] = []
    out.extend(_fragments(func.value, prefix, abstained, scope, composed=composed))
    fmt = _known_text(func.value)
    field = None if (fmt is None or func.attr == "format_map") else _format_field(fmt)
    for index, argument in enumerate(node.args):
        if field is not None and index == field[0]:
            out.extend(
                _fragments(argument, _extend(prefix, field[1]), abstained, scope)
            )
        else:
            out.extend(_fragments(argument, prefix, True, scope, composed=composed))
    for keyword in node.keywords:
        out.extend(_fragments(keyword.value, prefix, True, scope, composed=composed))
    return out


def _method_fragments(
    node: ast.Call,
    prefix: Prefix,
    abstained: bool,
    scope: _Scope,
    composed: bool = True,
) -> list[tuple[int, str, bool, bool]] | None:
    """Fragments of a method call, or ``None`` if the call is not a method.

    **A transformation the scanner does not model inventories its operands; it
    never asserts that they begin the value.** Only ``str.join``, the path joins
    and ``str.format`` with a plain positional field are modelled, plus the path
    **transformers**, which abstain. A method on a non-string receiver that is
    none of those -- a path *reader* such as ``read_text`` or ``glob`` --
    consumes its receiver rather than rewriting a string, so the receiver keeps
    its rootedness and the arguments are read as patterns relative to it. That
    needs no separate branch: it is the same rule as a library call.

    A **producer** method is not a reader, and takes the other branch:
    ``as_posix`` and ``as_uri`` build their value from the receiver's text, so
    the receiver contributes to the enclosing value and inherits its
    composition -- ``"fixtures/" + Path("crates/x").as_posix()`` is embedded,
    not rooted. :func:`_consumes_operands` draws that line, and
    ``_VALUE_PRODUCER_METHODS`` is the set it draws it with.

    The unbound form (``str.removeprefix(text, prefix)``) passes its receiver as
    the first argument, so that argument abstains too.
    """
    func = node.func
    if not isinstance(func, ast.Attribute):
        return None
    if _call_kind(node) == "path":
        # ``pathlib.Path(...)`` is a constructor, not a method on ``pathlib``.
        return None
    receiver = func.value
    unbound = isinstance(receiver, ast.Name) and receiver.id in {"str", "bytes"}
    out: list[tuple[int, str, bool, bool]] = []
    if not unbound:
        if func.attr == "join" and _is_string_value(receiver):
            return None  # a string join: ``_call_kind`` models it
        if func.attr in _JOIN_ATTRIBUTES:
            return None  # a path join: ``_call_kind`` models it
        if func.attr in {"format", "format_map"} and isinstance(
            receiver, (ast.Constant, ast.JoinedStr)
        ):
            return _format_fragments(node, prefix, abstained, scope, composed=composed)
        if func.attr in _PATH_TRANSFORMERS:
            out.extend(_fragments(receiver, prefix, True, scope, composed=composed))
            for argument in node.args:
                out.extend(_fragments(argument, prefix, True, scope, composed=composed))
            for keyword in node.keywords:
                out.extend(
                    _fragments(keyword.value, prefix, True, scope, composed=composed)
                )
            return out
        if not _is_string_value(receiver):
            # A library call on a non-string receiver -- ``json.loads(...)``,
            # ``subprocess.run(...)`` -- consumes its arguments rather than
            # rewriting a string, so its operands stay readable.
            return None
        out.extend(_fragments(receiver, prefix, True, scope, composed=composed))
    for argument in node.args:
        out.extend(_fragments(argument, prefix, True, scope, composed=composed))
    for keyword in node.keywords:
        out.extend(_fragments(keyword.value, prefix, True, scope, composed=composed))
    return out


def _fragments(
    node: ast.AST,
    prefix: Prefix,
    abstained: bool,
    scope: _Scope,
    chain_root: bool = True,
    composed: bool = True,
) -> list[tuple[int, str, bool, bool]]:
    """Yield ``(line, token, in_docstring, rooted)`` for ``crates/`` fragments.

    ``prefix`` is the text that precedes ``node`` in the value its expression
    builds, and ``abstained`` says an enclosing transformation the scanner does
    not model produces that value. A fragment is rooted iff the prefix is empty
    **and** nothing enclosing abstained, so a fragment is embedded when a
    **separate contribution** precedes it or when an unmodelled transformation
    encloses it. Only a rooted fragment can be read as a repository-root path;
    reporting an embedded one would reject a path that exists.

    ``composed`` says whether ``prefix`` came from a value **composition** (an
    f-string part, a join element, a ``+`` operand) rather than from argument or
    keyword position -- **unless the keyword is an operand**, which keeps the
    composition it inherits (see below). A path constructor's argument is the
    whole path, so it is
    read from an empty prefix when the constructor is an independent argument
    (``foo(default=Path("crates/x"))`` is rooted) and inherits the prefix when it
    sits inside a composition (``"fixtures/" + str(Path("crates/x"))`` abstains).
    A composition that starts inside an argument resets ``composed`` at its own
    boundary, and so does a consumption boundary -- a reader's receiver or a
    library call's input argument -- so neither an argument's position nor an
    unrelated output prefix reaches through it. That boundary clears
    ``abstained`` as well as ``prefix``: an enclosing output transformation
    describes the value the call **returns**, not the path it consumes, so
    ``repr(Path("crates/x").read_text())`` keeps the receiver's check. A
    transformation genuinely applied to the consumed path -- a path transformer
    or property on the receiver -- abstains on its own and is unaffected.

    A keyword is read as an operand -- with exactly the state a positional
    operand gets -- only when its **role** makes it one, and the roles are per
    callee. A **producer**'s keyword is an operand when it *supplies the
    produced value* (``str``'s ``object=``), so it keeps the enclosing
    composition; its ``encoding=``/``errors=`` controls are independent inputs
    and stay in argument position. A **consumer**'s keyword is an operand when
    it *names a path the call reads* (``open``'s ``file=``, ``shutil.copy``'s
    ``src=``/``dst=``), so it is read independently of the enclosing value. An
    **unlisted** keyword keeps argument-position treatment and is read as
    embedded -- ``foo(path="crates/x")`` is unlisted and stays embedded.

    A role is a callee *name*, so it also requires the **binding** the name
    assumes, which is what ``scope.bindings`` carries. A dotted role needs the
    corresponding module import with no rebinding -- ``shutil.copy(src=...)`` is
    embedded without an import, rooted with ``import shutil``, and embedded
    again with ``shutil = Sink()`` or ``import os as shutil``. A builtin role
    needs the name unbound, so binding ``open`` makes its listed ``file=`` role
    abstain. The collection is module-wide and flat, so an ambiguous name
    abstains rather than being resolved: a binding anywhere in the module, an
    import that binds a name to something other than the module of that name, a
    ``from X import *`` wildcard, or an ``exec``.

    A single literal whose own text mentions a repository path is a reference to
    it, so words before the mention do not embed it. That covers docstrings and
    code strings alike: ``"See crates/x for the rule"`` is checked.

    ``chain_root`` marks the outermost ``/`` chain of an expression, so a
    composed token is emitted once per chain -- inside this walk, carrying the
    enclosing state, rather than in a second pass whose result is merged over
    it.
    """
    out: list[tuple[int, str, bool, bool]] = []
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        in_docstring = id(node) in scope.docstrings
        for match in _CRATE_PATH.finditer(node.value):
            token = match.group(0).rstrip(".-/")
            if not token:
                continue
            if _truncated(node.value, match.end()):
                # A glob the grammar cannot read: abstain rather than check a
                # truncated token as an ordinary path.
                out.append((node.lineno, token, in_docstring, False))
                continue
            out.append((node.lineno, token, in_docstring, not prefix and not abstained))
        return out
    if isinstance(node, ast.JoinedStr):
        # An f-string is a value composition: each part is read from the text the
        # parts before it contributed, independently of the argument position the
        # f-string itself sits in. Inheriting ``composed`` through the parts is
        # what let ``foo(default=f'fixtures/{Path("crates/x")}')`` root the
        # fragment -- the keyword's argument-position state leaked through a
        # composition that starts inside it.
        current = prefix
        for part in node.values:
            out.extend(_fragments(part, current, abstained, scope))
            current = _extend(current, _contribution(part))
        return out
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Add):
            folded = _fold_concat(node)
            if folded is not None:
                # A fold is a composition, so the offset rule applies.
                out.extend(
                    _folded_fragments(folded, node.lineno, prefix, abstained, scope)
                )
            else:
                out.extend(
                    _fragments(node.left, prefix, abstained, scope, composed=composed)
                )
                out.extend(
                    _fragments(
                        node.right,
                        _extend(prefix, _contribution(node.left)),
                        abstained,
                        scope,
                    )
                )
        elif isinstance(node.op, ast.Div):
            if chain_root:
                # The composed token belongs to this walk: it carries the
                # enclosing prefix and abstention, so a chain inside a
                # transformation abstains with it.
                for token, chain_rooted in _chain_tokens(_div_chain_parts(node)):
                    out.append(
                        (
                            node.lineno,
                            token,
                            False,
                            chain_rooted and not prefix and not abstained,
                        )
                    )
            out.extend(_fragments(node.left, prefix, abstained, scope, False))
            # A path join: a readable base shifts the components beneath it; an
            # unreadable base is the ROOT convention and contributes nothing.
            # The base is the whole chain's text, not the immediate operand's.
            base = _path_base_text(node.left)
            right_prefix = _extend(prefix, base) if base else prefix
            out.extend(_fragments(node.right, right_prefix, abstained, scope))
        elif isinstance(node.op, ast.Mod):
            out.extend(
                _fragments(node.left, prefix, abstained, scope, composed=composed)
            )
            out.extend(
                _mod_fragments(node, prefix, abstained, scope, composed=composed)
            )
        elif _is_string_value(node.left) or _is_string_value(node.right):
            # A string operator the scanner does not model transforms *both*
            # operands: ``"crates/x" * 0`` is ``""``, not ``crates/x``. A
            # non-string operator -- ``frozenset(a) | frozenset(b)`` -- does
            # not, so its operands stay readable.
            out.extend(_fragments(node.left, prefix, True, scope, composed=composed))
            out.extend(_fragments(node.right, prefix, True, scope, composed=composed))
        else:
            out.extend(
                _fragments(node.left, prefix, abstained, scope, composed=composed)
            )
            out.extend(
                _fragments(node.right, prefix, abstained, scope, composed=composed)
            )
        return out
    if isinstance(node, ast.Subscript):
        if _is_string_value(node.value):
            # A slice or index of a string rewrites it, so the receiver's
            # fragments do not begin the result.
            out.extend(_fragments(node.value, prefix, True, scope, composed=composed))
            out.extend(_fragments(node.slice, prefix, True, scope, composed=composed))
        else:
            # A container lookup: the key is a value in its own right.
            out.extend(
                _fragments(node.value, prefix, abstained, scope, composed=composed)
            )
            out.extend(
                _fragments(node.slice, prefix, abstained, scope, composed=composed)
            )
        return out
    if isinstance(node, (ast.Tuple, ast.List)):
        # A container: each element is a value in its own right, not a
        # continuation of the previous one.
        for element in node.elts:
            out.extend(_fragments(element, prefix, abstained, scope, composed=composed))
        return out
    if isinstance(node, ast.Attribute):
        if node.attr in _PATH_PROPERTIES:
            # ``Path("crates/x/y").parent`` is ``crates/x``: the property
            # transforms the path, so the receiver's fragments do not begin the
            # result.
            out.extend(_fragments(node.value, prefix, True, scope, composed=composed))
        else:
            out.extend(
                _fragments(node.value, prefix, abstained, scope, composed=composed)
            )
        return out
    if isinstance(node, ast.Call):
        method = _method_fragments(node, prefix, abstained, scope, composed=composed)
        if method is not None:
            return method
        kind = _call_kind(node)
        consumes = _consumes_operands(node)
        # A consumer's operands are independent inputs, so neither the enclosing
        # output-composition prefix nor the enclosing **output-transformation
        # abstention** applies to them: the receiver of
        # ``Path("crates/x").read_text()`` and the argument of
        # ``os.stat(Path("crates/x"))`` keep their rootedness even when the value
        # the call *returns* is transformed by an enclosing ``repr``/``format``.
        # The abstention describes the returned value, not the path consumed to
        # build it, so it is cleared here exactly as the prefix is. A
        # transformation genuinely applied *to the consumed path* -- a path
        # transformer or property on the receiver -- abstains on its own and is
        # unaffected. A producer's operands build its value, so they keep both
        # -- which is what leaves ``"fixtures/" + str(Path("crates/x"))``
        # abstaining.
        func_prefix = () if consumes else prefix
        func_abstained = False if consumes else abstained
        out.extend(
            _fragments(node.func, func_prefix, func_abstained, scope, composed=composed)
        )
        if kind == "path":
            # ``Path("crates/x")``'s argument *is* the path, so it is read from
            # an empty prefix -- but it inherits any enclosing abstention, so
            # ``str(Path("crates/x")).removeprefix(...)`` still abstains.
            # ``Path("crates/x")``'s argument *is* the path, so it is read
            # from an empty prefix -- but only when the constructor is an
            # independent argument. Inside a composition it inherits the
            # prefix, so ``"fixtures/" + str(Path("crates/x"))`` abstains.
            #
            # **Every** constructor comes through here, including a
            # keyword-only one. Dispatching on ``kind == "path" and node.args``
            # sent ``Path(foo=Path("crates/x"))`` through generic-call handling,
            # where the nested constructor cleared the enclosing composition and
            # was rooted -- so ``"fixtures/" + str(Path(foo=Path("crates/x")))``
            # reported a missing path for one that exists.
            if node.args:
                argument_prefix = prefix if composed else ()
                out.extend(_fragments(node.args[0], argument_prefix, abstained, scope))
                current = _extend(argument_prefix, _known_text(node.args[0]))
                for argument in node.args[1:]:
                    # Every component after the first is a **value-composition
                    # operand**: it is read from the text the components before
                    # it contributed, and a *nested constructor* inherits that
                    # text rather than clearing it.
                    # ``Path("fixtures", Path("crates/x"))`` builds
                    # ``fixtures/crates/x``, so the inner argument must not be
                    # read from an empty prefix -- reading it that way rooted the
                    # fragment and reported a missing path for one that exists.
                    out.extend(
                        _fragments(argument, current, abstained, scope, composed=True)
                    )
                    current = _extend(current, _contribution(argument))
            # A constructor takes no keyword, so any keyword here is a shape the
            # scanner does not model. It is inventoried as **unresolved** rather
            # than dropped, and rather than asserted rooted: a value that
            # vanishes from the inventory is a lost check, not an abstention.
            for keyword in node.keywords:
                out.extend(
                    _fragments(keyword.value, prefix, True, scope, composed=composed)
                )
        elif kind == "pathjoin":
            # A receiver-based join (``Path("fixtures").joinpath(...)``) starts
            # from the receiver's text; the module form (``os.path.join``) has
            # no readable receiver and starts from the inherited prefix.
            receiver = _known_text(node.func.value)
            module_form = not receiver and _is_module_receiver(node.func.value)
            if receiver:
                current = _extend(prefix, receiver)
            elif module_form:
                # ``os.path.join``: the unreadable receiver is the ROOT
                # convention, so the components stay readable.
                current = prefix
            else:
                # A receiver-based join whose receiver the scanner cannot read
                # -- ``Path("fixtures/x").with_name("kept").joinpath(...)`` --
                # so the components' positions are unknown.
                for argument in node.args:
                    out.extend(
                        _fragments(argument, prefix, True, scope, composed=False)
                    )
                for keyword in node.keywords:
                    out.extend(
                        _fragments(keyword.value, prefix, True, scope, composed=False)
                    )
                return out
            for index, argument in enumerate(node.args):
                # A join is a value composition: every component is read from
                # the text the receiver and components before it contributed,
                # independently of the argument position the join sits in.
                out.extend(_fragments(argument, current, abstained, scope))
                if index == 0:
                    base = _known_text(argument)
                    if base:
                        current = _extend(current, base)
                else:
                    current = _extend(current, _contribution(argument))
            # A keyword is an operand only where its **role** is modelled. The
            # module form's first parameter is ``a`` -- ``posixpath.join(a,
            # *p)`` -- so ``a=`` is that first component, read from the text the
            # receiver and components before it contributed. Every other keyword
            # is a shape the scanner does not model, and is inventoried as
            # unresolved rather than dropped: scanning only ``node.args`` here
            # made ``os.path.join(a="crates/x")`` vanish from the inventory
            # entirely, which is a lost check rather than an abstention.
            for keyword in node.keywords:
                if module_form and keyword.arg == "a":
                    out.extend(_fragments(keyword.value, current, abstained, scope))
                    current = _extend(current, _contribution(keyword.value))
                else:
                    out.extend(
                        _fragments(
                            keyword.value, prefix, True, scope, composed=composed
                        )
                    )
        elif kind == "strjoin":
            separator = _fold_concat(node.func.value)
            for argument in node.args:
                if (
                    isinstance(argument, (ast.Tuple, ast.List))
                    and separator is not None
                ):
                    current = prefix
                    for index, element in enumerate(argument.elts):
                        if index:
                            current = _extend(current, separator)
                        # A join is a value composition: each element is read
                        # from the text the elements before it contributed,
                        # independently of the argument position the join sits
                        # in.
                        out.extend(_fragments(element, current, abstained, scope))
                        current = _extend(current, _contribution(element))
                elif isinstance(argument, (ast.Tuple, ast.List)):
                    # A computed separator: the elements' positions are unknown.
                    out.extend(
                        _fragments(argument, prefix, True, scope, composed=composed)
                    )
                else:
                    out.extend(
                        _fragments(argument, prefix, True, scope, composed=composed)
                    )
            # ``str.join``'s parameter is ``iterable``, and the scanner does not
            # model it, so a keyword here is inventoried as **unresolved**
            # rather than dropped -- scanning only ``node.args`` made
            # ``"".join(iterable=["crates/x"])`` vanish from the inventory.
            for keyword in node.keywords:
                out.extend(
                    _fragments(keyword.value, prefix, True, scope, composed=composed)
                )
        elif isinstance(node.func, ast.Name) and node.func.id in _TRANSFORMING_BUILTINS:
            # ``format("crates/x", ">40")`` rewrites its argument, so a bare
            # argument abstains. A *container* argument holds independent values,
            # so its elements keep their rootedness.
            for argument in node.args:
                if isinstance(argument, (ast.Tuple, ast.List, ast.Dict)):
                    out.extend(
                        _fragments(
                            argument, prefix, abstained, scope, composed=composed
                        )
                    )
                else:
                    out.extend(
                        _fragments(argument, prefix, True, scope, composed=composed)
                    )
            for keyword in node.keywords:
                if isinstance(keyword.value, (ast.Tuple, ast.List, ast.Dict)):
                    out.extend(
                        _fragments(
                            keyword.value,
                            prefix,
                            abstained,
                            scope,
                            composed=composed,
                        )
                    )
                else:
                    out.extend(
                        _fragments(
                            keyword.value,
                            prefix + (None,),
                            abstained,
                            scope,
                            composed=False,
                        )
                    )
        else:
            # A plain function call, or a call through an attribute on a
            # non-string receiver -- a library function. A *producer* builds its
            # value from an operand's text, so that operand keeps the enclosing
            # composition; a *consumer* takes its operands as independent
            # inputs, so the output-composition prefix does not apply to them.
            # A keyword is argument position rather than a value composition
            # **unless it is an operand**: a producer's keyword supplies the
            # produced value only when it *is* that value (``str``'s
            # ``object=``, not its ``encoding=``/``errors=`` controls), and a
            # consumer's keyword names the path it reads only when the role is
            # modelled (``open``'s ``file=``, ``shutil.copy``'s
            # ``src=``/``dst=``). An operand keyword is read exactly as a
            # positional operand is -- the enclosing composition reaches a
            # producer's, and a consumer's is read independently -- while every
            # other keyword stays in argument position as the documented
            # conservative abstention.
            operand_prefix = () if consumes else prefix
            operand_abstained = False if consumes else abstained
            operand_keywords = _operand_keywords(
                node, consumes=consumes, bindings=scope.bindings
            )
            for argument in node.args:
                out.extend(
                    _fragments(
                        argument,
                        operand_prefix,
                        operand_abstained,
                        scope,
                        composed=composed,
                    )
                )
            for keyword in node.keywords:
                if keyword.arg is not None and keyword.arg in operand_keywords:
                    out.extend(
                        _fragments(
                            keyword.value,
                            operand_prefix,
                            operand_abstained,
                            scope,
                            composed=composed,
                        )
                    )
                else:
                    out.extend(
                        _fragments(
                            keyword.value,
                            operand_prefix + (None,),
                            operand_abstained,
                            scope,
                            composed=False,
                        )
                    )
        return out
    if isinstance(node, ast.FormattedValue):
        if node.conversion != -1 or node.format_spec is not None:
            # ``!r``/``!a`` wrap and a format spec pads, so the value does not
            # begin the output.
            out.extend(_fragments(node.value, prefix, True, scope, composed=composed))
        else:
            out.extend(
                _fragments(node.value, prefix, abstained, scope, composed=composed)
            )
        if node.format_spec is not None:
            # A nested format spec is an expression too: ``f'{"x":{len("crates/x")}}'``
            # names a path inside the spec, and skipping it loses the fragment
            # from the inventory entirely rather than misclassifying it.
            out.extend(
                _fragments(node.format_spec, prefix, True, scope, composed=composed)
            )
        return out
    # Any other expression is a container of independent values -- a dict value,
    # a subscript, an alternative branch -- so recurse with the state inherited
    # rather than dropping the literals inside it.
    for child in ast.iter_child_nodes(node):
        out.extend(_fragments(child, prefix, abstained, scope, composed=composed))
    return out


def _expression_roots(tree: ast.AST) -> list[ast.expr]:
    """The outermost expression nodes, so each expression is classified once.

    ``ast.walk`` visits every node, including the constants *inside* a dynamic
    expression. Reading those directly would classify them as if they were the
    whole value, which is exactly the false positive this function exists to
    avoid: ``f"{root}/crates/x/{name}"`` must be read from the ``JoinedStr``, so
    its second constant part is known to follow a substitution.
    """
    roots: list[ast.expr] = []

    def visit(node: ast.AST, inside_expression: bool) -> None:
        for child in ast.iter_child_nodes(node):
            child_is_expression = isinstance(child, ast.expr)
            if child_is_expression and not inside_expression:
                roots.append(child)
            # A non-expression wrapper -- an ``ast.keyword``, a function default
            # -- keeps its children inside the expression, so a keyword value is
            # read from its call rather than as a value of its own.
            visit(child, inside_expression or child_is_expression)

    visit(tree, False)
    return roots


def _classified_fragments(root: Path) -> dict[tuple[Path, int, str], tuple[bool, bool]]:
    """Map ``(file, line, token)`` to ``(in_docstring, rooted)`` for tools/.

    A token is a docstring example only when *every* occurrence on that line is
    one, and rooted only when *some* occurrence is: a single code use makes it a
    configured path, and a single rooted use makes it readable as one.
    """
    found: dict[tuple[Path, int, str], tuple[bool, bool]] = {}
    for source_path in sorted(root.glob("tools/**/*.py")):
        try:
            tree = ast.parse(source_path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError) as error:  # pragma: no cover - loud by design
            raise AssertionError(f"cannot scan {source_path}: {error}") from error
        scope = _Scope(frozenset(_docstring_nodes(tree)), _module_bindings(tree))
        literal: dict[tuple[int, str], tuple[bool, bool]] = {}
        for node in _expression_roots(tree):
            for line, token, in_docstring, rooted in _fragments(node, (), False, scope):
                key = (line, token)
                prior = literal.get(key, (True, False))
                literal[key] = (prior[0] and in_docstring, prior[1] or rooted)
        # Combine with logical AND for docstring-ness and OR for rootedness, not
        # a dictionary overwrite: two occurrences can share a ``(line, token)``,
        # and letting either side win by merge order would classify a configured
        # path as prose, or hide a rooted use behind an embedded one. There is no
        # second pass to merge: composed chains are emitted inside the walk, so
        # an enclosing transformation's abstention cannot be OR-ed away.
        for (line, token), value in sorted(literal.items(), key=repr):
            found[(source_path, line, token)] = value
    return found


def iter_crate_literals(root: Path) -> list[tuple[Path, int, str, bool]]:
    """Return ``(file, line, token, in_docstring)`` for every ``crates/`` path.

    Each distinct ``(file, line, token)`` appears once, so a path named both as
    a literal and as a composed chain is not counted twice. The set includes
    embedded fragments, so a fragment the scanner cannot root is still visible
    to the suite rather than silently dropped. The scan's *reach* is a separate
    property, asserted by
    ``test_the_scan_reaches_files_below_a_tools_subdirectory`` and
    ``test_the_real_tree_scan_reaches_a_tools_subdirectory``: a scan that
    stopped recursing would return a smaller set and could not be seen from
    this function's contents alone.
    """
    return [
        (source_path, line, token, in_docstring)
        for (source_path, line, token), (in_docstring, _) in sorted(
            _classified_fragments(root).items(), key=repr
        )
    ]


def unresolved_fragments(root: Path) -> list[str]:
    """Fragments that are not rooted, so they cannot be read as repository paths.

    An **internal inventory of the scan**, not a contributor-facing diagnostic:
    it returns strings and nothing prints them. Its purpose is to keep an
    embedded fragment visible to the suite rather than silently dropped, so a
    new one fails ``test_the_real_tree_has_no_unresolved_path_fragments`` until
    it is explained. Inspect it by reading that test or calling this function.

    A structural template is excluded: a ``<...>`` token is not a path at all,
    so listing it here would be noise rather than an item to review.
    """
    return [
        f"{source_path.relative_to(root).as_posix()}:{line}: {token!r}"
        for (source_path, line, token), (_, rooted) in sorted(
            _classified_fragments(root).items(), key=repr
        )
        if not rooted
        and not any(character in token for character in _PLACEHOLDER_CHARACTERS)
    ]


def tracked_paths(root: Path) -> set[str]:
    """Return every git-tracked path in ``root`` as a posix relative string."""
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    return {path for path in result.stdout.split("\0") if path}


def glob_matches(root: Path, token: str, tracked: set[str]) -> bool:
    """Return whether a glob literal still matches a tracked path.

    A directory counts when a tracked file lives under it, so ``crates/*``
    stays meaningful even though it matches no file directly.
    """
    for match in root.glob(token):
        relative = match.relative_to(root).as_posix()
        if match.is_file():
            if relative in tracked:
                return True
        elif any(path.startswith(f"{relative}/") for path in tracked):
            return True
    return False


def path_literal_violations(
    root: Path,
    *,
    absent: dict[str, str] | None = None,
    deferred: dict[str, dict[str, str]] | None = None,
    examples: dict[str, str] | None = None,
) -> list[str]:
    """Return one message per ``crates/`` path that does not hold up.

    Only rooted fragments are checked. An unrooted fragment is part of a longer
    runtime value the scanner cannot see, so reporting it as a repository path
    would reject a path that exists; it is surfaced by
    :func:`unresolved_fragments` instead.
    """
    absent = ABSENT_PATHS if absent is None else absent
    deferred = DEFERRED_DEFECTS if deferred is None else deferred
    examples = DOCSTRING_EXAMPLES if examples is None else examples
    tracked = tracked_paths(root)
    violations: list[str] = []
    for (source_path, line, token), (in_docstring, rooted) in sorted(
        _classified_fragments(root).items(), key=repr
    ):
        where = f"{source_path.relative_to(root).as_posix()}:{line}"
        if token in examples:
            # Checked **before** the rootedness skip: the invariant is that an
            # example token appears only in a docstring, which is a property of
            # the token, not of whether this occurrence resolves. Reading it
            # after the skip let ``name + "crates/a/b/Cargo.toml"`` and
            # ``foo(path="crates/a/b/Cargo.toml")`` pass.
            if not in_docstring:
                violations.append(
                    f"{where}: {token!r} is allowlisted as a docstring example "
                    f"but is used in code, so it is a configured path and must "
                    f"resolve"
                )
            continue
        if not rooted:
            continue
        if any(character in token for character in _PLACEHOLDER_CHARACTERS):
            continue
        if any(character in token for character in _GLOB_CHARACTERS):
            if not glob_matches(root, token, tracked):
                violations.append(
                    f"{where}: glob literal {token!r} matches no tracked path"
                )
            continue
        if token in absent or token in deferred:
            continue
        if not (root / token).exists():
            violations.append(
                f"{where}: {token!r} does not exist in the tree. Repair the "
                f"configured path. ABSENT_PATHS, DEFERRED_DEFECTS and "
                f"DOCSTRING_EXAMPLES are not a way to silence active "
                f"configuration: they are for paths that must not exist, for "
                f"recorded defects that name an owner and a completion "
                f"condition, and for layout illustrations that appear only in "
                f"prose"
            )
    return violations


def absent_allowlist_violations(
    root: Path,
    *,
    absent: dict[str, str] | None = None,
    deferred: dict[str, dict[str, str]] | None = None,
    examples: dict[str, str] | None = None,
) -> list[str]:
    """Return one message per allowlisted-absent path that exists anyway."""
    absent = ABSENT_PATHS if absent is None else absent
    deferred = DEFERRED_DEFECTS if deferred is None else deferred
    examples = DOCSTRING_EXAMPLES if examples is None else examples
    return [
        f"{token!r} is allowlisted as absent but exists in the tree"
        for token in sorted({*absent, *deferred, *examples})
        if (root / token).exists()
    ]


def test_every_crate_path_literal_resolves() -> None:
    """The real tree: every configured ``crates/`` path holds up."""
    assert path_literal_violations(REPO_ROOT) == []


def test_the_scan_reaches_files_below_a_tools_subdirectory(tmp_path: Path) -> None:
    """The scan recurses into ``tools/`` subdirectories.

    Nothing else here can see a scan that stopped recursing: a smaller scan has
    fewer violations, so ``test_every_crate_path_literal_resolves`` passes on
    it, and the pinned embedded fragments live at the *top level* of ``tools/``,
    so the unresolved-fragments pin passes too. A probe one directory down is
    what makes the ``**`` observable -- without it the recursion has no
    coverage at all.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": 'SOURCE = "crates/missing-r14/top"\n',
            "tools/sub/probe.py": 'SOURCE = "crates/missing-r14/nested"\n',
        },
    )
    found = {
        path.relative_to(tmp_path).as_posix()
        for path, _line, _token, _doc in iter_crate_literals(tmp_path)
    }
    assert found == {"tools/probe.py", "tools/sub/probe.py"}, sorted(found)


def test_every_allowlisted_absent_path_is_absent() -> None:
    """A stale allowlist entry must fail, not silently pass."""
    assert absent_allowlist_violations(REPO_ROOT) == []


def test_every_allowlist_entry_carries_a_reason() -> None:
    for token, reason in {**ABSENT_PATHS, **DOCSTRING_EXAMPLES}.items():
        assert reason.strip(), f"{token!r} has no reason"
        assert token.startswith("crates/"), f"{token!r} is not a crates/ path"
    for token, record in DEFERRED_DEFECTS.items():
        assert token.startswith("crates/"), f"{token!r} is not a crates/ path"
        assert record["reason"].strip(), f"{token!r} has no reason"


def test_every_deferred_defect_names_an_owner_and_a_completion() -> None:
    """Structural bookkeeping: the fields are present and non-empty.

    This is a presence check, not a quality check. It cannot judge whether the
    owner is the right one, whether the completion condition is achievable, or
    whether the entry is still needed; human review owns all three. Its only job is to keep a deferral from being silent about who owns
    it and what finishes it.
    """
    for token, record in DEFERRED_DEFECTS.items():
        assert record["owner"].strip(), f"{token!r} defers without an owner"
        assert len(record["completion"].strip()) > 40, (
            f"{token!r} defers without a completion condition"
        )


def _write_fixture(root: Path, files: dict[str, str]) -> None:
    for relative, contents in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)


def _violations(root: Path) -> list[str]:
    """The checker against a fixture, with every real allowlist switched off."""
    return path_literal_violations(root, absent={}, deferred={}, examples={})


def test_a_missing_configured_path_is_reported(tmp_path: Path) -> None:
    """A tool whose configured path does not exist fails, not passes."""
    _write_fixture(
        tmp_path,
        {
            "tools/checker.py": 'SOURCE = Path("crates/moved/src/lib.rs")\n',
            "crates/still-here/src/lib.rs": "",
        },
    )
    violations = _violations(tmp_path)
    assert len(violations) == 1
    assert violations[0].startswith("tools/checker.py:1: 'crates/moved/src/lib.rs'")
    assert "does not exist in the tree" in violations[0]
    assert "not a way to silence active configuration" in violations[0]


def test_a_docstring_path_is_scanned_too(tmp_path: Path) -> None:
    """A stale docstring path is drift a reader will trust, so it fails too."""
    _write_fixture(
        tmp_path,
        {
            "tools/checker.py": '"""See crates/gone/src/lib.rs for the rule."""\n',
            "crates/still-here/src/lib.rs": "",
        },
    )
    violations = _violations(tmp_path)
    assert len(violations) == 1
    assert "'crates/gone/src/lib.rs' does not exist" in violations[0]


def test_a_missing_composed_path_is_reported(tmp_path: Path) -> None:
    """A ``/`` chain is a configured path too, so a missing target fails here.

    A tool can configure ``ROOT / "crates" / "<crate>" / "src" / "<file>.rs"``
    this way, and a literal-only scan cannot see it.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/checker.py": (
                'SOURCE = ROOT / "crates" / "moved" / "src" / "grade_protocol.rs"\n'
            ),
            "crates/still-here/src/lib.rs": "",
        },
    )
    violations = _violations(tmp_path)
    assert len(violations) == 1
    assert "'crates/moved/src/grade_protocol.rs' does not exist" in violations[0]


def test_a_composed_path_built_from_a_path_call_is_reported(tmp_path: Path) -> None:
    """``Path("crates") / "x" / "y"`` is the same configured path."""
    _write_fixture(
        tmp_path,
        {
            "tools/checker.py": 'SOURCE = Path("crates") / "moved" / "src" / "lib.rs"\n',
            "crates/still-here/src/lib.rs": "",
        },
    )
    violations = _violations(tmp_path)
    assert len(violations) == 1
    assert "'crates/moved/src/lib.rs' does not exist" in violations[0]


def test_a_resolving_composed_path_is_clean(tmp_path: Path) -> None:
    """The flat tree: a composed path that resolves reports nothing."""
    _write_fixture(
        tmp_path,
        {
            "tools/checker.py": (
                'SOURCE = ROOT / "crates" / "kept" / "src" / "grade_protocol.rs"\n'
            ),
            "crates/kept/src/grade_protocol.rs": "",
        },
    )
    assert _violations(tmp_path) == []


def test_a_dynamic_component_ends_the_literal_run(tmp_path: Path) -> None:
    """A variable component makes the chain dynamic; it must not be invented.

    Joining the literals either side of a variable would report
    ``crates/Cargo.toml`` for ``Path("crates") / name / "Cargo.toml"``, which is
    a path no tool configures.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/checker.py": 'SOURCE = Path("crates") / name / "Cargo.toml"\n',
        },
    )
    assert _violations(tmp_path) == []


@pytest.mark.parametrize(
    "expression",
    (
        'f"crates/missing-r14/{name}"',
        '"crates/missing-r14/" + name',
        '"crates/missing-r14/%s" % name',
    ),
)
def test_a_static_prefix_inside_a_dynamic_expression_is_reported(
    tmp_path: Path, expression: str
) -> None:
    """A runtime-assembled path is partially covered, not uncovered.

    The scanner does not reconstruct the complete runtime path, but the static
    literal prefix is in the AST and is validated. Describing these as "not
    covered" overstated the limit: a stale directory named in the prefix is
    caught, and only the dynamic remainder is invisible.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/checker.py": f'name = "leaf"\nSOURCE = {expression}\n',
        },
    )
    violations = _violations(tmp_path)
    assert len(violations) == 1
    assert "'crates/missing-r14' does not exist in the tree" in violations[0]


def test_a_fully_dynamic_expression_is_invisible(tmp_path: Path) -> None:
    """The other half of the limit: no static ``crates/`` prefix, nothing seen.

    Asserting only ``no violations`` would pass even if the expression *were*
    extracted as embedded, because an embedded fragment is not a violation
    either. The claim is that nothing is extracted at all, so that is what is
    asserted.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/checker.py": (
                'root = "crates"\nname = "missing-r14"\n'
                'SOURCE = f"{root}/{name}/leaf.rs"\n'
            ),
        },
    )
    assert _violations(tmp_path) == []
    assert iter_crate_literals(tmp_path) == []
    assert _classified_fragments(tmp_path) == {}


def test_a_fragment_after_a_dynamic_component_is_not_a_violation(
    tmp_path: Path,
) -> None:
    """The false positive: a fragment must not reject a path that exists.

    ``f"{root}/crates/missing-r14/leaf.rs"`` builds
    ``fixtures/crates/missing-r14/leaf.rs``. The scanner sees the
    ``crates/missing-r14/leaf.rs`` fragment but cannot see the ``fixtures/``
    prefix, so reporting it as a repository path would reject a path that
    exists -- the same defect class as a check that cannot see its failure mode,
    in the opposite direction.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": (
                'root = "fixtures"\nSOURCE = f"{root}/crates/missing-r14/leaf.rs"\n'
            ),
            "fixtures/crates/missing-r14/leaf.rs": "",
        },
    )
    assert _violations(tmp_path) == []
    assert unresolved_fragments(tmp_path) == [
        "tools/probe.py:2: 'crates/missing-r14/leaf.rs'"
    ]


def test_an_embedded_fragment_with_no_target_is_unresolved_not_a_violation(
    tmp_path: Path,
) -> None:
    """Absence does not make it a violation: the scanner cannot decide.

    The runtime path is unknown, so neither outcome is reportable as a
    repository path. The fragment is surfaced for a human to check.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": (
                'root = "fixtures"\nSOURCE = f"{root}/crates/missing-r14/leaf.rs"\n'
            ),
        },
    )
    assert _violations(tmp_path) == []
    assert unresolved_fragments(tmp_path) == [
        "tools/probe.py:2: 'crates/missing-r14/leaf.rs'"
    ]


@pytest.mark.parametrize(
    "expression",
    (
        'name + "crates/missing-r14/"',
        'f"{root}/crates/missing-r14/{name}"',
    ),
)
def test_a_trailing_or_embedded_fragment_is_unresolved(
    tmp_path: Path, expression: str
) -> None:
    """Both directions of "not at the start of the value" are embedded."""
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": (
                f'root = "fixtures"\nname = "leaf"\nSOURCE = {expression}\n'
            ),
        },
    )
    assert _violations(tmp_path) == []
    assert unresolved_fragments(tmp_path) == ["tools/probe.py:3: 'crates/missing-r14'"]


@pytest.mark.parametrize(
    "expression",
    (
        '"%s" % f"crates/missing-r14/{name}"',
        "f'{\"crates/missing-r14/%s\" % name}/y'",
        '"%s" % "crates/missing-r14/leaf.rs"',
    ),
)
def test_a_rooted_formatting_composition_is_checked(
    tmp_path: Path, expression: str
) -> None:
    """A composition whose value *begins* with the fragment is rooted.

    ``"%s" % f"crates/missing-r14/{name}"`` builds ``crates/missing-r14/<name>``
    and ``f'{"crates/missing-r14/%s" % name}/y'`` builds
    ``crates/missing-r14/<name>/y``. Both begin with the static fragment, so
    both are rooted under the stated contract -- classifying them embedded made
    a missing rooted path a false clean, the opposite of the false positive the
    embedded rule exists to prevent.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": f'name = "leaf"\nSOURCE = {expression}\n',
        },
    )
    violations = _violations(tmp_path)
    assert len(violations) == 1
    assert "'crates/missing-r14" in violations[0]
    assert unresolved_fragments(tmp_path) == []


def test_a_join_argument_under_a_readable_base_is_embedded(tmp_path: Path) -> None:
    """``os.path.join`` embeds its later arguments beneath the first.

    ``os.path.join("fixtures", "crates/missing-r14/y")`` builds
    ``fixtures/crates/missing-r14/y``. With that target present, reading the
    second argument as a repository path rejected a path that exists -- the
    embedded-fragment false-positive class, reached through a call rather than
    through a format.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": (
                'import os\nSOURCE = os.path.join("fixtures", "crates/missing-r14/y")\n'
            ),
            "fixtures/crates/missing-r14/y": "",
        },
    )
    assert _violations(tmp_path) == []
    assert unresolved_fragments(tmp_path) == [
        "tools/probe.py:2: 'crates/missing-r14/y'"
    ]


def test_a_join_argument_under_an_unknown_base_is_checked(tmp_path: Path) -> None:
    """The other side: an unreadable base leaves the component rooted.

    ``os.path.join(ROOT, "crates/missing-r14/y")`` is the ``ROOT / "crates/x"``
    convention through a call, so it must stay checkable. The rule is not "call
    arguments are embedded"; it is "a readable literal before a fragment makes
    it embedded".
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": (
                "import os, pathlib\nROOT = pathlib.Path('.')\n"
                'SOURCE = os.path.join(ROOT, "crates/missing-r14/y")\n'
            ),
        },
    )
    violations = _violations(tmp_path)
    assert len(violations) == 1
    assert "'crates/missing-r14/y'" in violations[0]


# --------------------------------------------------------------------------- #
# The classifier's specification
# --------------------------------------------------------------------------- #
#
# This is **the scanner's classification specification**, not a runtime oracle:
# no expression here is evaluated. Each row says what the scanner must do with
# an expression, and the suite checks the scanner against it.
#
# Fields:
#
#   label       a stable id, so a failure names the row
#   expression  Python source whose value contains a ``crates/...`` fragment
#   reference   ``True`` when the fragment is **checked as a repository-root
#               reference** -- that is, when the scanner must report a missing
#               target -- and ``False`` when the scanner must abstain
#   token       the fragment the scanner must extract, or ``None`` when the
#               expression contains no extractable ``crates/`` fragment
#
# To add a row: write the expression, decide whether the fragment is **checked
# as a repository-root reference**, and set ``reference`` accordingly. Runtime
# value is evidence for that decision, not the decision itself -- see below. A
# row whose expression raises when evaluated has no runtime value to agree with;
# its label says so rather than implying agreement (``format attribute access``
# is the one such row: ``"{0.attr}".format("crates/...")`` raises
# ``AttributeError``, and the row is a statement about the scanner's shape
# handling).
#
# ``reference`` is deliberately narrower than "the runtime value begins with the
# fragment". An unsupported transformation abstains even when its runtime value
# happens to be unchanged -- ``"%20s" % "crates/missing-r14/y"`` is unchanged at
# that width and abstains anyway -- because abstaining is honest and guessing is
# not. So decide from the **transformation**, and use the runtime value to check
# the decision, not to make it.
_PREFIX_MATRIX = (
    # The fragment begins the value.
    ("f-string prefix", 'f"crates/missing-r14/{name}"', True, "crates/missing-r14"),
    ("concat left", '"crates/missing-r14/" + name', True, "crates/missing-r14"),
    ("percent", '"crates/missing-r14/%s" % name', True, "crates/missing-r14"),
    (
        "format receiver",
        '"crates/missing-r14/{}".format(name)',
        True,
        "crates/missing-r14",
    ),
    (
        "pathlib div",
        'pathlib.Path("crates/missing-r14") / name',
        True,
        "crates/missing-r14",
    ),
    (
        "percent from tuple",
        '"%s/%s" % ("crates/missing-r14", name)',
        True,
        "crates/missing-r14",
    ),
    ("str.join", '"".join(["crates/missing-r14/", name])', True, "crates/missing-r14"),
    (
        "ROOT div literal",
        'ROOT / "crates/missing-r14/x.json"',
        True,
        "crates/missing-r14/x.json",
    ),
    (
        "dict value",
        '{"p": "crates/missing-r14/x.json"}',
        True,
        "crates/missing-r14/x.json",
    ),
    (
        "percent of f-string",
        '"%s" % f"crates/missing-r14/{n}"',
        True,
        "crates/missing-r14",
    ),
    (
        "f-string of percent",
        "f'{\"crates/missing-r14/%s\" % n}/y'",
        True,
        "crates/missing-r14",
    ),
    (
        "percent of literal",
        '"%s" % "crates/missing-r14/y"',
        True,
        "crates/missing-r14/y",
    ),
    (
        "os.path.join under ROOT",
        'os.path.join(ROOT, "crates/missing-r14/y")',
        True,
        "crates/missing-r14/y",
    ),
    (
        "empty-prefix concat",
        '"" + "crates/missing-r14/y"',
        True,
        "crates/missing-r14/y",
    ),
    (
        "empty-prefix f-string",
        '"" + f"crates/missing-r14/{name}"',
        True,
        "crates/missing-r14",
    ),
    (
        "format field 1",
        '"{1}".format("unused", "crates/missing-r14/y")',
        True,
        "crates/missing-r14/y",
    ),
    (
        "explicit concat of literals",
        '("crates/" + "missing-r14/y")',
        True,
        "crates/missing-r14/y",
    ),
    # A single literal whose text refers to a repository path: the words before
    # the mention are prose, not a path prefix.
    (
        "prose reference",
        '"See crates/missing-r14/x for the rule"',
        True,
        "crates/missing-r14/x",
    ),
    (
        "instruction reference",
        '"Follow @README.md and @crates/missing-r14/README.md."',
        True,
        "crates/missing-r14/README.md",
    ),
    # A separate contribution precedes the fragment.
    (
        "f-string after dynamic",
        'f"{root}/crates/missing-r14/{name}"',
        False,
        "crates/missing-r14",
    ),
    ("concat right", 'name + "crates/missing-r14/"', False, "crates/missing-r14"),
    (
        "os.path.join literal base",
        'os.path.join("fixtures", "crates/missing-r14/y")',
        False,
        "crates/missing-r14/y",
    ),
    (
        "slash join",
        '"/".join(["fixtures", "crates/missing-r14/y"])',
        False,
        "crates/missing-r14/y",
    ),
    (
        "join under ROOT then literal",
        'os.path.join(ROOT, "fixtures", "crates/missing-r14/y")',
        False,
        "crates/missing-r14/y",
    ),
    (
        "join under empty then literal",
        'os.path.join("", "fixtures", "crates/missing-r14/y")',
        False,
        "crates/missing-r14/y",
    ),
    (
        "Path literal base",
        'pathlib.Path("fixtures") / "crates/missing-r14/y"',
        False,
        "crates/missing-r14/y",
    ),
    (
        "nested div keeps its base",
        'pathlib.Path("fixtures") / "sub" / "crates/missing-r14/y"',
        False,
        "crates/missing-r14/y",
    ),
    (
        "composed chain keeps its base",
        'pathlib.Path("fixtures") / "crates" / "missing-r14" / "y"',
        False,
        "crates/missing-r14/y",
    ),
    (
        "receiver joinpath keeps its base",
        'pathlib.Path("fixtures").joinpath("crates/missing-r14/y")',
        False,
        "crates/missing-r14/y",
    ),
    (
        "mapping percent",
        '"%(base)s/%(path)s" % {"base": "fixtures", "path": "crates/missing-r14/y"}',
        False,
        "crates/missing-r14/y",
    ),
    (
        "percent percent",
        '"%%/%s" % "crates/missing-r14/y"',
        False,
        "crates/missing-r14/y",
    ),
    ("percent width", '"%20s" % "crates/missing-r14/y"', False, "crates/missing-r14/y"),
    (
        "format prefixed",
        '"fixtures/{}".format("crates/missing-r14/y")',
        False,
        "crates/missing-r14/y",
    ),
    (
        "format index access",
        '"{0[0]}".format("crates/missing-r14/y")',
        False,
        "crates/missing-r14/y",
    ),
    (
        # No runtime value: this raises AttributeError, so the row states what
        # the scanner must do with the shape rather than agreeing with a value.
        "format attribute access (no runtime value)",
        '"{0.attr}".format("crates/missing-r14/y")',
        False,
        "crates/missing-r14/y",
    ),
    (
        "replace",
        '"crates/missing-r14/y".replace("crates", "fixtures")',
        False,
        "crates/missing-r14/y",
    ),
    (
        "removeprefix",
        '"crates/missing-r14/y".removeprefix("crates/")',
        False,
        "crates/missing-r14/y",
    ),
    (
        "removesuffix",
        '"crates/missing-r14/y".removesuffix("/y")',
        False,
        "crates/missing-r14/y",
    ),
    (
        "computed receiver transform",
        '"{}".format("crates/missing-r14/y").removeprefix("crates/")',
        False,
        "crates/missing-r14/y",
    ),
    (
        "folded receiver transform",
        '("crates/" + "missing-r14/y").removeprefix("crates/")',
        False,
        "crates/missing-r14/y",
    ),
    (
        "unbound string transform",
        'str.removeprefix("crates/missing-r14/y", "crates/")',
        False,
        "crates/missing-r14/y",
    ),
    ("slice", '"crates/missing-r14/y"[7:]', False, "crates/missing-r14/y"),
    ("repeat zero", '"crates/missing-r14/y" * 0', False, "crates/missing-r14/y"),
    (
        "folded composition",
        '"fixtures/" + "crates/missing-r14/y"',
        False,
        "crates/missing-r14/y",
    ),
    ("f-string repr", "f'{\"crates/missing-r14/y\"!r}'", False, "crates/missing-r14/y"),
    (
        "keyword argument",
        'foo(path="crates/missing-r14/x.json")',
        False,
        "crates/missing-r14/x.json",
    ),
    # A keyword whose value is an independent path constructor is a configured
    # path: ``add_argument(default=Path("crates/x"))`` names the directory.
    (
        "keyword path constructor",
        'foo(default=pathlib.Path("crates/missing-r14/y"))',
        True,
        "crates/missing-r14/y",
    ),
    # Path *readers* and *producers* keep their rooted checks -- ``read_text``,
    # ``glob``, ``as_posix``, ``str(Path(...))`` and ``os.fspath(...)`` all
    # return or consume the path itself. Path *transformers* abstain.
    (
        "path reader read_text",
        'pathlib.Path("crates/missing-r14/y").read_text()',
        True,
        "crates/missing-r14/y",
    ),
    (
        "path reader glob",
        'root.glob("crates/missing-r14/**/*.rs")',
        True,
        "crates/missing-r14/**/*.rs",
    ),
    (
        "path producer as_posix",
        'pathlib.Path("crates/missing-r14/y").as_posix()',
        True,
        "crates/missing-r14/y",
    ),
    (
        "path producer str",
        'str(pathlib.Path("crates/missing-r14/y"))',
        True,
        "crates/missing-r14/y",
    ),
    (
        "path producer fspath",
        'os.fspath(pathlib.Path("crates/missing-r14/y"))',
        True,
        "crates/missing-r14/y",
    ),
    # An unmodelled method on a non-string receiver is a consuming/library call,
    # not a transformation, so its receiver keeps its rooted check. ``absolute``
    # is not a modelled transformer; the fallback is what roots it.
    (
        "unmodelled method on a non-string receiver",
        'pathlib.Path("crates/missing-r14/y").absolute()',
        True,
        "crates/missing-r14/y",
    ),
    (
        "path transformer with_name",
        'pathlib.Path("crates/missing-r14/y").with_name("kept")',
        False,
        "crates/missing-r14/y",
    ),
    (
        "path transformer relative_to",
        'pathlib.Path("crates/missing-r14/y").relative_to("crates")',
        False,
        "crates/missing-r14/y",
    ),
    (
        "producer then transform",
        'pathlib.Path("crates/missing-r14/y").as_posix().removeprefix("crates/")',
        False,
        "crates/missing-r14/y",
    ),
    (
        "fspath then transform",
        'os.fspath(pathlib.Path("crates/missing-r14/y")).removeprefix("crates/")',
        False,
        "crates/missing-r14/y",
    ),
    (
        "str then transform",
        'str(pathlib.Path("crates/missing-r14/y")).removeprefix("crates/")',
        False,
        "crates/missing-r14/y",
    ),
    (
        "str of chain then transform",
        'str(pathlib.Path("crates") / "missing-r14" / "y").removeprefix("crates/")',
        False,
        "crates/missing-r14/y",
    ),
    (
        "computed separator join",
        '("fixtures/" + "").join(["", "crates/missing-r14/y"])',
        False,
        "crates/missing-r14/y",
    ),
    (
        "transforming builtin",
        'format("crates/missing-r14/y", ">40")',
        False,
        "crates/missing-r14/y",
    ),
    # A composition that encloses a path constructor: the constructor's
    # argument is the path, but the enclosing value already contributed text.
    (
        "concat around constructor",
        '"fixtures/" + str(pathlib.Path("crates/missing-r14/y"))',
        False,
        "crates/missing-r14/y",
    ),
    (
        "f-string around constructor",
        "f'fixtures/{pathlib.Path(\"crates/missing-r14/y\")}'",
        False,
        "crates/missing-r14/y",
    ),
    (
        "join around constructor",
        '"/".join(["fixtures", str(pathlib.Path("crates/missing-r14/y"))])',
        False,
        "crates/missing-r14/y",
    ),
    # A composition that starts *inside* a keyword argument: the keyword's
    # argument-position state must not leak through the composition boundary, or
    # the constructor's argument is read from an empty prefix and falsely rooted.
    (
        "keyword f-string around constructor",
        "foo(default=f'fixtures/{pathlib.Path(\"crates/missing-r14/y\")}')",
        False,
        "crates/missing-r14/y",
    ),
    (
        "keyword string join around constructor",
        'foo(default="/".join(["fixtures", str(pathlib.Path("crates/missing-r14/y"))]))',
        False,
        "crates/missing-r14/y",
    ),
    (
        "keyword path join around constructor",
        'foo(default=pathlib.Path("fixtures").joinpath(pathlib.Path("crates/missing-r14/y")))',
        False,
        "crates/missing-r14/y",
    ),
    # A reader's consumed receiver and a consumer's input argument are
    # independent of the value the enclosing expression builds: the composition
    # prefix belongs to the text the reader *returns*, not the path it consumes.
    (
        "reader receiver under composition",
        '"fixtures/" + str(pathlib.Path("crates/missing-r14/y").read_text())',
        True,
        "crates/missing-r14/y",
    ),
    (
        "consumer argument under composition",
        '"fixtures/" + str(os.stat(pathlib.Path("crates/missing-r14/y")).st_size)',
        True,
        "crates/missing-r14/y",
    ),
    # A *producer*'s keyword supplies the produced value, so it is read as a
    # positional operand rather than as an independent argument: the enclosing
    # composition reaches it and the constructor inherits it.
    (
        "producer keyword under composition",
        '"fixtures/" + str(object=pathlib.Path("crates/missing-r14/y"))',
        False,
        "crates/missing-r14/y",
    ),
    # A producer's keyword is an operand only when it *supplies the produced
    # value*. ``str``'s ``object`` does; its ``encoding``/``errors`` controls
    # decode the input bytes and never reach the result, so they stay in
    # argument position.
    (
        "producer value keyword",
        'str(object="crates/missing-r14/y")',
        True,
        "crates/missing-r14/y",
    ),
    (
        "producer control keyword",
        'str(b"abc", errors="crates/missing-r14/y")',
        False,
        "crates/missing-r14/y",
    ),
    # A *consumer*'s keyword is an operand only when it names a path the call
    # reads. ``open``'s ``file`` does, so it is read exactly as the positional
    # operand is -- the scanner already models ``open`` as a consumer.
    (
        "modelled consumer path keyword",
        'open(file="crates/missing-r14/y")',
        True,
        "crates/missing-r14/y",
    ),
    # A role is keyed on a callee *name*, so it applies only when the module's
    # binding is the one the role assumes. This fixture imports nothing, so
    # ``shutil`` is not a proven module binding and the role abstains -- the
    # same verdict a shadowing assignment produces.
    (
        "unproven dotted role",
        'shutil.copy(src="crates/missing-r14/y")',
        False,
        "crates/missing-r14/y",
    ),
    # A constructor component after the first is a value-composition operand, so
    # a *nested* constructor inherits the accumulated text instead of clearing
    # it: ``Path("fixtures", Path("crates/x"))`` builds ``fixtures/crates/x``.
    (
        "nested constructor component",
        'pathlib.Path("fixtures", pathlib.Path("crates/missing-r14/y"))',
        False,
        "crates/missing-r14/y",
    ),
    # The module join's first parameter is ``a`` -- ``posixpath.join(a, *p)`` --
    # so ``a=`` is that component and stays checked.
    (
        "module join a= keyword",
        'os.path.join(a="crates/missing-r14/y")',
        True,
        "crates/missing-r14/y",
    ),
    # A **keyword-only** constructor is still a constructor: its keyword is an
    # unmodelled shape, inventoried as unresolved rather than asserted rooted.
    # Dispatching only constructors *with* positional arguments sent this shape
    # through generic-call handling, where the nested constructor cleared the
    # enclosing composition and became rooted.
    (
        "keyword-only constructor under composition",
        '"fixtures/" + str(pathlib.Path(foo=pathlib.Path("crates/missing-r14/y")))',
        False,
        "crates/missing-r14/y",
    ),
    # The *output* abstention of a transforming builtin describes the value the
    # builtin returns, not the path a reader inside it consumes, so it does not
    # reach the reader's receiver.
    (
        "transforming builtin around reader",
        '"fixtures/" + repr(pathlib.Path("crates/missing-r14/y").read_text())',
        True,
        "crates/missing-r14/y",
    ),
    # Path-valued properties transform the path.
    (
        "path property parent",
        'pathlib.Path("crates/missing-r14/y").parent',
        False,
        "crates/missing-r14/y",
    ),
    # A conditional alternative can be the value, so a string alternative makes
    # the conditional a string.
    (
        "conditional string receiver",
        '("crates/missing-r14/y" if True else "unused").removeprefix("crates/")',
        False,
        "crates/missing-r14/y",
    ),
    # A receiver-based join whose receiver is unreadable: the components'
    # positions are unknown.
    (
        "transformed receiver joinpath",
        'pathlib.Path("fixtures/x").with_name("kept").joinpath("crates/missing-r14/y")',
        False,
        "crates/missing-r14/y",
    ),
    (
        "path transformer with_suffix",
        'pathlib.Path("crates/missing-r14/y").with_suffix(".rs")',
        False,
        "crates/missing-r14/y",
    ),
    (
        "path transformer with_stem",
        'pathlib.Path("crates/missing-r14/y").with_stem("kept")',
        False,
        "crates/missing-r14/y",
    ),
    # A nested format spec is an expression too: the fragment must be extracted
    # and inventoried, not lost. It is **rooted**, not abstained: the spec's
    # padding applies to the field's value (``"x"``), not to the operand of
    # ``len`` inside it, and ``len`` is a consumer whose argument is an
    # independent input -- the same reason a bare ``len("crates/x")`` is rooted.
    # Reading the spec's own abstention into ``len``'s operand was the same
    # output-transformation leak that made ``repr(Path("crates/x").read_text())``
    # abstain on a path it genuinely reads.
    (
        "nested format spec",
        'f\'{"x":{len("crates/missing-r14/y")}}\'',
        True,
        "crates/missing-r14/y",
    ),
    # No extractable fragment: the value has no static ``crates/`` text.
    ("fully dynamic", 'f"{root}/{name}/leaf.rs"', False, None),
)


@pytest.mark.parametrize(
    ("label", "expression", "reference", "token"),
    _PREFIX_MATRIX,
    ids=[row[0] for row in _PREFIX_MATRIX],
)
def test_the_classifier_agrees_with_the_specification(
    tmp_path: Path, label: str, expression: str, reference: bool, token: str | None
) -> None:
    """The scanner's classification of an expression, row by row.

    ``reference`` is whether the fragment must be *checked as a repository-root
    reference*. The assertion is on the classification, not only on whether some
    violation appeared: the fragment must be extracted, and an abstained
    fragment must appear in the unresolved inventory. That is what makes the row
    a specification rather than a smoke test.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": (
                "import os, pathlib\nROOT = pathlib.Path('.')\nname = 'leaf'\n"
                f"SOURCE = {expression}\n"
            ),
        },
    )
    classified = _classified_fragments(tmp_path)
    extracted = {fragment for (_, _, fragment) in classified}

    if token is None:
        assert extracted == set(), label
        return

    assert token in extracted, label
    checked = {
        fragment for (_, _, fragment), (_, rooted) in classified.items() if rooted
    }
    assert checked == ({token} if reference else set()), label

    violations = _violations(tmp_path)
    assert bool(violations) == reference, label
    if not reference:
        assert any(token in entry for entry in unresolved_fragments(tmp_path)), label


def test_the_declared_path_properties_are_the_expected_set() -> None:
    """The property set is pinned, so a removal cannot silently drop its own case.

    ``test_every_declared_path_property_abstains_on_its_receiver`` is
    parameterized over ``_PATH_PROPERTIES``: removing an entry there removes the
    case that would have caught it, and the suite stays green. Deleting only
    ``stem``, or only ``parents``, would change ``Path("crates/x").stem`` /
    ``Path("crates/x").parents[0]`` from unresolved to rooted while every
    matrix row and the rest of the module still pass.
    """
    assert _PATH_PROPERTIES == _DECLARED_PATH_PROPERTIES


def _property_access(prop: str) -> str:
    """The attribute access for a declared path property, indexing the sequence one."""
    return "parents[0]" if prop == "parents" else prop


@pytest.mark.parametrize("prop", sorted(_DECLARED_PATH_PROPERTIES))
def test_every_declared_path_property_abstains_on_its_receiver(
    tmp_path: Path, prop: str
) -> None:
    """Each declared property extracts its receiver, abstains on it, and inventories it.

    Parameterized over the *declared* literal rather than ``_PATH_PROPERTIES``,
    so removing a property from the scanner's set leaves this case running and
    failing rather than quietly deleting it; the equality test above keeps the
    two sets in step. The assertion is on extraction, rootedness **and**
    inventory membership -- not merely that no violation appeared -- because a
    property that stopped abstaining would root the receiver and, with the real
    target present, name a nonexistent repository-root path while vanishing from
    the unresolved inventory.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": (
                "import pathlib\n"
                f'SOURCE = pathlib.Path("crates/missing-r14/y").{_property_access(prop)}\n'
            ),
        },
    )
    classified = _classified_fragments(tmp_path)
    extracted = {fragment for (_, _, fragment) in classified}
    assert "crates/missing-r14/y" in extracted, prop
    assert not any(rooted for (_, rooted) in classified.values()), prop
    assert unresolved_fragments(tmp_path) == [
        "tools/probe.py:2: 'crates/missing-r14/y'"
    ], prop


def test_a_path_method_argument_is_still_checked(tmp_path: Path) -> None:
    """A method on a path value is not a string transformation.

    ``root.glob("crates/**/*.rs")`` and ``(here / "crates/x").read_text()`` read
    paths; they do not rewrite strings. Reading every unmodelled method as a
    transformation embedded their arguments and lost three real sites, so the
    string-transformation rule is gated on the receiver being a string value.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": 'SOURCE = root.glob("crates/missing-r14/**/*.rs")\n',
        },
    )
    violations = _violations(tmp_path)
    assert len(violations) == 1
    assert "glob literal" in violations[0]


def test_a_path_method_receiver_is_still_checked(tmp_path: Path) -> None:
    """The receiver of a method on a path value keeps its own rootedness."""
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": 'SOURCE = (here / "crates/missing-r14/y").read_text()\n',
        },
    )
    violations = _violations(tmp_path)
    assert len(violations) == 1
    assert "'crates/missing-r14/y'" in violations[0]


def test_a_reader_under_a_composition_still_checks_its_receiver(
    tmp_path: Path,
) -> None:
    """A composition prefix belongs to the text a reader *returns*, not the path it *consumes*.

    ``"fixtures/" + str(Path("crates/x").read_text())`` builds
    ``"fixtures/<contents>"``, so the prefix is not a prefix of the path
    ``read_text`` reads. Reading the receiver from the enclosing composition
    made the required input path unresolved, and removing it changed nothing --
    a missing receiver that the scanner could not see.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": (
                'SOURCE = "fixtures/" + str(pathlib.Path("crates/missing-r14/y")'
                ".read_text())\n"
            ),
        },
    )
    violations = _violations(tmp_path)
    assert len(violations) == 1
    assert "'crates/missing-r14/y'" in violations[0]


def test_a_consumer_argument_under_a_composition_is_still_checked(
    tmp_path: Path,
) -> None:
    """A library call's input argument is independent of the value the call's result joins.

    ``"fixtures/" + str(os.stat(Path("crates/x")).st_size)`` builds
    ``"fixtures/<size>"``; ``crates/x`` is an *input* to ``os.stat``, not part
    of the returned text, so it keeps its rooted check.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": (
                'SOURCE = "fixtures/" + str(os.stat(pathlib.Path('
                '"crates/missing-r14/y")).st_size)\n'
            ),
        },
    )
    violations = _violations(tmp_path)
    assert len(violations) == 1
    assert "'crates/missing-r14/y'" in violations[0]


def test_the_declared_value_producer_methods_are_the_expected_set() -> None:
    """The producer-method set is pinned, so a removal cannot silently drop its own case.

    ``test_every_declared_producer_keeps_the_composition`` is parameterized over
    ``_DECLARED_VALUE_PRODUCER_METHODS``, so removing an entry from
    ``_VALUE_PRODUCER_METHODS`` leaves that case running and failing rather than
    quietly deleting it. This equality test is what also catches an *addition*
    the regression does not yet cover.
    """
    assert _VALUE_PRODUCER_METHODS == _DECLARED_VALUE_PRODUCER_METHODS


# One row per declared producer, method or call. The expression is the producer
# applied to a path, and the row is the *operand* of a composition: the whole
# point is that the producer's value does not begin the enclosing value, so the
# fragment is embedded and inventoried rather than checked as a repository path.
_DECLARED_PRODUCERS = (
    *(
        (f"method {method}", f'pathlib.Path("crates/missing-r14/y").{method}()')
        for method in sorted(_DECLARED_VALUE_PRODUCER_METHODS)
    ),
    *(
        (f"call {call}", f'{call}(pathlib.Path("crates/missing-r14/y"))')
        for call in _DECLARED_PRODUCER_CALLS
    ),
)


@pytest.mark.parametrize(
    ("label", "producer"),
    _DECLARED_PRODUCERS,
    ids=[row[0] for row in _DECLARED_PRODUCERS],
)
def test_every_declared_producer_keeps_the_composition(
    tmp_path: Path, label: str, producer: str
) -> None:
    """Every declared producer's operand keeps the enclosing composition and abstains.

    Parameterized over the *declared* literals rather than over the scanner's
    own sets, so removing ``as_posix`` from ``_VALUE_PRODUCER_METHODS`` or
    ``os.fspath``'s recognition from :func:`_consumes_operands` leaves the case
    running and failing. Without that pin, either mutant changes
    ``"fixtures/" + <producer>`` from unresolved to rooted while **every other
    test still passes**, because the matrix rows that cover these producers are
    uncomposed -- a bare ``Path("crates/x").as_posix()`` is rooted either way.

    The assertion is on extraction, rootedness **and** inventory membership, not
    merely that some violation appeared: a producer that stopped being a
    producer roots the fragment, and with the real target present it then names
    a nonexistent repository-root path while vanishing from the inventory.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": f'SOURCE = "fixtures/" + {producer}\n',
        },
    )
    classified = _classified_fragments(tmp_path)
    extracted = {fragment for (_, _, fragment) in classified}
    assert "crates/missing-r14/y" in extracted, label
    assert not any(rooted for (_, rooted) in classified.values()), label
    assert unresolved_fragments(tmp_path) == [
        "tools/probe.py:1: 'crates/missing-r14/y'"
    ], label


# The producers whose composed runtime value genuinely *is* ``fixtures/crates/x``,
# so the fixture can place the real target there and the false-violation claim is
# exact. ``as_uri`` is excluded: its runtime value is ``file:///.../crates/x``,
# not the fixture path, so it is covered by the classification regression above
# and not by a runtime claim here.
_RUNTIME_COMPOSED_PRODUCERS = (
    ("method as_posix", 'pathlib.Path("crates/x").as_posix()'),
    ("call os.fspath", 'os.fspath(pathlib.Path("crates/x"))'),
    ("builtin str keyword", 'str(object=pathlib.Path("crates/x"))'),
)


@pytest.mark.parametrize(
    ("label", "producer"),
    _RUNTIME_COMPOSED_PRODUCERS,
    ids=[row[0] for row in _RUNTIME_COMPOSED_PRODUCERS],
)
def test_a_composed_producer_cannot_falsely_report_a_present_path(
    tmp_path: Path, label: str, producer: str
) -> None:
    """With the runtime target present, a composed producer reports no violation.

    ``"fixtures/" + Path("crates/x").as_posix()`` builds ``fixtures/crates/x``,
    so the fixture places a real file there and leaves repository-root
    ``crates/x`` absent. Rooting the fragment then reports a path that does not
    exist while the path it names is present -- a false violation, and the
    inventory entry is lost with it. The same shape is what a producer keyword
    leaked: ``"fixtures/" + str(object=Path("crates/x"))``.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": f'SOURCE = "fixtures/" + {producer}\n',
            "fixtures/crates/x/keep.txt": "",
        },
    )
    assert _violations(tmp_path) == [], label
    assert unresolved_fragments(tmp_path) == ["tools/probe.py:1: 'crates/x'"], label


def test_a_producer_keyword_keeps_the_enclosing_composition(tmp_path: Path) -> None:
    """A producer's keyword supplies its value, so it is read as an operand, not an argument.

    ``str(object=Path("crates/x"))`` builds ``crates/x`` from ``object``, so
    ``"fixtures/" + str(object=Path("crates/x"))`` builds ``fixtures/crates/x``.
    Reading the keyword as an independent argument reset the constructor's
    prefix to empty and rooted the fragment -- with the real target present at
    ``fixtures/crates/x`` and repository-root ``crates/x`` absent, that is a
    missing-path violation for a path that exists, and the fragment disappears
    from the unresolved inventory.

    A keyword is an operand only when its role makes it one, so an **unlisted**
    keyword keeps the argument-position treatment: ``foo`` is not a producer and
    ``path`` is not a listed role, so ``foo(path="crates/x")`` stays embedded.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": (
                'SOURCE = "fixtures/" + str(object=pathlib.Path("crates/x"))\n'
                'OTHER = foo(path="crates/x")\n'
            ),
            "fixtures/crates/x/keep.txt": "",
        },
    )
    classified = _classified_fragments(tmp_path)
    assert not any(rooted for (_, rooted) in classified.values())
    assert unresolved_fragments(tmp_path) == [
        "tools/probe.py:1: 'crates/x'",
        "tools/probe.py:2: 'crates/x'",
    ]
    assert _violations(tmp_path) == []


@pytest.mark.parametrize("control", ["encoding", "errors"])
def test_a_producer_control_keyword_stays_in_argument_position(
    tmp_path: Path, control: str
) -> None:
    """Only the keyword that *supplies* a producer's value is read as an operand.

    ``str``'s ``object`` is the value ``str`` returns, but ``encoding`` and
    ``errors`` decode the *input* bytes and never reach the result:
    ``str(b"abc", errors="crates/x")`` returns ``'abc'`` at runtime. Reading
    every producer keyword as produced text rooted ``crates/x`` and reported a
    missing-path violation where runtime succeeds -- a false positive, the
    opposite of the conservative direction, and the fragment also left the
    unresolved inventory.

    The control is the value keyword itself: ``str(object="crates/x")`` *does*
    produce ``crates/x``, so it stays checked.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": (
                f'SOURCE = str(b"abc", {control}="crates/x")\n'
                'OTHER = str(object="crates/x")\n'
            ),
        },
    )
    classified = _classified_fragments(tmp_path)
    rooted_lines = {line for (_, line, _), (_, rooted) in classified.items() if rooted}
    assert rooted_lines == {2}, control
    assert unresolved_fragments(tmp_path) == ["tools/probe.py:1: 'crates/x'"], control
    # Only line 2 is checked, so the violation is the value keyword's and not
    # the control keyword's.
    violations = _violations(tmp_path)
    assert len(violations) == 1, control
    assert "tools/probe.py:2:" in violations[0], control


@pytest.mark.parametrize(
    ("label", "expression"),
    [
        ("builtin open", 'open(file="crates/x")'),
        ("shutil.copy src", 'shutil.copy(src="crates/x", dst="keep")'),
        ("shutil.copy dst", 'shutil.copy(src="keep", dst="crates/x")'),
    ],
    ids=["builtin open", "shutil.copy src", "shutil.copy dst"],
)
def test_a_modelled_consumers_path_keyword_is_checked(
    tmp_path: Path, label: str, expression: str
) -> None:
    """A modelled consumer's path keyword is read exactly as its positional operand is.

    The scanner **already models ``open`` as a consumer** -- that is what
    ``_consumes_operands`` is for -- so ``open("crates/x")`` positionally is
    checked while ``open(file="crates/x")`` by keyword was not, though runtime
    raises ``FileNotFoundError`` for both. That is an internal inconsistency,
    not a conservative abstention: the documented approximation covers
    expressions the scanner does not model, not a modelled call behaving
    differently by argument-passing style.

    The fixture imports ``shutil`` because the role is proven only against the
    binding it assumes; a dotted role on an unimported name abstains, which is
    the shadowing discipline of
    ``test_a_shadowed_module_name_does_not_receive_a_module_role``.

    Both directions are executed. With the target absent the fragment is a
    violation; with it present the scan is clean and the fragment is rooted
    rather than inventoried as unresolved.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": f"import shutil\nSOURCE = {expression}\n",
        },
    )
    violations = _violations(tmp_path)
    assert len(violations) == 1, label
    assert "'crates/x'" in violations[0], label
    assert unresolved_fragments(tmp_path) == [], label

    (tmp_path / "crates" / "x").mkdir(parents=True)
    (tmp_path / "crates" / "x" / "keep.txt").write_text("", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    assert _violations(tmp_path) == [], label
    assert unresolved_fragments(tmp_path) == [], label


def test_an_unmodelled_keyword_on_a_modelled_consumer_stays_embedded(
    tmp_path: Path,
) -> None:
    """The role table is bounded: an unknown keyword keeps the conservative abstention.

    ``open``'s ``file`` names the path the call reads, so it is checked. Its
    ``encoding`` does not, and is not in the table, so it stays in argument
    position -- embedded and inventoried. The table is deliberately minimal and
    is not an attempt to enumerate the standard library; an unknown role is left
    as the abstention rather than guessed at.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": ('SOURCE = open(file="crates/x", encoding="crates/y")\n'),
        },
    )
    classified = _classified_fragments(tmp_path)
    rooted = {
        token for (_, _, token), (_, is_rooted) in classified.items() if is_rooted
    }
    assert rooted == {"crates/x"}
    assert unresolved_fragments(tmp_path) == ["tools/probe.py:1: 'crates/y'"]


def test_a_method_on_an_unreadable_receiver_does_not_match_a_module_role(
    tmp_path: Path,
) -> None:
    """A dotted role keys on the whole dotted name, so a method cannot collide with it.

    ``shutil.copy``'s ``src`` is a path, but ``someobj.copy(src=...)`` is a
    different call that merely shares the attribute name. ``_callee_name``
    returns the **whole** dotted name for a plain-name receiver, so the object
    method's key is ``"someobj.copy"`` -- a different key from
    ``"shutil.copy"``, which is why the role does not match and its keyword
    stays embedded.
    """
    _write_fixture(
        tmp_path,
        {"tools/probe.py": 'SOURCE = someobj.copy(src="crates/x")\n'},
    )
    assert not any(rooted for (_, rooted) in _classified_fragments(tmp_path).values())
    assert unresolved_fragments(tmp_path) == ["tools/probe.py:1: 'crates/x'"]
    assert _violations(tmp_path) == []


def test_a_shadowed_module_name_does_not_receive_a_module_role(
    tmp_path: Path,
) -> None:
    """A role is proven against the binding it assumes, not against a spelling.

    ``shutil = Sink()`` makes ``shutil.copy(src="crates/x")`` a call to an
    unrelated object whose ``copy`` returns ``'abc'``. Matching the role on the
    callee's *name* alone rooted ``crates/x`` and reported a missing path for a
    keyword that is neither a path nor part of the returned value -- a false
    positive, and the opposite verdict from the same program with the object
    named ``someobj``. Both are asserted here, so the pair cannot drift apart.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": (
                "class Sink:\n"
                "    def copy(self, *, src):\n"
                '        return "abc"\n'
                "shutil = Sink()\n"
                'SHADOWED = shutil.copy(src="crates/x")\n'
                "someobj = Sink()\n"
                'CONTROL = someobj.copy(src="crates/x")\n'
            ),
        },
    )
    classified = _classified_fragments(tmp_path)
    assert not any(rooted for (_, rooted) in classified.values())
    assert unresolved_fragments(tmp_path) == [
        "tools/probe.py:5: 'crates/x'",
        "tools/probe.py:7: 'crates/x'",
    ]
    assert _violations(tmp_path) == []


def test_a_proven_module_binding_still_receives_its_role(tmp_path: Path) -> None:
    """The binding discipline does not cost the role its reach.

    The same call with ``import shutil`` present is a real ``shutil.copy``, so
    its ``src`` names a path the call reads and stays checked. Without the
    import the role abstains -- the ``unproven dotted role`` matrix row.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": (
                'import shutil\nSOURCE = shutil.copy(src="crates/x", dst="keep")\n'
            ),
        },
    )
    classified = _classified_fragments(tmp_path)
    assert any(rooted for (_, rooted) in classified.values())
    assert unresolved_fragments(tmp_path) == []
    violations = _violations(tmp_path)
    assert len(violations) == 1
    assert "'crates/x'" in violations[0]


# One row per binding form ``_module_bindings`` claims to collect. Each rebinds
# ``shutil`` *and* the module imports it, so the import alone would prove the
# role: the row fails if the form is not collected. Missing a form would be a
# false proof, which is why every one of them is a case rather than a sample.
_REBINDING_FORMS = (
    ("assignment", "shutil = object()"),
    ("annotated assignment", "shutil: object = object()"),
    ("augmented assignment", "shutil = None\nshutil += 1"),
    ("walrus", "if (shutil := object()):\n    pass"),
    ("function definition", "def shutil(*args, **kwargs):\n    pass"),
    ("class definition", "class shutil:\n    pass"),
    ("parameter", "def f(shutil):\n    pass"),
    ("keyword-only parameter", "def f(*, shutil):\n    pass"),
    ("loop target", "for shutil in ():\n    pass"),
    ("with target", "with open('x') as shutil:\n    pass"),
    ("except name", "try:\n    pass\nexcept Exception as shutil:\n    pass"),
    ("comprehension target", "[x for shutil in ()]"),
    ("del", "shutil = None\ndel shutil"),
    ("global declaration", "def f():\n    global shutil"),
    ("match capture", "match 0:\n    case shutil:\n        pass"),
    ("import as", "import os as shutil"),
    ("from import", "from os import path as shutil"),
)


@pytest.mark.parametrize(
    ("label", "statement"),
    _REBINDING_FORMS,
    ids=[row[0] for row in _REBINDING_FORMS],
)
def test_every_binding_form_makes_a_role_name_ambiguous(
    tmp_path: Path, label: str, statement: str
) -> None:
    """Each rebinding form stops the role, even beside a real import.

    ``import shutil`` alone proves the role, so a row that still roots the
    fragment means the form was not collected. Missing a form is a **false
    proof** -- it would let the shadowing defect back in through a shape the
    collector does not know -- so the forms are enumerated rather than sampled.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": (
                f'import shutil\n{statement}\nSOURCE = shutil.copy(src="crates/x")\n'
            ),
        },
    )
    assert not any(rooted for (_, rooted) in _classified_fragments(tmp_path).values())
    assert unresolved_fragments(tmp_path) == [
        f"tools/probe.py:{len(statement.splitlines()) + 2}: 'crates/x'"
    ]
    assert _violations(tmp_path) == []


@pytest.mark.parametrize("builtin", ["open", "str"])
def test_a_bare_builtin_role_requires_an_unbound_name(
    tmp_path: Path, builtin: str
) -> None:
    """A bare role is a builtin, so any binding of the name makes it ambiguous.

    ``open``'s ``file`` and ``str``'s ``object`` are roles of the *builtins*;
    a module that binds either name is calling something else. The control is
    the same call with no binding, which keeps its role.
    """
    keyword = "file" if builtin == "open" else "object"
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": (
                f'{builtin} = rebind\nSHADOWED = {builtin}({keyword}="crates/x")\n'
            ),
        },
    )
    assert not any(rooted for (_, rooted) in _classified_fragments(tmp_path).values())
    assert unresolved_fragments(tmp_path) == ["tools/probe.py:2: 'crates/x'"]
    assert _violations(tmp_path) == []


# A wildcard source and a control that runs the scanned probe. Both names the
# roles use are exported, so a wildcard really does replace them.
_WILDCARD_SHADOW = (
    '__all__ = ["shutil", "open"]\n'
    "class Sink:\n"
    "    def copy(self, *, src):\n"
    '        return "abc"\n'
    "    def __call__(self, **kwargs):\n"
    '        return "abc"\n'
    "shutil = Sink()\n"
    "open = Sink()\n"
)


@pytest.mark.parametrize(
    ("label", "imports", "expression"),
    [
        (
            "dotted role",
            "import shutil\nfrom shadow import *",
            'RESULT = shutil.copy(src="crates/x")',
        ),
        (
            "bare role",
            "from shadow import *",
            'RESULT = open(file="crates/x")',
        ),
    ],
    ids=["dotted role", "bare role"],
)
def test_a_wildcard_import_makes_every_role_ambiguous(
    tmp_path: Path, label: str, imports: str, expression: str
) -> None:
    """A wildcard binds names the collector cannot see, so it proves nothing.

    ``from shadow import *`` adds no name the collector can check, so filing it
    as an ordinary bound identifier left every name it might have replaced
    looking proven: ``import shutil`` followed by the wildcard kept
    ``shutil.copy`` proven and classified ``crates/x`` rooted, though the call
    went to a sink. The bare ``open`` role was affected the same way.

    The runtime control runs the scanned probe against a wildcard source whose
    ``__all__`` exports both names, so the calls really do go to sinks rather
    than to a path consumer -- the classification is not merely conservative,
    it is the one the program requires.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": f"{imports}\n{expression}\n",
            "shadow.py": _WILDCARD_SHADOW,
        },
    )
    assert not any(rooted for (_, rooted) in _classified_fragments(tmp_path).values())
    assert unresolved_fragments(tmp_path) == [
        f"tools/probe.py:{len(imports.splitlines()) + 1}: 'crates/x'"
    ]
    assert _violations(tmp_path) == []

    executed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path[:0] = ['tools']; import probe; print(probe.RESULT)",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert executed.stdout.strip() == "abc", label


@pytest.mark.parametrize(
    ("imports", "expression"),
    [
        ("import shutil\nexec('shutil = Sink()')", 'shutil.copy(src="crates/x")'),
        ("exec('open = Sink()')", 'open(file="crates/x")'),
    ],
    ids=["dotted role", "bare role"],
)
def test_a_dynamic_exec_makes_every_role_ambiguous(
    tmp_path: Path, imports: str, expression: str
) -> None:
    """``exec`` binds names from a string the collector cannot read.

    It is the same class as a wildcard: a binding the pass cannot see. The
    string here really does rebind the name, so the role must abstain rather
    than assume the binding it wants. What stays outside the model -- a name
    bound by mutating ``globals()`` by key, by ``setattr`` on the module, or by
    a C extension -- is disclosed in ``_module_bindings`` rather than guessed
    at, because it needs a running interpreter this pass does not have.
    """
    _write_fixture(
        tmp_path,
        {"tools/probe.py": f"{imports}\nRESULT = {expression}\n"},
    )
    assert not any(rooted for (_, rooted) in _classified_fragments(tmp_path).values())
    assert unresolved_fragments(tmp_path) == [
        f"tools/probe.py:{len(imports.splitlines()) + 1}: 'crates/x'"
    ]
    assert _violations(tmp_path) == []


def test_the_module_loads_without_being_registered_in_sys_modules() -> None:
    """The module imports through a loader that does not register it.

    A ``@dataclass`` under ``from __future__ import annotations`` resolves its
    string field annotations through ``sys.modules[cls.__module__]``, so the
    module raises ``AttributeError: 'NoneType' object has no attribute
    '__dict__'`` for any loader that does not insert it into ``sys.modules``.
    pytest does insert it, so the whole suite stayed green while an ad-hoc probe
    -- which is exactly what a reviewer writes -- could not load the file at
    all. ``NamedTuple`` does not resolve annotations at class creation, so it
    loads either way. This test is the pin: restoring the dataclasses fails it.
    """
    spec = importlib.util.spec_from_file_location(
        "_unregistered_probe", Path(__file__).resolve()
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.name not in sys.modules
    spec.loader.exec_module(module)
    assert module._Bindings().proves("open") is True
    assert module._Scope(frozenset(), module._Bindings()).bindings.opaque is False


@pytest.mark.parametrize(
    ("source", "name", "proven"),
    [
        ("import shutil", "shutil.copy", True),
        ("import shutil.path", "shutil.copy", True),
        ("import shutil as shutil", "shutil.copy", True),
        ("import shutil\nshutil = object()", "shutil.copy", False),
        ("", "shutil.copy", False),
        ("import os as shutil", "shutil.copy", False),
        ("", "open", True),
        ("", "str", True),
        ("open = rebind", "open", False),
        ("import open", "open", False),
        ("open = rebind", "str", True),
        ("", "someobj.copy", False),
        ("", None, False),
        ("from shadow import *", "shutil.copy", False),
        ("import shutil\nfrom shadow import *", "shutil.copy", False),
        ("from shadow import *", "open", False),
        ("from shadow import *", "str", False),
        ("exec('shutil = Sink()')", "shutil.copy", False),
        ("import shutil\nexec('shutil = Sink()')", "shutil.copy", False),
        ("exec('open = Sink()')", "open", False),
        ("from shadow import *\nimport shutil", "shutil.copy", False),
    ],
    ids=[
        "imported",
        "imported submodule",
        "imported with alias",
        "imported then rebound",
        "not imported",
        "imported under another name",
        "bare builtin",
        "bare builtin str",
        "builtin rebound",
        "builtin imported",
        "unrelated name rebound",
        "unreadable receiver",
        "no name",
        "wildcard",
        "imported then wildcard",
        "wildcard bare builtin",
        "wildcard bare builtin str",
        "exec",
        "imported then exec",
        "exec bare builtin",
        "wildcard then imported",
    ],
)
def test_the_binding_proof_is_per_name(
    source: str, name: str | None, proven: bool
) -> None:
    """``_Bindings.proves`` is pinned directly, one binding shape per row.

    A dotted role needs its receiver imported and nothing else; a bare role is a
    builtin, so it needs the name bound by nothing at all. Asserting the helper
    is what pins the split itself -- the behavioural tests above can only show
    the cases they exercise.
    """
    tree = ast.parse(source)
    assert _module_bindings(tree).proves(name) is proven


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("open(file='x')", "open"),
        ("shutil.copy(src='x', dst='y')", "shutil.copy"),
        ("someobj.copy(src='x')", "someobj.copy"),
        ("(a / b).read_text()", None),
        ("getattr(mod, 'copy')(src='x')", None),
        ("os.path.join('a', 'b')", None),
    ],
    ids=[
        "plain name",
        "name-receiver attribute",
        "object method",
        "expression receiver",
        "call receiver",
        "dotted receiver",
    ],
)
def test_the_callee_name_is_read_only_from_a_readable_receiver(
    expression: str, expected: str | None
) -> None:
    """``_callee_name`` yields a dotted name only where the receiver is a plain name.

    The role tables key on the **whole** dotted name, so ``someobj.copy`` is a
    different key from ``shutil.copy`` and the object method cannot match the
    module role. Asserting the helper directly is what pins that: a helper that
    fell back to the bare attribute name would return ``'copy'`` for
    ``someobj.copy(...)``, and the behavioural test above cannot see that on its
    own because the table's key is dotted either way. ``os.path.join`` is a path
    join the scanner models elsewhere, so it needs no name here.
    """
    call = ast.parse(expression, mode="eval").body
    assert isinstance(call, ast.Call)
    assert _callee_name(call) == expected


@pytest.mark.parametrize("builtin", ["repr", "format"])
def test_a_transforming_builtin_does_not_abstain_on_a_consumed_receiver(
    tmp_path: Path, builtin: str
) -> None:
    """An output transformation does not reach the path its argument's reader consumes.

    ``repr``/``format`` abstain on their argument because they rewrite the value
    they return. That abstention describes the *returned* value, not the path a
    reader inside the argument consumes, so it must not suppress the receiver's
    check: ``"fixtures/" + repr(Path("crates/x").read_text())`` reads
    ``crates/x`` at runtime, and deleting the target raised
    ``FileNotFoundError`` while the scan reported **zero** violations. ``str``
    does not abstain, which is why the same shape with ``str`` was already
    reported -- the reader's check was there, only suppressed.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": (
                'SOURCE = "fixtures/" + '
                f'{builtin}(pathlib.Path("crates/missing-r14/y").read_text())\n'
            ),
        },
    )
    violations = _violations(tmp_path)
    assert len(violations) == 1, builtin
    assert "'crates/missing-r14/y'" in violations[0], builtin


def test_a_transforming_builtin_does_not_abstain_on_a_consumer_argument(
    tmp_path: Path,
) -> None:
    """The same output abstention does not reach a consumer's input argument either.

    ``"fixtures/" + repr(os.stat(Path("crates/x")).st_size)`` builds
    ``"fixtures/<size>"``; ``crates/x`` is an *input* to ``os.stat``, not part
    of the text ``repr`` rewrites, so the abstention ``repr`` introduces must
    not suppress it. This is the argument half of the consumption boundary --
    clearing only the receiver's state left this shape abstaining.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": (
                'SOURCE = "fixtures/" + repr(os.stat(pathlib.Path('
                '"crates/missing-r14/y")).st_size)\n'
            ),
        },
    )
    violations = _violations(tmp_path)
    assert len(violations) == 1
    assert "'crates/missing-r14/y'" in violations[0]


def test_a_transformation_on_the_consumed_path_still_abstains(tmp_path: Path) -> None:
    """Clearing the *output* abstention at consumption keeps the *input* one.

    The consumption boundary clears what describes the value the call returns.
    A transformation genuinely applied to the consumed path is not that: a path
    transformer or property on the reader's receiver abstains on its own, so
    ``repr(Path("crates/x").with_name("y").read_text())`` must still inventory
    ``crates/x`` rather than root it.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": (
                'SOURCE = "fixtures/" + repr(pathlib.Path("crates/missing-r14/y")'
                '.with_name("kept").read_text())\n'
            ),
        },
    )
    assert _violations(tmp_path) == []
    assert unresolved_fragments(tmp_path) == [
        "tools/probe.py:1: 'crates/missing-r14/y'"
    ]


def test_a_keyword_only_constructor_still_abstains(tmp_path: Path) -> None:
    """A constructor with no positional argument is still a constructor.

    Dispatching on ``kind == "path" and node.args`` sent
    ``Path(foo=Path("crates/x"))`` through generic-call keyword handling, where
    the nested constructor reset the composition prefix and was rooted -- so
    ``"fixtures/" + str(Path(foo=Path("crates/x")))`` reported a missing path for
    one that exists, while the same keyword operand *without* the outer
    composition was correctly unresolved. Both are asserted, because the
    independent form passed all along and would hide a fix that only handled the
    composed one.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": (
                'COMPOSED = "fixtures/" + str(pathlib.Path(foo=pathlib.Path("crates/x")))\n'
                'INDEPENDENT = pathlib.Path("", foo=pathlib.Path("crates/x"))\n'
            ),
        },
    )
    classified = _classified_fragments(tmp_path)
    assert not any(rooted for (_, rooted) in classified.values())
    assert unresolved_fragments(tmp_path) == [
        "tools/probe.py:1: 'crates/x'",
        "tools/probe.py:2: 'crates/x'",
    ]
    assert _violations(tmp_path) == []


@pytest.mark.parametrize(
    ("label", "expression"),
    (
        ("right concatenation", 'pathlib.Path("crates/x", foo="crates/y") + ""'),
        ("left concatenation", '"" + pathlib.Path("crates/x", foo="crates/y")'),
    ),
    ids=["right concatenation", "left concatenation"],
)
def test_a_folded_constructor_keeps_its_keywords(
    tmp_path: Path, label: str, expression: str
) -> None:
    """An enclosing concatenation must not fold away a constructor's keyword.

    ``_known_text`` folds a path constructor from its positional arguments only,
    so an enclosing literal concatenation read the fold as one contribution and
    never traversed the keywords: ``Path("crates/x", foo="crates/y") + ""`` kept
    ``crates/y`` out of the inventory entirely, where the unfurled form
    inventoried it as unresolved. Refusing the fold leaves the constructor to
    contextual traversal, which does visit the keywords.

    Extraction **and** classification are asserted: the keyword must be
    inventoried, and it must be unresolved rather than asserted rooted.
    """
    _write_fixture(
        tmp_path,
        {"tools/probe.py": f"SOURCE = {expression}\n"},
    )
    classified = _classified_fragments(tmp_path)
    extracted = {fragment for (_, _, fragment) in classified}
    assert extracted == {"crates/x", "crates/y"}, label
    rooted = {
        fragment for (_, _, fragment), (_, is_rooted) in classified.items() if is_rooted
    }
    assert rooted == {"crates/x"}, label
    assert unresolved_fragments(tmp_path) == ["tools/probe.py:1: 'crates/y'"], label


def test_a_nested_constructor_component_inherits_the_composition(
    tmp_path: Path,
) -> None:
    """A component after the first is a composition operand, nested constructor included.

    ``Path("fixtures", Path("crates/x"))`` builds ``fixtures/crates/x``, so the
    inner argument must not be read from an empty prefix. Traversing later
    components with ``composed=False`` reset it and rooted the fragment -- with
    the real target present at ``fixtures/crates/x`` and repository-root
    ``crates/x`` absent, that is a missing-path violation for a path that
    exists, and the fragment leaves the unresolved inventory with it.

    The unnested form on the next line is the control: it abstained all along,
    so the two must agree.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": (
                'NESTED = pathlib.Path("fixtures", pathlib.Path("crates/x"))\n'
                'FLAT = pathlib.Path("fixtures", "crates/x")\n'
            ),
            "fixtures/crates/x/keep.txt": "",
        },
    )
    classified = _classified_fragments(tmp_path)
    assert not any(rooted for (_, rooted) in classified.values())
    assert unresolved_fragments(tmp_path) == [
        "tools/probe.py:1: 'crates/x'",
        "tools/probe.py:2: 'crates/x'",
    ]
    assert _violations(tmp_path) == []


# Every shape whose keyword the join and constructor branches dropped, because
# they scanned ``node.args`` and never visited ``node.keywords``. The token must
# be **extracted** in each: a value that vanishes from the inventory is a lost
# check, not an abstention, which is the distinction the contract draws.
# ``rooted`` is the classification the shape must have -- the module join's
# ``a=`` is the one keyword whose role is modelled.
_JOIN_KEYWORD_SHAPES = (
    ("module join a=", 'os.path.join(a="crates/x")', "crates/x", True),
    (
        "module join unmodelled keyword",
        'os.path.join("fixtures", b="crates/x")',
        "crates/x",
        False,
    ),
    (
        "receiver joinpath keyword",
        'pathlib.Path("fixtures").joinpath(a="crates/x")',
        "crates/x",
        False,
    ),
    (
        "unreadable receiver joinpath keyword",
        'pathlib.Path("fixtures/x").with_name("kept").joinpath(b="crates/x")',
        "crates/x",
        False,
    ),
    ("string join keyword", '"".join(iterable=["crates/x"])', "crates/x", False),
    ("string join other keyword", '"x".join(sep="crates/x")', "crates/x", False),
    (
        "constructor keyword",
        'pathlib.Path("crates/y", foo="crates/x")',
        "crates/x",
        False,
    ),
)


@pytest.mark.parametrize(
    ("label", "expression", "token", "rooted"),
    _JOIN_KEYWORD_SHAPES,
    ids=[row[0] for row in _JOIN_KEYWORD_SHAPES],
)
def test_a_join_or_constructor_keyword_is_never_dropped(
    tmp_path: Path, label: str, expression: str, token: str, rooted: bool
) -> None:
    """A keyword value is inventoried even where its role is not modelled.

    Scanning only ``node.args`` made ``os.path.join(a="crates/x")`` return
    ``[]`` from ``iter_crate_literals()`` while runtime returns ``crates/x`` --
    the check disappeared rather than abstaining. The module join's first
    parameter is ``a`` (``posixpath.join(a, *p)``), so that one keyword is
    modelled and stays checked; every other keyword is inventoried as
    unresolved. Both halves are asserted, because "extracted" alone would pass
    for a scanner that rooted everything.
    """
    _write_fixture(
        tmp_path,
        {"tools/probe.py": f"SOURCE = {expression}\n"},
    )
    classified = _classified_fragments(tmp_path)
    extracted = {fragment for (_, _, fragment) in classified}
    assert token in extracted, label
    rooted_tokens = {
        fragment for (_, _, fragment), (_, is_rooted) in classified.items() if is_rooted
    }
    assert (token in rooted_tokens) is rooted, label


def test_a_composition_inside_a_keyword_does_not_root_its_constructor(
    tmp_path: Path,
) -> None:
    """A keyword's argument position does not reach through a composition that starts inside it.

    ``foo(default=f'fixtures/{Path("crates/x")}')`` builds
    ``"fixtures/crates/x"``, so the fragment is embedded. The keyword's
    argument-position state leaked into the f-string's parts, resetting the
    constructor's prefix to empty and falsely rooting the fragment -- and with
    only the real target present, the fragment then named a nonexistent
    repository-root path and vanished from the unresolved inventory.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": (
                "SOURCE = foo(default=f'fixtures/{pathlib.Path("
                '"crates/missing-r14/y")}\')\n'
            ),
        },
    )
    assert _violations(tmp_path) == []
    assert unresolved_fragments(tmp_path) == [
        "tools/probe.py:1: 'crates/missing-r14/y'"
    ]


def test_a_format_map_receiver_is_read_normally(tmp_path: Path) -> None:
    """``.format_map``'s receiver begins the result; its arguments abstain.

    The blanket "``.format_map`` abstains" claim was too broad: it is the
    *substituted arguments* that abstain, not the receiver text.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": (
                'SOURCE = "crates/missing-r14/{base}".format_map({"base": "y"})\n'
            ),
        },
    )
    violations = _violations(tmp_path)
    assert len(violations) == 1
    assert "'crates/missing-r14'" in violations[0]


def test_a_truncated_glob_is_not_checked_as_an_ordinary_path(tmp_path: Path) -> None:
    """A glob the grammar cannot read must not become a path that matches.

    ``crates/kept/leaf?.rs`` truncates at ``?`` to ``crates/kept/leaf``, which
    exists -- so a glob matching nothing would silently pass as a path matching
    something. It is inventoried instead of checked.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": 'SOURCE = "crates/kept/leaf?.rs"\n',
            "crates/kept/leaf": "",
        },
    )
    assert _violations(tmp_path) == []
    assert unresolved_fragments(tmp_path) == ["tools/probe.py:1: 'crates/kept/leaf'"]


def test_the_real_tree_has_no_unresolved_path_fragments() -> None:
    """New embedded paths are findings, not silently ignored URL fragments.

    The native vLLM provenance URLs have no embedded repository path tokens.
    A code string whose own text mentions a repository path is still checked;
    ``test_a_missing_code_string_reference_is_reported`` proves deletion fails.
    """
    assert unresolved_fragments(REPO_ROOT) == []


def test_a_missing_code_string_reference_is_reported(tmp_path: Path) -> None:
    """A single literal that refers to a repository path is checked.

    ``"See crates/x for the rule"`` is one literal whose text mentions a path;
    the words before the mention are prose, not a path prefix. Reading such a
    mention as embedded was a real coverage loss -- deleting the target changed
    nothing -- and the same rationale already applied to docstrings.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": 'SOURCE = "See crates/missing-r14/x for the rule"\n',
        },
    )
    violations = _violations(tmp_path)
    assert len(violations) == 1
    assert "'crates/missing-r14/x'" in violations[0]


def test_a_keyword_argument_is_read_from_its_call(tmp_path: Path) -> None:
    """A keyword value is not an expression root of its own.

    ``ast.keyword`` is not an ``ast.expr``, so a walker that collects
    "expressions whose parent is not an expression" reaches a keyword's value
    directly and reads it from an empty prefix -- which made every keyword
    argument rooted. The value must be read from its call, where a keyword's
    position says nothing about preceding text.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": 'SOURCE = foo(path="crates/missing-r14/x.json")\n',
        },
    )
    assert _violations(tmp_path) == []
    assert unresolved_fragments(tmp_path) == [
        "tools/probe.py:1: 'crates/missing-r14/x.json'"
    ]


def test_a_keyword_path_constructor_is_a_configured_path(tmp_path: Path) -> None:
    """``add_argument(default=Path("crates/x"))`` names a directory, so it is checked.

    This is the shape at ``tools/operator_ui_proxy.py:332``. A repair that
    resets the constructor's prefix for *every* enclosing state -- rather than
    only for a value composition -- moves this real site into the unresolved
    inventory, which is how the narrow repair for the sibling defect was caught.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": (
                "SOURCE = parser.add_argument("
                '"--ui-dir", type=pathlib.Path, default=pathlib.Path('
                '"crates/missing-r14/y"))\n'
            ),
        },
    )
    violations = _violations(tmp_path)
    assert len(violations) == 1
    assert "'crates/missing-r14/y'" in violations[0]


def test_a_format_receiver_is_read_from_its_own_text(tmp_path: Path) -> None:
    """``"crates/x/{}".format(name)`` begins with the receiver's text.

    ``{`` is a format field, not a glob character. Treating it as one truncated
    the receiver's fragment at the brace and made every ``.format`` receiver
    embedded -- a false clean, not an abstention.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/probe.py": (
                'name = "leaf"\nSOURCE = "crates/missing-r14/{}".format(name)\n'
            ),
        },
    )
    violations = _violations(tmp_path)
    assert len(violations) == 1
    assert "'crates/missing-r14'" in violations[0]


def test_a_composed_chain_prefix_is_not_reported_separately(tmp_path: Path) -> None:
    """Only the whole chain is a path; its prefixes are not."""
    _write_fixture(
        tmp_path,
        {
            "tools/checker.py": 'SOURCE = ROOT / "crates" / "kept" / "src" / "lib.rs"\n',
            "crates/kept/src/lib.rs": "",
        },
    )
    assert _violations(tmp_path) == []


def test_a_glob_that_matches_nothing_is_reported(tmp_path: Path) -> None:
    """A glob literal that stopped matching is a silent no-op; it must fail."""
    _write_fixture(
        tmp_path,
        {
            "tools/checker.py": 'PATTERNS = ("crates/*/src/**/*.rs",)\n',
            "crates/still-here/Cargo.toml": "",
        },
    )
    violations = _violations(tmp_path)
    assert len(violations) == 1
    assert (
        "glob literal 'crates/*/src/**/*.rs' matches no tracked path" in violations[0]
    )


def test_a_glob_matching_an_untracked_file_is_reported(tmp_path: Path) -> None:
    """Only tracked paths count, so generated output cannot satisfy a glob."""
    _write_fixture(
        tmp_path,
        {
            "tools/checker.py": 'PATTERNS = ("crates/*/src/**/*.rs",)\n',
            "crates/kept/src/lib.rs": "",
        },
    )
    (tmp_path / "crates/generated/src").mkdir(parents=True)
    (tmp_path / "crates/generated/src/lib.rs").write_text("", encoding="utf-8")
    assert _violations(tmp_path) == []


def test_an_allowlisted_absent_path_that_appears_is_reported(tmp_path: Path) -> None:
    """An allowlist entry that comes back to life must fail."""
    _write_fixture(
        tmp_path,
        {
            "tools/checker.py": 'SOURCE = Path("crates/absent/src/lib.rs")\n',
            "crates/absent/src/lib.rs": "",
        },
    )
    absent = {"crates/absent/src/lib.rs": "must not exist"}
    assert (
        path_literal_violations(tmp_path, absent=absent, deferred={}, examples={}) == []
    )
    assert absent_allowlist_violations(tmp_path, absent=absent, deferred={}) == [
        "'crates/absent/src/lib.rs' is allowlisted as absent but exists in the tree"
    ]


def test_a_deferred_defect_allowlists_an_absent_path(tmp_path: Path) -> None:
    """The deferral must be what silences the path, tested while it is absent.

    Creating the path first and asserting no violations would pass even if
    deferral were broken, because an existing path passes anyway. So the absent
    case is tested both ways: without the entry it is a violation, with it it is
    not.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/checker.py": 'SOURCE = Path("crates/dead/src/lib.rs")\n',
        },
    )
    deferred = {
        "crates/dead/src/lib.rs": {
            "reason": "a stale configured path",
            "owner": "tools/checker.py",
            "completion": "retire the checker that names it",
        }
    }
    assert path_literal_violations(tmp_path, absent={}, deferred={}, examples={}) != []
    assert (
        path_literal_violations(tmp_path, absent={}, deferred=deferred, examples={})
        == []
    )


def test_a_deferred_defect_that_appears_is_reported(tmp_path: Path) -> None:
    """A deferred defect's path coming back to life must fail too."""
    _write_fixture(
        tmp_path,
        {
            "tools/checker.py": 'SOURCE = Path("crates/dead/src/lib.rs")\n',
            "crates/dead/src/lib.rs": "",
        },
    )
    deferred = {
        "crates/dead/src/lib.rs": {
            "reason": "a stale configured path",
            "owner": "tools/checker.py",
            "completion": "retire the checker that names it",
        }
    }
    assert (
        path_literal_violations(tmp_path, absent={}, deferred=deferred, examples={})
        == []
    )
    assert absent_allowlist_violations(tmp_path, absent={}, deferred=deferred) == [
        "'crates/dead/src/lib.rs' is allowlisted as absent but exists in the tree"
    ]


def test_a_placeholder_is_a_template_not_a_path(tmp_path: Path) -> None:
    """A ``<...>`` token is skipped structurally, with no allowlist entry.

    Tools write placeholders freely -- ``crates/<topic>/
    [<sub-topic>/]<crate>/``, ``crates/<x>`` -- and a list would have to grow
    with every one. A placeholder is not a path any tool resolves.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/checker.py": (
                '"""The rule is crates/<name>/Cargo.toml and crates/<topic>/<x>."""\n'
            ),
        },
    )
    assert path_literal_violations(tmp_path, absent={}, deferred={}, examples={}) == []


def test_a_docstring_example_used_in_code_is_reported(tmp_path: Path) -> None:
    """An allowlisted example must stay prose; in code it is a real path."""
    _write_fixture(
        tmp_path,
        {
            "tools/checker.py": 'SOURCE = "crates/a/b/Cargo.toml"\n',
        },
    )
    examples = {"crates/a/b/Cargo.toml": "ancestor-rule illustration"}
    violations = path_literal_violations(
        tmp_path, absent={}, deferred={}, examples=examples
    )
    assert len(violations) == 1
    assert "allowlisted as a docstring example but is used in code" in violations[0]


def test_a_docstring_example_in_prose_is_clean(tmp_path: Path) -> None:
    """The same token inside a docstring is an illustration, not a path."""
    _write_fixture(
        tmp_path,
        {
            "tools/checker.py": '"""See crates/a/b/Cargo.toml for the rule."""\n',
        },
    )
    examples = {"crates/a/b/Cargo.toml": "ancestor-rule illustration"}
    assert (
        path_literal_violations(tmp_path, absent={}, deferred={}, examples=examples)
        == []
    )


def test_code_on_a_docstring_line_is_not_a_docstring_example(tmp_path: Path) -> None:
    """Docstring membership is the AST node, not the lines it occupies.

    ``\"\"\"example\"\"\"; SOURCE = "crates/a/b/Cargo.toml"`` puts executable code
    on the docstring's start line. A line-keyed test calls that code a docstring
    and the allowlist then hides a configured path.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/checker.py": '"""module docs"""; SOURCE = "crates/a/b/Cargo.toml"\n',
        },
    )
    examples = {"crates/a/b/Cargo.toml": "ancestor-rule illustration"}
    violations = path_literal_violations(
        tmp_path, absent={}, deferred={}, examples=examples
    )
    assert len(violations) == 1
    assert "allowlisted as a docstring example but is used in code" in violations[0]


def test_a_docstring_and_a_code_use_on_one_line_is_code(tmp_path: Path) -> None:
    """One code use on the line makes the token a configured path."""
    _write_fixture(
        tmp_path,
        {
            "tools/checker.py": (
                '"""crates/a/b/Cargo.toml""" ; SOURCE = "crates/a/b/Cargo.toml"\n'
            ),
        },
    )
    examples = {"crates/a/b/Cargo.toml": "ancestor-rule illustration"}
    violations = path_literal_violations(
        tmp_path, absent={}, deferred={}, examples=examples
    )
    assert len(violations) == 1
    assert "allowlisted as a docstring example but is used in code" in violations[0]


def test_a_docstring_literal_does_not_hide_a_composed_code_path(
    tmp_path: Path,
) -> None:
    """A composed occurrence must force ``in_docstring=False``.

    The docstring and the composed chain share the ``(line, token)`` key. If the
    two classifications are combined by dictionary overwrite, the docstring's
    ``True`` wins and the guard accepts a configured path that does not exist.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/checker.py": (
                '"""crates/a/b/Cargo.toml"""; '
                'SOURCE = Path("crates") / "a" / "b" / "Cargo.toml"\n'
            ),
        },
    )
    examples = {"crates/a/b/Cargo.toml": "ancestor-rule illustration"}
    violations = path_literal_violations(
        tmp_path, absent={}, deferred={}, examples=examples
    )
    assert len(violations) == 1
    assert "allowlisted as a docstring example but is used in code" in violations[0]


def test_a_docstring_literal_does_not_hide_a_composed_ro_root_chain(
    tmp_path: Path,
) -> None:
    """The same collision through the ``ROOT / "crates" / ...`` spelling."""
    _write_fixture(
        tmp_path,
        {
            "tools/checker.py": (
                '"""crates/a/b/Cargo.toml"""; '
                'SOURCE = ROOT / "crates" / "a" / "b" / "Cargo.toml"\n'
            ),
        },
    )
    examples = {"crates/a/b/Cargo.toml": "ancestor-rule illustration"}
    violations = path_literal_violations(
        tmp_path, absent={}, deferred={}, examples=examples
    )
    assert len(violations) == 1
    assert "allowlisted as a docstring example but is used in code" in violations[0]


def test_a_composed_code_path_without_a_docstring_collision_is_code(
    tmp_path: Path,
) -> None:
    """The plain composed case, so the control is not only about the collision."""
    _write_fixture(
        tmp_path,
        {
            "tools/checker.py": (
                'SOURCE = Path("crates") / "a" / "b" / "Cargo.toml"\n'
            ),
        },
    )
    examples = {"crates/a/b/Cargo.toml": "ancestor-rule illustration"}
    violations = path_literal_violations(
        tmp_path, absent={}, deferred={}, examples=examples
    )
    assert len(violations) == 1
    assert "allowlisted as a docstring example but is used in code" in violations[0]


def test_an_absolute_component_resets_the_chain(tmp_path: Path) -> None:
    """pathlib discards the left side at an absolute component.

    ``Path("crates") / "a" / "/tmp" / "b.rs"`` is ``/tmp/b.rs``. A textual join
    reports ``crates/a//tmp/b.rs``, a path the expression never builds.
    """
    _write_fixture(
        tmp_path,
        {
            "tools/checker.py": ('SOURCE = Path("crates") / "a" / "/tmp" / "b.rs"\n'),
        },
    )
    assert _violations(tmp_path) == []


def test_an_absolute_component_after_a_crates_run_is_not_reported(
    tmp_path: Path,
) -> None:
    """The reset applies mid-chain too, not only at the first component."""
    _write_fixture(
        tmp_path,
        {
            "tools/checker.py": ('SOURCE = ROOT / "crates" / "a" / "/abs" / "b.rs"\n'),
        },
    )
    assert _violations(tmp_path) == []
