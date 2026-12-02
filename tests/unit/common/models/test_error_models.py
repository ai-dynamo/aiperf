# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for ErrorDetails cause chain building."""

from tempfile import TemporaryFile

import pytest

from aiperf.common.exceptions import TokenizerError
from aiperf.common.models.error_models import ErrorDetails


@pytest.mark.parametrize("explicit_cause", [False, True])
def test_tokenizer_error_snapshot_preserves_structured_diagnostics(
    explicit_cause: bool,
) -> None:
    try:
        try:
            raise OSError("repository unavailable")
        except OSError as cause:
            if explicit_cause:
                raise TokenizerError("load failed") from cause
            raise TokenizerError("load failed")  # noqa: B904
    except TokenizerError as error:
        snapshot = ErrorDetails.from_exception(error)
    cached = TokenizerError("load failed", error_details=snapshot)

    restored = ErrorDetails.from_exception(cached)

    assert restored.model_dump() == snapshot.model_dump()
    assert restored is not snapshot
    assert restored.cause_chain is not snapshot.cause_chain
    assert restored.cause_chain == ["TokenizerError", "OSError"]
    assert restored.cause == (
        "OSError('repository unavailable')" if explicit_cause else None
    )
    assert cached.__cause__ is None
    assert cached.__context__ is None


def test_tokenizer_error_snapshot_isolates_copies_and_applies_current_details() -> None:
    snapshot = ErrorDetails(
        type="TokenizerError",
        message="TokenizerError('load failed')",
        cause="OSError('repository unavailable')",
        cause_chain=["TokenizerError", "OSError"],
    )
    cached = TokenizerError("load failed", error_details=snapshot)

    first = ErrorDetails.from_exception(cached, operation="first", omitted=None)
    first.cause_chain.append("mutated")
    second = ErrorDetails.from_exception(cached, operation="second")

    assert first.details == {"operation": "first"}
    assert second.details == {"operation": "second"}
    assert second.cause_chain == snapshot.cause_chain == ["TokenizerError", "OSError"]
    assert snapshot.details is None
    assert ErrorDetails.from_exception(cached).details is None


@pytest.mark.parametrize("with_current_details", [False, True])
def test_tokenizer_error_snapshot_discards_uncopyable_stale_details(
    with_current_details: bool,
) -> None:
    with TemporaryFile() as handle:
        snapshot = ErrorDetails(
            type="TokenizerError",
            message="TokenizerError('load failed')",
            cause_chain=["TokenizerError", "OSError"],
            details={"handle": handle},
        )
        cached = TokenizerError("load failed", error_details=snapshot)
        kwargs = (
            {"operation": "current", "omitted": None} if with_current_details else {}
        )

        restored = ErrorDetails.from_exception(cached, **kwargs)

        assert restored.details == (
            {"operation": "current"} if with_current_details else None
        )
        assert restored.cause_chain == snapshot.cause_chain
        assert restored.cause_chain is not snapshot.cause_chain
        restored.cause_chain.append("mutated")
        assert snapshot.cause_chain == ["TokenizerError", "OSError"]
        assert snapshot.details["handle"] is handle
        assert not handle.closed


def test_non_tokenizer_error_does_not_use_snapshot_attribute() -> None:
    error = ValueError("ordinary error")
    error.error_details = ErrorDetails(type="OtherError", message="ignored")

    details = ErrorDetails.from_exception(error, operation="ordinary")

    assert details.type == "ValueError"
    assert details.message == "ValueError('ordinary error')"
    assert details.cause_chain == ["ValueError"]
    assert details.details == {"operation": "ordinary"}


def test_tokenizer_error_snapshot_restores_only_diagnostic_fields() -> None:
    snapshot = ErrorDetails(
        code=503,
        type="TokenizerError",
        message="load failed",
        cause="OSError('unavailable')",
        cause_chain=["TokenizerError", "OSError"],
        local_context=object(),
    )

    restored = ErrorDetails.from_exception(
        TokenizerError("load failed", error_details=snapshot), operation="current"
    )

    assert restored.model_dump() == {
        "code": 503,
        "type": "TokenizerError",
        "message": "load failed",
        "cause": "OSError('unavailable')",
        "cause_chain": ["TokenizerError", "OSError"],
        "details": {"operation": "current"},
    }
    assert restored.model_dump_json()


def test_tokenizer_error_snapshot_preserves_error_details_subclass() -> None:
    class DerivedErrorDetails(ErrorDetails):
        pass

    snapshot = ErrorDetails.from_exception(TokenizerError("load failed"))
    error = TokenizerError("load failed", error_details=snapshot)

    assert isinstance(DerivedErrorDetails.from_exception(error), DerivedErrorDetails)


class TestBuildCauseChain:
    """Tests for ErrorDetails._build_cause_chain."""

    def test_explicit_cause_chain(self):
        """Explicit chaining via 'raise X from Y' produces correct chain."""
        try:
            try:
                raise ValueError("root")
            except ValueError as e:
                raise RuntimeError("wrapper") from e
        except RuntimeError as e:
            chain = ErrorDetails._build_cause_chain(e)

        assert chain == ["RuntimeError", "ValueError"]

    def test_implicit_context_chain(self):
        """Implicit chaining (raise inside except) follows __context__."""
        try:
            try:
                raise ValueError("root")
            except ValueError:
                raise RuntimeError("wrapper")  # noqa: B904
        except RuntimeError as e:
            chain = ErrorDetails._build_cause_chain(e)

        assert chain == ["RuntimeError", "ValueError"]

    def test_mixed_cause_and_context(self):
        """Chain with both __cause__ and __context__ links."""
        try:
            try:
                try:
                    raise KeyError("deep root")
                except KeyError:
                    raise ValueError("middle")  # noqa: B904 — implicit context
            except ValueError as e:
                raise RuntimeError("top") from e  # explicit cause
        except RuntimeError as e:
            chain = ErrorDetails._build_cause_chain(e)

        assert chain == ["RuntimeError", "ValueError", "KeyError"]

    def test_suppressed_context_stops_chain(self):
        """'raise X from None' suppresses context and stops chain."""
        try:
            try:
                raise ValueError("root")
            except ValueError:
                raise RuntimeError("wrapper") from None
        except RuntimeError as e:
            chain = ErrorDetails._build_cause_chain(e)

        assert chain == ["RuntimeError"]

    def test_single_exception(self):
        """Single exception with no chaining."""
        try:
            raise ValueError("only")
        except ValueError as e:
            chain = ErrorDetails._build_cause_chain(e)

        assert chain == ["ValueError"]

    def test_none_returns_none(self):
        """None input returns None (edge case)."""
        assert ErrorDetails._build_cause_chain(None) is None

    def test_tokenizer_error_scenario(self):
        """Simulates transformers wrapping a HF Hub error without 'from'.

        This is the exact scenario that was failing: transformers raises OSError
        inside an except block (implicit __context__), then our code wraps it
        in TokenizerError with explicit 'from'.
        """

        class GatedRepoError(Exception):
            pass

        class TokenizerError(Exception):
            pass

        try:
            try:
                try:
                    raise GatedRepoError("gated")
                except GatedRepoError:
                    raise OSError("Can't load tokenizer")  # noqa: B904
            except OSError as e:
                raise TokenizerError("Failed") from e
        except TokenizerError as e:
            chain = ErrorDetails._build_cause_chain(e)

        assert chain == ["TokenizerError", "OSError", "GatedRepoError"]

    @pytest.mark.parametrize(
        ("chain_builder", "expected"),
        [
            pytest.param(
                lambda: (_ for _ in ()).throw(ValueError("solo")),
                ["ValueError"],
                id="no_chain",
            ),
        ],
    )
    def test_parametrized_chains(self, chain_builder, expected):
        """Parametrized chain tests."""
        try:
            chain_builder()
        except Exception as e:
            chain = ErrorDetails._build_cause_chain(e)
        assert chain == expected
