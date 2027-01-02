# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the centralized NaN/inf discipline module."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import BaseModel, ValidationError
from pytest import param

from aiperf.common.finite import (
    FiniteFloat,
    is_finite_value,
    scrub_non_finite,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        param(0.0, True, id="zero_float"),
        param(1.5, True, id="positive_float"),
        param(-3.7, True, id="negative_float"),
        param(0, True, id="zero_int"),
        param(42, True, id="positive_int"),
        param(float("nan"), False, id="python_nan"),
        param(float("inf"), False, id="python_pos_inf"),
        param(float("-inf"), False, id="python_neg_inf"),
        param(None, False, id="none"),
        param(True, False, id="bool_true_rejected"),
        param(False, False, id="bool_false_rejected"),
        param("abc", False, id="string_non_numeric"),
        param("1.5", True, id="string_numeric_coerces"),
        param([1.0, 2.0], False, id="list"),
        param({"a": 1.0}, False, id="dict"),
        param(np.float32(np.nan), False, id="numpy_float32_nan"),
        param(np.float64(np.inf), False, id="numpy_float64_inf"),
        param(np.float64(-np.inf), False, id="numpy_float64_neg_inf"),
        param(np.float64(1.5), True, id="numpy_float64_finite"),
        param(np.int64(0), True, id="numpy_int64_zero"),
        param(np.int64(-100), True, id="numpy_int64_negative"),
        # numpy.bool_ does not subclass Python bool, so it misses the
        # isinstance(x, bool) rejection and would count as the value 1.0.
        param(np.bool_(True), False, id="numpy_bool_true_rejected"),
        param(np.bool_(False), False, id="numpy_bool_false_rejected"),
    ],
)
def test_is_finite_value(value: object, expected: bool) -> None:
    """is_finite_value must recognize finite Python and numpy scalars."""
    assert is_finite_value(value) is expected


class _M(BaseModel):
    """Tiny fixture model for FiniteFloat validation tests."""

    val: FiniteFloat
    opt: FiniteFloat | None = None


@pytest.mark.parametrize(
    "good_value",
    [
        param(0.0, id="zero"),
        param(1.0, id="positive"),
        param(-2.5, id="negative"),
        param(1e-300, id="tiny_positive"),
    ],
)
def test_FiniteFloat_pydantic_field_accepts_finite(good_value: float) -> None:
    """FiniteFloat must accept finite values without raising."""
    m = _M(val=good_value)
    assert m.val == good_value


@pytest.mark.parametrize(
    "bad_value",
    [
        param(float("nan"), id="nan"),
        param(float("inf"), id="pos_inf"),
        param(float("-inf"), id="neg_inf"),
    ],
)
def test_FiniteFloat_pydantic_field_rejects_non_finite(bad_value: float) -> None:
    """FiniteFloat must reject NaN/inf with a value-bearing error message."""
    with pytest.raises(ValidationError) as excinfo:
        _M(val=bad_value)
    msg = str(excinfo.value)
    assert "must be finite" in msg
    # message must include the rejected value so debug isn't a guessing game
    assert repr(bad_value) in msg or str(bad_value) in msg


def test_FiniteFloat_optional_none_passes_through() -> None:
    """`FiniteFloat | None` must accept None (validator only runs on values)."""
    m = _M(val=1.0, opt=None)
    assert m.opt is None


def test_FiniteFloat_optional_rejects_nan() -> None:
    """`FiniteFloat | None` still rejects NaN when value is provided."""
    with pytest.raises(ValidationError):
        _M(val=1.0, opt=float("nan"))


def test_scrub_non_finite_dict_list_nested() -> None:
    """Non-finite values in nested dict/list/tuple slots become None; structure preserved."""
    payload = {
        "metrics": {
            "ttft": {"mean": float("nan"), "std": 0.5, "min": float("-inf")},
            "rps": {"mean": 100.0, "max": float("inf")},
        },
        "history": [
            {"obj": float("nan"), "feasible": True},
            {"obj": 1.5, "feasible": False},
        ],
        "tuple_section": (1.0, float("inf"), "leave-me"),
        "string_field": "ok",
    }
    out = scrub_non_finite(payload)
    assert out["metrics"]["ttft"]["mean"] is None
    assert out["metrics"]["ttft"]["std"] == 0.5
    assert out["metrics"]["ttft"]["min"] is None
    assert out["metrics"]["rps"]["mean"] == 100.0
    assert out["metrics"]["rps"]["max"] is None
    assert out["history"][0]["obj"] is None
    assert out["history"][0]["feasible"] is True
    assert out["history"][1]["obj"] == 1.5
    # tuple stays tuple
    assert isinstance(out["tuple_section"], tuple)
    assert out["tuple_section"] == (1.0, None, "leave-me")
    assert out["string_field"] == "ok"


def test_scrub_non_finite_numpy_scalars() -> None:
    """numpy.float32(nan) and numpy.float64(inf) must be coerced to None."""
    payload = {
        "f32_nan": np.float32(np.nan),
        "f64_inf": np.float64(np.inf),
        "f64_finite": np.float64(3.14),
        "i64": np.int64(7),
    }
    out = scrub_non_finite(payload)
    assert out["f32_nan"] is None
    assert out["f64_inf"] is None
    # finite numpy float coerced through the same path -> python float, finite
    assert out["f64_finite"] == pytest.approx(3.14)
    assert type(out["f64_finite"]) is float
    # int passes through unchanged
    assert out["i64"] == np.int64(7)
    assert type(out["i64"]) is int


def test_scrub_non_finite_preserves_numpy_integer_as_int() -> None:
    """numpy integers must stay integers, not widen to float.

    ``numpy.int64`` neither subclasses ``int`` nor matches the ``float``
    branch, so a bare ``float()`` coercion would write ``7.0`` to disk for a
    value that is conceptually ``7``.
    """
    out = scrub_non_finite({"i64": np.int64(7), "i32": np.int32(-3), "u8": np.uint8(3)})
    assert type(out["i64"]) is int
    assert out["i64"] == 7
    assert type(out["i32"]) is int
    assert out["i32"] == -3
    assert type(out["u8"]) is int
    assert out["u8"] == 3


def test_scrub_non_finite_preserves_numpy_bool_as_bool() -> None:
    """numpy booleans must stay booleans.

    The function documents "Booleans are passed through unchanged", but
    ``numpy.bool_`` does not subclass Python ``bool``, so it must be handled
    explicitly rather than coerced to ``1.0``.
    """
    out = scrub_non_finite({"t": np.bool_(True), "f": np.bool_(False)})
    assert out["t"] is True
    assert out["f"] is False


def test_scrub_non_finite_numpy_int_and_bool_json_shape() -> None:
    """On disk a numpy int must render as 7 and a numpy bool as true."""
    import orjson

    raw = orjson.dumps(
        scrub_non_finite({"count": np.int64(7), "feasible": np.bool_(True)})
    ).decode()

    assert raw == '{"count":7,"feasible":true}'


def test_scrub_non_finite_coerces_numpy_float64_to_native_float() -> None:
    """numpy.float64 needs its own cast; every other numpy scalar takes .item().

    numpy.float64 is the only numpy scalar type that subclasses Python
    ``float``, so it matches the ``isinstance(obj, float)`` branch and would
    otherwise be returned as-is rather than normalized like the rest.
    """
    out = scrub_non_finite({"v": np.float64(3.14)})
    assert type(out["v"]) is float


def test_scrub_non_finite_output_is_orjson_serializable_for_numpy_float64() -> None:
    """scrub_non_finite is the pre-orjson guard, so its output must always dump.

    orjson rejects numpy.float64 with "Type is not JSON serializable", which
    aborts the exporter that called it (nvbugs 6683575).
    """
    import orjson

    out = scrub_non_finite(
        {"scalar": np.float64(3.14), "nested": [{"deep": np.float64(1.0)}]}
    )
    parsed = orjson.loads(orjson.dumps(out))

    assert parsed["scalar"] == pytest.approx(3.14)
    assert parsed["nested"][0]["deep"] == pytest.approx(1.0)


def test_scrub_non_finite_does_not_recurse_into_str_bytes() -> None:
    """A literal 'nan' string is not a numeric NaN and must survive untouched."""
    payload = {
        "label": "nan",
        "raw": b"inf",
        "bytearr": bytearray(b"x"),
    }
    out = scrub_non_finite(payload)
    assert out["label"] == "nan"
    assert out["raw"] == b"inf"
    assert out["bytearr"] == bytearray(b"x")


def test_scrub_non_finite_preserves_bools() -> None:
    """Booleans are not metric values; they pass through unchanged."""
    out = scrub_non_finite({"flag": True, "other": False})
    assert out["flag"] is True
    assert out["other"] is False


def test_scrub_non_finite_orjson_roundtrip_distinguishes_null_and_nan() -> None:
    """End-to-end: scrub + orjson must produce real null for NaN, drop the NaN string entirely."""
    import orjson

    payload = {"observed": float("nan"), "expected": None, "good": 1.0}
    raw = orjson.dumps(scrub_non_finite(payload)).decode()
    parsed = orjson.loads(raw)
    assert parsed["observed"] is None
    assert parsed["expected"] is None
    assert parsed["good"] == 1.0
