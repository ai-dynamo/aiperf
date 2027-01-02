# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the Hvarfner DSP kernel factory."""

from __future__ import annotations

import math

import pytest
from pytest import param

torch = pytest.importorskip("torch")
gpytorch = pytest.importorskip("gpytorch")
# Module-level skips leave no tests collected (exit 5) when this file alone
# is selected; broader suites may still succeed with this module skipped.
botorch = pytest.importorskip("botorch")

from botorch.acquisition.logei import qLogNoisyExpectedImprovement  # noqa: E402
from botorch.fit import fit_gpytorch_mll  # noqa: E402
from botorch.models import SingleTaskGP  # noqa: E402
from botorch.models.transforms import Standardize  # noqa: E402
from botorch.optim.utils import get_parameters_and_bounds  # noqa: E402
from gpytorch.mlls import ExactMarginalLogLikelihood  # noqa: E402

from aiperf.planner_botorch import (  # noqa: E402
    _build_qlognehvi_candidates_func,
    _build_qlognei_candidates_func,
    _make_dsp_kernel,
)


def test_dsp_kernel_uses_matern_5_2_with_ard():
    kernel = _make_dsp_kernel(d=4)
    assert isinstance(kernel, gpytorch.kernels.ScaleKernel)
    base = kernel.base_kernel
    assert isinstance(base, gpytorch.kernels.MaternKernel)
    assert base.nu == 2.5
    assert base.ard_num_dims == 4


def test_dsp_kernel_lengthscale_prior_shifts_with_sqrt_d():
    """Hvarfner 2024: prior is LogNormal(loc=√2 + 0.5*log(D), scale=√3)."""
    d = 9
    kernel = _make_dsp_kernel(d=d)
    prior = kernel.base_kernel.lengthscale_prior
    assert isinstance(prior, gpytorch.priors.LogNormalPrior)
    expected_loc = math.sqrt(2.0) + 0.5 * math.log(d)
    expected_scale = math.sqrt(3.0)
    assert math.isclose(prior.loc.item(), expected_loc, rel_tol=1e-9)
    assert math.isclose(prior.scale.item(), expected_scale, rel_tol=1e-9)


class TestDspKernelBatchShape:
    """DSP kernel parameters must match the multi-output GP's batch shape."""

    def test_batch_shape_is_applied_to_both_kernels(self) -> None:
        kernel = _make_dsp_kernel(d=3, batch_shape=torch.Size([2]))
        assert kernel.batch_shape == torch.Size([2])
        assert kernel.base_kernel.batch_shape == torch.Size([2])
        assert kernel.base_kernel.lengthscale.shape[0] == 2

    def test_omitting_batch_shape_stays_unbatched(self) -> None:
        kernel = _make_dsp_kernel(d=3)
        assert kernel.batch_shape == torch.Size([])

    @pytest.mark.parametrize("n_outputs", [1, 2, 3])
    def test_gp_fit_succeeds_for_each_output_count(self, n_outputs: int) -> None:
        """One objective column plus zero or more SLA-filter columns."""
        torch.manual_seed(0)
        train_x = torch.rand(6, 1, dtype=torch.float64)
        train_y = torch.rand(6, n_outputs, dtype=torch.float64)

        model = SingleTaskGP(
            train_x,
            train_y,
            covar_module=_make_dsp_kernel(
                d=1,
                batch_shape=torch.Size([n_outputs]) if n_outputs > 1 else None,
            ),
            outcome_transform=Standardize(m=n_outputs),
        )
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))


class TestDspKernelLengthscaleBounds:
    @pytest.mark.parametrize(
        "d, batch_shape",
        [
            param(1, torch.Size([]), id="one-dimension-unbatched"),
            param(4, torch.Size([2]), id="four-dimensions-batched"),
        ],
    )  # fmt: skip
    def test_lengthscale_initializes_at_prior_mode(
        self, d: int, batch_shape: torch.Size
    ) -> None:
        base = _make_dsp_kernel(d=d, batch_shape=batch_shape).double().base_kernel

        torch.testing.assert_close(
            base.lengthscale,
            base.lengthscale_prior.mode.expand_as(base.lengthscale),
        )

    @pytest.mark.parametrize(
        "dtype, batch_shape",
        [
            param(torch.float32, torch.Size([]), id="float32-unbatched"),
            param(torch.float64, torch.Size([2]), id="float64-batched"),
        ],
    )  # fmt: skip
    def test_prior_is_finite_at_optimizer_lower_bound(
        self, dtype: torch.dtype, batch_shape: torch.Size
    ) -> None:
        base = _make_dsp_kernel(d=2, batch_shape=batch_shape).to(dtype).base_kernel
        _, bounds = get_parameters_and_bounds(base)
        lower_bound, _ = bounds["raw_lengthscale"]
        assert lower_bound == pytest.approx(2.5e-2)
        assert not base.raw_lengthscale_constraint.enforced
        torch.testing.assert_close(base.lengthscale, base.raw_lengthscale)

        # Positive()/Softplus exposes -inf to SciPy, where the transformed
        # lengthscale becomes zero and falls outside LogNormalPrior support.
        with torch.no_grad():
            base.raw_lengthscale.fill_(lower_bound)
        log_prob = base.lengthscale_prior.log_prob(base.lengthscale)
        log_prob.sum().backward()

        assert math.isfinite(lower_bound) and lower_bound > 0
        assert torch.isfinite(log_prob).all()
        assert torch.isfinite(base.raw_lengthscale.grad).all()

    @pytest.mark.parametrize(
        "n_outputs",
        [
            param(1, id="single-output"),
            param(2, id="two-outputs"),
        ],
    )  # fmt: skip
    def test_gp_fit_projects_out_of_bounds_lengthscale(self, n_outputs: int) -> None:
        torch.manual_seed(0)
        train_x = torch.rand(8, 2, dtype=torch.float64)
        train_y = torch.cat(
            [
                torch.sin((i + 1) * train_x[:, :1] * 3) + train_x[:, 1:]
                for i in range(n_outputs)
            ],
            dim=-1,
        )
        model = SingleTaskGP(
            train_x,
            train_y,
            covar_module=_make_dsp_kernel(
                d=2,
                batch_shape=torch.Size([n_outputs]) if n_outputs > 1 else None,
            ),
            outcome_transform=Standardize(m=n_outputs),
        )
        base = model.covar_module.base_kernel
        # Verify SciPy projects this out-of-bounds value before prior evaluation.
        with torch.no_grad():
            base.raw_lengthscale.fill_(-1000.0)

        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll, max_attempts=1)

        assert not mll.training
        assert (base.lengthscale >= base.raw_lengthscale_constraint.lower_bound).all()
        assert torch.isfinite(base.lengthscale_prior.log_prob(base.lengthscale)).all()
        posterior = model.posterior(train_x)
        assert torch.isfinite(posterior.mean).all()
        assert torch.isfinite(posterior.variance).all()


@pytest.mark.slow
@pytest.mark.parametrize(
    "n_sla_filters",
    [param(0, id="no-sla"), param(1, id="one-sla"), param(2, id="two-slas")],
)  # fmt: skip
def test_qlognei_candidates_func_supports_repeated_fits(n_sla_filters: int) -> None:
    torch.manual_seed(0)
    func = _build_qlognei_candidates_func()
    train_x = torch.linspace(0, 1, 6, dtype=torch.float64).unsqueeze(-1)
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.float64)

    for _ in range(3):
        train_obj = torch.sin(2 * math.pi * train_x)
        train_con = (
            torch.cat([train_x - 0.65, 0.1 - train_x], dim=-1)[:, :n_sla_filters]
            if n_sla_filters
            else None
        )
        candidates = func(train_x, train_obj, train_con, bounds, None)

        assert candidates.shape == (1, 1)
        assert torch.isfinite(candidates).all()
        assert ((candidates >= bounds[0]) & (candidates <= bounds[1])).all()
        train_x = torch.cat([train_x, candidates], dim=0)


@pytest.mark.slow
def test_qlognei_candidates_func_drops_missing_sla_rows(monkeypatch) -> None:
    """A non-finite SLA value must not reach the qLogNEI fit.

    This is the defensive boundary: the shim reports an unmeasured SLA value
    as the finite unmeasurable-SLA violation (1e6), but a non-finite row from any other caller must still be dropped; an unfiltered row makes
    the constrained ``SingleTaskGP`` raise ``InputDataError`` when it
    validates its training observations.
    """
    torch.manual_seed(0)
    captured = []
    captured_baselines = []
    real_fit = fit_gpytorch_mll
    real_acqf = qLogNoisyExpectedImprovement

    def capture_fit(mll, **kwargs):
        captured.append(mll.model)
        return real_fit(mll, **kwargs)

    def capture_acqf(*args, **kwargs):
        captured_baselines.append(kwargs["X_baseline"].clone())
        return real_acqf(*args, **kwargs)

    monkeypatch.setattr(botorch.fit, "fit_gpytorch_mll", capture_fit)
    monkeypatch.setattr(
        botorch.acquisition.logei, "qLogNoisyExpectedImprovement", capture_acqf
    )
    func = _build_qlognei_candidates_func()
    train_x = torch.linspace(0, 1, 6, dtype=torch.float64).unsqueeze(-1)
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    train_obj = torch.sin(2 * math.pi * train_x)
    train_con = train_x - 0.65
    train_con[2, 0] = float("inf")  # unmeasured SLA value on one trial

    candidates = func(train_x, train_obj, train_con, bounds, None)

    assert len(captured) == 1
    fitted = captured[0]
    # Batched multi-output model: train_inputs is (n_outputs, n_rows, d).
    assert fitted.train_inputs[0].shape[-2] == 5  # the sentinel row left the fit
    assert (fitted.train_inputs[0] != train_x[2, 0]).all()  # row 2 specifically
    assert torch.isfinite(fitted.train_targets).all()
    # The noisy-improvement baseline is the same filtered inputs, normalized
    # (identity under these [[0], [1]] bounds, so the rows are bit-exact).
    assert len(captured_baselines) == 1
    torch.testing.assert_close(
        captured_baselines[0], torch.cat([train_x[:2], train_x[3:]])
    )
    assert candidates.shape == (1, 1)
    assert torch.isfinite(candidates).all()
    assert ((candidates >= bounds[0]) & (candidates <= bounds[1])).all()


def test_qlognei_candidates_func_rejects_all_missing_sla_rows() -> None:
    """An entirely unmeasured constraint fails closed, not unconstrained."""
    func = _build_qlognei_candidates_func()
    train_x = torch.linspace(0, 1, 6, dtype=torch.float64).unsqueeze(-1)
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    train_obj = torch.sin(2 * math.pi * train_x)
    train_con = torch.full_like(train_x, float("inf"))

    with pytest.raises(ValueError, match="no rows with finite constraint"):
        func(train_x, train_obj, train_con, bounds, None)


@pytest.mark.slow
def test_qlognehvi_candidates_func_rejects_more_constraints_than_objectives() -> None:
    """More SLA constraints than objectives index out of range.

    The Python AIPerf construction reads each constraint value from a trailing
    objective output (``values[..., -constraint_count + index]``). With three
    constraints on a two-objective posterior the first callable evaluates
    ``values[..., -3]`` and raises, so the acquisition cannot be built. This
    pins the Python AIPerf-matched failure instead of leaving it unrecorded.
    """
    torch.manual_seed(0)
    func = _build_qlognehvi_candidates_func(2, [-2.0, -2.0])
    train_x = torch.linspace(0, 1, 6, dtype=torch.float64).unsqueeze(-1)
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    train_obj = torch.cat(
        [torch.sin(2 * math.pi * train_x), torch.cos(2 * math.pi * train_x)],
        dim=-1,
    )
    train_con = torch.cat([train_x - 0.65, 0.25 - train_x, train_x - 0.25], dim=-1)

    with pytest.raises(IndexError, match="index -3 is out of bounds"):
        func(train_x, train_obj, train_con, bounds, None)


@pytest.mark.slow
def test_qlognehvi_candidates_func_repeated_fits_with_constraint(monkeypatch) -> None:
    torch.manual_seed(0)
    captured = []
    real_fit = fit_gpytorch_mll

    def capture_fit(mll, **kwargs):
        result = real_fit(mll, **kwargs)
        if isinstance(mll.model, botorch.models.ModelListGP):
            # Objectives-only modelling: one GP per objective, never per
            # constraint (Python AIPerf's constrained-hypervolume construction).
            assert len(mll.model.models) == 2
            captured.append(mll.model)
        return result

    monkeypatch.setattr(botorch.fit, "fit_gpytorch_mll", capture_fit)
    func = _build_qlognehvi_candidates_func(2, [-2.0, -2.0])
    train_x = torch.linspace(0, 1, 6, dtype=torch.float64).unsqueeze(-1)
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.float64)

    for round_index in range(3):
        train_obj = torch.cat(
            [torch.sin(2 * math.pi * train_x), torch.cos(2 * math.pi * train_x)],
            dim=-1,
        )
        train_con = train_x - 0.65
        candidates = func(train_x, train_obj, train_con, bounds, None)

        assert len(captured) == round_index + 1
        for model in captured[-1].models:
            base = model.covar_module.base_kernel
            assert base.raw_lengthscale_constraint.lower_bound.item() == pytest.approx(
                2.5e-2
            )
            assert not base.raw_lengthscale_constraint.enforced
            torch.testing.assert_close(base.lengthscale, base.raw_lengthscale)
            assert (
                base.lengthscale >= base.raw_lengthscale_constraint.lower_bound
            ).all()
            assert torch.isfinite(
                base.lengthscale_prior.log_prob(base.lengthscale)
            ).all()
        assert candidates.shape == (1, 1)
        assert torch.isfinite(candidates).all()
        assert ((candidates >= bounds[0]) & (candidates <= bounds[1])).all()
        train_x = torch.cat([train_x, candidates], dim=0)
