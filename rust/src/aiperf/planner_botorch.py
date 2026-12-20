# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BoTorch acquisition callbacks for the private native planner helper.

This module deliberately depends only on the optional Optuna/BoTorch stack.
It does not import AIPerf authoring, execution, artifact, or orchestration code.
"""

from __future__ import annotations

import math
from typing import Any


class MissingConstraintDataError(ValueError):
    """A constrained acquisition refused: finite constraint observations are missing.

    Raised by the constrained candidate builders when the reported data cannot
    support a constrained fit. The planner shim translates this into a
    fixed-shape protocol diagnostic that carries no reported values or keys.
    """


def resolve_candidates_func(
    acquisition: str | None,
    objective_count: int,
    reference_point: list[float | None] | None = None,
) -> Any:
    """Resolve one validated public acquisition name to its real callback."""
    if acquisition is None:
        if (
            objective_count > 1
            and reference_point is not None
            and any(threshold is not None for threshold in reference_point)
        ):
            return _build_qlognehvi_candidates_func(objective_count, reference_point)
        return None
    if acquisition == "qlognehvi":
        return _build_qlognehvi_candidates_func(objective_count, reference_point)
    if (
        acquisition == "qehvi"
        and reference_point is not None
        and any(threshold is not None for threshold in reference_point)
    ):
        return _build_qehvi_candidates_func(objective_count, reference_point)
    if (
        acquisition == "qnehvi"
        and reference_point is not None
        and any(threshold is not None for threshold in reference_point)
    ):
        return _build_qnehvi_candidates_func(objective_count, reference_point)
    try:
        from optuna_integration.botorch import (
            logei_candidates_func,
            qehvi_candidates_func,
            qnehvi_candidates_func,
            qnei_candidates_func,
        )
    except ImportError as error:
        raise ImportError(
            "--optuna-acquisition requires the optional `botorch` extra"
        ) from error
    if acquisition in {"logei", "qlogei"}:
        return logei_candidates_func
    if acquisition == "qnei":
        return qnei_candidates_func
    if acquisition == "qlognei":
        return _build_qlognei_candidates_func()
    if acquisition == "qehvi":
        return qehvi_candidates_func
    if acquisition == "qnehvi":
        return qnehvi_candidates_func
    raise ValueError(f"unknown acquisition {acquisition!r}")


def _make_dsp_kernel(d: int, batch_shape: Any = None) -> Any:
    import torch
    from gpytorch.constraints import GreaterThan
    from gpytorch.kernels import MaternKernel, ScaleKernel
    from gpytorch.priors import GammaPrior, LogNormalPrior

    if d < 1:
        raise ValueError(f"d must be >= 1; got {d}")
    loc = torch.tensor(math.sqrt(2.0) + 0.5 * math.log(d), dtype=torch.float64)
    scale = torch.tensor(math.sqrt(3.0), dtype=torch.float64)
    lengthscale_prior = LogNormalPrior(loc=loc, scale=scale)
    return ScaleKernel(
        MaternKernel(
            nu=2.5,
            ard_num_dims=d,
            lengthscale_prior=lengthscale_prior,
            # Match BoTorch's dimension-scaled prior: optimize directly in a
            # bounded domain so Softplus cannot underflow to an invalid zero.
            lengthscale_constraint=GreaterThan(
                2.5e-2, transform=None, initial_value=lengthscale_prior.mode
            ),
            batch_shape=batch_shape,
        ),
        outputscale_prior=GammaPrior(2.0, 0.15),
        batch_shape=batch_shape,
    )


def _finite_constraint_rows(
    train_x: Any, train_obj: Any, train_con: Any
) -> tuple[Any, Any, Any]:
    """Drop rows lacking finite constraint observations before a joint fit.

    The shim's Optuna adapter reports an unmeasured SLA value as the oracle's
    finite ``1e6`` violation, so rows normally reach this filter finite and are
    kept. It stays as a defensive boundary: a multi-output ``SingleTaskGP``
    needs rectangular finite observations, so a row with any non-finite
    constraint value (from a caller other than the shim adapter) leaves the fit
    — and the noisy-improvement baseline — entirely. The hypervolume path fits
    objectives-only GPs and never filters constraint rows, so this row-level
    filtering is specific to the joint qLogNEI fit.
    """
    import torch

    finite_rows = torch.isfinite(train_con).all(dim=-1)
    if not bool(finite_rows.any()):
        raise MissingConstraintDataError(
            "qLogNEI has no rows with finite constraint observations; "
            "refusing unconstrained acquisition"
        )
    return train_x[finite_rows], train_obj[finite_rows], train_con[finite_rows]


def _constraint_kwargs(train_obj: Any, train_con: Any) -> tuple[Any, dict[str, Any]]:
    import torch
    from botorch.acquisition.objective import GenericMCObjective

    train_y = torch.cat([train_obj, train_con], dim=-1)
    count = train_con.size(1)
    return train_y, {
        "objective": GenericMCObjective(lambda values, X: values[..., 0]),
        "constraints": [
            (lambda values, index=index: values[..., -count + index])
            for index in range(count)
        ],
    }


def _build_qlognei_candidates_func() -> Any:
    import torch
    from botorch.acquisition.logei import qLogNoisyExpectedImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Standardize
    from botorch.optim import optimize_acqf
    from botorch.sampling import SobolQMCNormalSampler
    from botorch.utils.transforms import normalize, unnormalize
    from gpytorch.mlls import ExactMarginalLogLikelihood

    def candidates(*args: Any) -> Any:
        train_x, train_obj, train_con, bounds, pending_x = args
        if train_obj.size(-1) != 1:
            raise ValueError("qLogNEI requires exactly one objective")
        if train_con is None:
            train_y, additional = train_obj, {}
        else:
            train_x, train_obj, train_con = _finite_constraint_rows(
                train_x, train_obj, train_con
            )
            train_y, additional = _constraint_kwargs(train_obj, train_con)
        train_x_n = normalize(train_x, bounds=bounds)
        pending_x_n = (
            normalize(pending_x, bounds=bounds) if pending_x is not None else None
        )
        _, batch_shape = SingleTaskGP.get_batch_dimensions(
            train_X=train_x_n, train_Y=train_y
        )
        model = SingleTaskGP(
            train_x_n,
            train_y,
            covar_module=_make_dsp_kernel(train_x_n.size(-1), batch_shape),
            outcome_transform=Standardize(m=train_y.size(-1)),
        )
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        acquisition = qLogNoisyExpectedImprovement(
            model=model,
            X_baseline=train_x_n,
            sampler=SobolQMCNormalSampler(sample_shape=torch.Size([256])),
            X_pending=pending_x_n,
            **additional,
        )
        standard_bounds = torch.zeros_like(bounds)
        standard_bounds[1] = 1
        candidate, _ = optimize_acqf(
            acq_function=acquisition,
            bounds=standard_bounds,
            q=1,
            num_restarts=10,
            raw_samples=512,
            options={"batch_limit": 5, "maxiter": 200},
            sequential=True,
        )
        return unnormalize(candidate.detach(), bounds=bounds)

    return candidates


def _qlognehvi_model_outputs(
    train_obj: Any, train_con: Any, objective_count: int
) -> tuple[list[Any], dict[str, Any]]:
    """Order objective targets and build the oracle's constraint callables.

    The hypervolume path fits one GP per objective only, matching the oracle's
    ``build_qnehvi_candidates_func``: constraint observations never enter a
    model. ``train_con`` is read only for its width, and the acquisition-level
    constraint callables index the trailing objective outputs of the
    objectives-only posterior.
    """
    targets = [train_obj[..., index : index + 1] for index in range(objective_count)]
    additional: dict[str, Any] = {}
    if train_con is not None:
        constraint_count = train_con.size(-1)
        additional["constraints"] = [
            (lambda values, index=index: values[..., -constraint_count + index])
            for index in range(constraint_count)
        ]
    return targets, additional


def _build_qlognehvi_candidates_func(
    objective_count: int,
    reference_point: list[float | None] | None = None,
) -> Any:
    return _build_hypervolume_candidates_func(
        "qlognehvi", objective_count, reference_point
    )


def _build_qehvi_candidates_func(
    objective_count: int,
    reference_point: list[float | None] | None = None,
) -> Any:
    return _build_hypervolume_candidates_func("qehvi", objective_count, reference_point)


def _build_qnehvi_candidates_func(
    objective_count: int,
    reference_point: list[float | None] | None = None,
) -> Any:
    return _build_hypervolume_candidates_func(
        "qnehvi", objective_count, reference_point
    )


def _build_hypervolume_candidates_func(
    mode: str,
    objective_count: int,
    reference_point: list[float | None] | None = None,
) -> Any:
    import torch
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import ModelListGP, SingleTaskGP
    from botorch.models.transforms import Standardize
    from botorch.optim import optimize_acqf
    from botorch.sampling import SobolQMCNormalSampler
    from botorch.utils.transforms import normalize, unnormalize
    from gpytorch.mlls import SumMarginalLogLikelihood

    if mode == "qehvi":
        from botorch.acquisition.multi_objective.monte_carlo import (
            qExpectedHypervolumeImprovement,
        )
        from botorch.utils.multi_objective.box_decompositions.non_dominated import (
            NondominatedPartitioning,
        )
    elif mode == "qnehvi":
        from botorch.acquisition.multi_objective.monte_carlo import (
            qNoisyExpectedHypervolumeImprovement,
        )
    elif mode == "qlognehvi":
        from botorch.acquisition.multi_objective.logei import (
            qLogNoisyExpectedHypervolumeImprovement,
        )
    else:  # pragma: no cover - private callers are closed above
        raise ValueError(f"unsupported hypervolume acquisition {mode!r}")

    display_name = mode.upper()
    if objective_count < 2:
        raise ValueError(f"{display_name} requires multiple objectives")
    if reference_point is not None and len(reference_point) != objective_count:
        raise ValueError(f"{display_name} reference point must match objective count")

    def candidates(*args: Any) -> Any:
        train_x, train_obj, train_con, bounds, pending_x = args
        if train_obj.size(-1) != objective_count:
            raise ValueError(
                f"{display_name} objective count changed after initialization"
            )
        train_x_n = normalize(train_x, bounds=bounds)
        pending_x_n = (
            normalize(pending_x, bounds=bounds) if pending_x is not None else None
        )
        model_targets, additional = _qlognehvi_model_outputs(
            train_obj, train_con, objective_count
        )
        models = [
            SingleTaskGP(
                train_x_n,
                target,
                covar_module=_make_dsp_kernel(train_x_n.size(-1)),
                outcome_transform=Standardize(m=1),
            )
            for target in model_targets
        ]
        model = ModelListGP(*models)
        fit_gpytorch_mll(SumMarginalLogLikelihood(model.likelihood, model))
        # Optuna's BoTorch adapter has already transformed every objective into
        # maximize orientation. A slightly-worse-than-worst observed point is
        # therefore a stable, data-derived reference point.
        worst = train_obj.amin(dim=0)
        reference = worst - 0.05 * worst.abs().clamp_min(1.0e-12)
        if reference_point is not None:
            reference = reference.clone()
            for index, threshold in enumerate(reference_point):
                if threshold is not None:
                    reference[index] = threshold
        common = {
            "model": model,
            "ref_point": reference.tolist(),
            "sampler": SobolQMCNormalSampler(sample_shape=torch.Size([128])),
            "X_pending": pending_x_n,
            **additional,
        }
        if mode == "qehvi":
            acquisition = qExpectedHypervolumeImprovement(
                partitioning=NondominatedPartitioning(ref_point=reference, Y=train_obj),
                **common,
            )
        elif mode == "qnehvi":
            acquisition = qNoisyExpectedHypervolumeImprovement(
                X_baseline=train_x_n, prune_baseline=True, **common
            )
        else:
            acquisition = qLogNoisyExpectedHypervolumeImprovement(
                X_baseline=train_x_n, prune_baseline=True, **common
            )
        standard_bounds = torch.zeros_like(bounds)
        standard_bounds[1] = 1
        candidate, _ = optimize_acqf(
            acq_function=acquisition,
            bounds=standard_bounds,
            q=1,
            num_restarts=10,
            raw_samples=512,
            options={"batch_limit": 5, "maxiter": 200},
            sequential=True,
        )
        return unnormalize(candidate.detach(), bounds=bounds)

    return candidates
