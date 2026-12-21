# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Annotated, Self

from pydantic import Field, model_validator

from aiperf.common.finite import FiniteFloat
from aiperf.common.models.base_models import AIPerfBaseModel

# Counts (accepted-draft counts j, per-step values, step tallies) are never
# negative. A field-level ge bound cannot apply to a dict/list container, so the
# non-negativity is enforced on the element type instead.
NonNegativeInt = Annotated[int, Field(ge=0)]


class SpecDecodeAcceptanceRecord(AIPerfBaseModel):
    """Engine-neutral per-request speculative-decoding acceptance record.

    One record per request, produced by an engine-specific
    ``SpecDecodeAdapterProtocol`` (e.g. the vLLM adapter) from a raw response
    payload and consumed only by the metrics layer, which never learns which
    engine produced it. Kept tree-agnostic (an aggregate histogram, not
    per-draft-position data that would encode a tree's parent/child structure)
    and adaptive-safe (no fixed ``k`` assumption) so it survives variable-length
    drafting such as DSpark-style adaptive verification.

    The optional ``per_step_*`` arrays are ordered one-entry-per-verify-step
    sequences -- a temporal axis, still tree-agnostic. They are populated only
    when the source engine reports per-step data and stay ``None`` otherwise, so
    downstream metrics must treat them as best-effort.

    ``num_spec_steps``, ``mean_acceptance_length``, and ``acceptance_histogram``
    are all set, or all ``None`` for an aggregate-only engine that reports draft
    totals but no step count.
    """

    engine: str = Field(
        description="Identifier of the serving engine that produced the stats "
        "(e.g. 'vllm'). Set by the adapter so provenance is explicit while the "
        "rest of the record stays engine-neutral.",
    )
    mean_acceptance_length: FiniteFloat | None = Field(
        default=None,
        description="Mean tokens emitted per verification step including the "
        "always-accepted bonus token: 1 + num_accepted_draft_tokens / "
        "num_spec_steps. Ranges from 1.0 (nothing accepted) to num_spec_tokens "
        "+ 1. The '(j + 1)' acceptance length. None when the engine reports no "
        "per-step data (aggregate-only engines such as llama.cpp).",
    )
    draft_acceptance_rate: FiniteFloat = Field(
        description="Fraction of proposed draft tokens that were accepted: "
        "num_accepted_draft_tokens / num_draft_tokens. Draft-only; excludes the "
        "bonus token.",
    )
    acceptance_histogram: dict[NonNegativeInt, NonNegativeInt] | None = Field(
        default=None,
        description="Sparse map from accepted draft count j to the number of "
        "verification steps that accepted exactly j draft tokens. Engine "
        "adapters populate it (e.g. vLLM inflates its dense on-the-wire "
        "list[int], dropping zero-count buckets); keys are integers and "
        "zero-count buckets are omitted. Excludes the bonus token. None when "
        "the engine reports no per-step data.",
    )
    num_accepted_draft_tokens: int = Field(
        ge=0,
        description="Total accepted draft tokens for the request, excluding "
        "bonus tokens.",
    )
    num_draft_tokens: int = Field(
        ge=0,
        description="Total proposed draft tokens for the request counted toward "
        "acceptance; the denominator of draft_acceptance_rate.",
    )
    num_verified_draft_tokens: int | None = Field(
        default=None,
        ge=0,
        description="Draft tokens verified by the target model, excluding bonus "
        "tokens. None when the engine does not report this count.",
    )
    num_spec_steps: int | None = Field(
        default=None,
        ge=0,
        description="Number of verification steps for the request. Equals the "
        "sum of the histogram counts when a histogram is present. None when the "
        "engine reports no per-step data (aggregate-only engines such as "
        "llama.cpp).",
    )
    num_spec_tokens: int | None = Field(
        default=None,
        ge=0,
        description="Maximum draft length per step (k) when the engine has a "
        "fixed per-step bound. None when the engine reports no fixed bound "
        "(e.g. fully variable-length drafting) or does not expose it.",
    )
    completion_tokens: int | None = Field(
        default=None,
        ge=0,
        description="Completion tokens for the request, copied from the "
        "response usage so the metrics layer can normalize acceptance per "
        "output token without re-reading usage. None when usage is absent.",
    )
    per_step_accepted: list[NonNegativeInt] | None = Field(
        default=None,
        description="Ordered accepted-draft count per verification step. "
        "Populated only when the engine reports per-step data; None otherwise.",
    )
    per_step_drafted: list[NonNegativeInt] | None = Field(
        default=None,
        description="Ordered proposed-draft count per verification step. "
        "Records the effective proposal length per step, representing "
        "variable-length drafting without a schema change. Populated only when "
        "the engine reports per-step data; None otherwise.",
    )
    per_step_verified: list[NonNegativeInt] | None = Field(
        default=None,
        description="Ordered verified-draft count per verification step. "
        "None when the engine does not report per-step verification counts.",
    )

    @model_validator(mode="after")
    def _check_aggregate_invariants(self) -> Self:
        """Reject records whose aggregate counts contradict each other.

        Only the exact integer identities are enforced -- the histogram and the
        per-step arrays are just the per-step accepted/proposed tallies viewed
        another way, so their counts, lengths, and sums must reconcile with
        num_spec_steps / num_accepted_draft_tokens / num_draft_tokens, and one
        cannot accept more drafts than were proposed (per step or overall).
        These are definitional (not accounting choices), so a violation means a
        corrupt payload, not benign engine drift. Float relationships (mean/rate)
        are intentionally not re-derived here to avoid rounding false-positives.
        The vLLM adapter catches the resulting ValidationError and degrades to
        None.
        """
        self._check_step_fields_present_together()
        if self.acceptance_histogram is not None:
            step_count = sum(self.acceptance_histogram.values())
            if step_count != self.num_spec_steps:
                raise ValueError(
                    f"acceptance_histogram counts sum to {step_count}, but "
                    f"num_spec_steps is {self.num_spec_steps}"
                )
            accepted = sum(j * count for j, count in self.acceptance_histogram.items())
            if accepted != self.num_accepted_draft_tokens:
                raise ValueError(
                    f"acceptance_histogram j-weighted sum is {accepted}, but "
                    f"num_accepted_draft_tokens is {self.num_accepted_draft_tokens}"
                )
        if self.num_accepted_draft_tokens > self.num_draft_tokens:
            raise ValueError(
                f"num_accepted_draft_tokens ({self.num_accepted_draft_tokens}) "
                f"exceeds num_draft_tokens ({self.num_draft_tokens})"
            )
        verified = self.num_verified_draft_tokens
        if verified is not None and not (
            self.num_accepted_draft_tokens <= verified <= self.num_draft_tokens
        ):
            raise ValueError(
                f"num_verified_draft_tokens ({verified}) must be between "
                f"accepted ({self.num_accepted_draft_tokens}) and drafted ({self.num_draft_tokens})"
            )
        if self.num_spec_steps == 0 and self.num_draft_tokens > 0:
            raise ValueError(
                f"num_draft_tokens is {self.num_draft_tokens}, but num_spec_steps "
                "is 0: a request without verification steps cannot have drafts"
            )
        self._check_per_step_invariants()
        return self

    def _check_step_fields_present_together(self) -> None:
        """Reject a partial set of step fields.

        Without this, a null in one field of a step-reporting engine's payload
        would pass as an aggregate-only record and reach some acceptance-length
        metrics but not others.
        """
        missing = [
            name
            for name in (
                "num_spec_steps",
                "mean_acceptance_length",
                "acceptance_histogram",
            )
            if getattr(self, name) is None
        ]
        if missing and len(missing) < 3:
            raise ValueError(
                "num_spec_steps, mean_acceptance_length, and acceptance_histogram "
                f"must be all set or all None; missing: {', '.join(missing)}"
            )
        if self.num_spec_steps is None and (
            self.per_step_accepted is not None
            or self.per_step_verified is not None
            or self.per_step_drafted is not None
        ):
            raise ValueError(
                "per_step_accepted, per_step_verified and per_step_drafted require num_spec_steps"
            )

    def _check_per_step_invariants(self) -> None:
        """Detailed level: the ordered per-step arrays (each optional) must
        reconcile with the aggregates the same way the histogram does."""
        # Compare adjacent available counts so older records still enforce
        # accepted <= drafted when verified counts are absent.
        previous = None
        for name, counts, total in (
            ("accepted", self.per_step_accepted, self.num_accepted_draft_tokens),
            ("verified", self.per_step_verified, self.num_verified_draft_tokens),
            ("drafted", self.per_step_drafted, self.num_draft_tokens),
        ):
            if counts is None:
                continue
            if len(counts) != self.num_spec_steps:
                raise ValueError(
                    f"per_step_{name} has {len(counts)} entries, but "
                    f"num_spec_steps is {self.num_spec_steps}"
                )
            if sum(counts) != total:
                raise ValueError(
                    f"per_step_{name} sums to {sum(counts)}, but the total is {total}"
                )
            if previous is not None and any(
                a > b for a, b in zip(previous, counts, strict=True)
            ):
                raise ValueError(
                    "a verification step must satisfy accepted <= verified <= drafted"
                )
            previous = counts
