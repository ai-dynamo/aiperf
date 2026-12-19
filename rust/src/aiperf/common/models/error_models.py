# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any

from pydantic import Field

from aiperf.common.models.base_models import AIPerfBaseModel


class ErrorDetails(AIPerfBaseModel):
    """Read-side model of an exported error.

    The native binary builds these (the ``core`` crate's measure error module);
    Python only reads them from profile exports.
    """

    code: int | None = Field(
        default=None,
        description="The error code.",
    )
    type: str | None = Field(
        default=None,
        description="The error type.",
    )
    message: str = Field(
        ...,
        description="The error message.",
    )
    cause: str | None = Field(
        default=None,
        description="The cause of the error.",
    )
    cause_chain: list[str] | None = Field(
        default=None,
        description="List of exception type names in the __cause__ chain.",
    )
    details: Any | None = Field(
        default=None,
        description="Additional details about the error.",
    )

    def __eq__(self, other: Any) -> bool:
        """Check if the error details are equal by comparing the code, type, and message."""
        if not isinstance(other, ErrorDetails):
            return False
        return (
            self.code == other.code
            and self.type == other.type
            and self.message == other.message
        )

    def __hash__(self) -> int:
        """Hash the error details by hashing the code, type, and message."""
        return hash((self.code, self.type, self.message))
