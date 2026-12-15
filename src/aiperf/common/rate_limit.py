# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""HTTP 429 retry, as an OpenAI SDK client does it (AIPERF_HTTP_RATE_LIMIT_*).

The transport reads the server's delay and decides whether a connection stays clean;
the inference client decides whether and when to send the request again.

Differs from the SDK in one case: a ``Retry-After`` of ``inf`` or ``nan`` is not
retried (the 429 is recorded), where the SDK ignores the header and backs off.
"""

from __future__ import annotations

import email.utils
import math
import random
import time
from collections.abc import Mapping
from dataclasses import dataclass
from http import HTTPStatus
from typing import TYPE_CHECKING

from aiperf.common.environment import Environment

if TYPE_CHECKING:
    from aiperf.common.models import RequestRecord


def parse_retry_after(headers: Mapping[str, str]) -> float | None:
    """Seconds a server asks the client to wait, or None if it does not say.

    Reads ``retry-after-ms``, then ``Retry-After`` as seconds or as an HTTP date, in the
    OpenAI SDK's order. The result can be negative (a date in the past) or infinite.
    """
    for header, divisor in (("retry-after-ms", 1000), ("retry-after", 1)):
        value = headers.get(header)
        if value is None:
            continue
        try:
            return float(value) / divisor
        except ValueError:
            continue
    value = headers.get("retry-after")
    date = email.utils.parsedate_tz(value) if value else None
    if date is None:
        return None
    try:
        return float(email.utils.mktime_tz(date) - time.time())
    except (ValueError, OverflowError):
        # Parses but is out of range (e.g. year 10000): treat as no usable delay.
        return None


def server_refuses_retry(headers: Mapping[str, str]) -> bool:
    """True when the server sends ``x-should-retry: false``, which the OpenAI SDK obeys.

    ``x-should-retry: true`` changes nothing here: every 429 is already retryable.
    """
    return headers.get("x-should-retry") == "false"


def is_rate_limited(record: RequestRecord) -> bool:
    """True for a complete HTTP 429 response to this request.

    Both fields must say 429. A video job reports a throttled poll or download through
    ``record.error`` alone (no ``record.status``), and resending its request would submit
    another job. A 429 whose body could not be read keeps ``status`` but carries the read
    error instead, and its connection is not known to be clean.
    """
    return (
        record.status == HTTPStatus.TOO_MANY_REQUESTS
        and record.error is not None
        and record.error.code == HTTPStatus.TOO_MANY_REQUESTS
    )


@dataclass(slots=True, frozen=True)
class RateLimitRetryPolicy:
    """How many times, and after how long, a 429 is retried."""

    max_retries: int
    """Retries per request; 0 turns 429 retry off."""
    initial_backoff: float
    """Seconds before the first retry when the server gives no usable delay."""
    max_backoff: float
    """Cap in seconds of the exponential backoff."""
    max_retry_after: float
    """Longest server delay in seconds that is honored; a longer one is not retried."""

    @classmethod
    def from_environment(cls) -> RateLimitRetryPolicy:
        return cls(
            max_retries=Environment.HTTP.RATE_LIMIT_MAX_RETRIES,
            initial_backoff=Environment.HTTP.RATE_LIMIT_INITIAL_BACKOFF,
            max_backoff=Environment.HTTP.RATE_LIMIT_MAX_BACKOFF,
            max_retry_after=Environment.HTTP.RATE_LIMIT_MAX_RETRY_AFTER,
        )

    def delay(self, *, retries: int, retry_after: float | None) -> float | None:
        """Seconds to wait before retry ``retries + 1``, or None to record the 429 instead.

        A positive server delay up to ``max_retry_after`` is honored, a longer or
        non-finite one is not retried, and otherwise the wait is exponential backoff
        with up to 25% of jitter taken off.
        """
        if retry_after is not None:
            if not math.isfinite(retry_after) or retry_after > self.max_retry_after:
                return None
            if retry_after > 0:
                return retry_after
        backoff = min(self.initial_backoff * 2.0**retries, self.max_backoff)
        return backoff * (1 - 0.25 * random.random())
