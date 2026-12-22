# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM alpine:3.20
RUN apk add --no-cache git patch \
 && mkdir -p /testbed /logs/verifier /usr/local/bin \
 && chmod 0777 /logs/verifier
# A fake `claude` CLI that emits the provider's stream-json transcript shape
# to stdout (the retained agent transcript) and writes the answer into the
# frozen work tree. It proves the provider plumbing without a real Anthropic
# subscription: the command argv, the ANTHROPIC_* environment and the
# AIPERF_INSTRUCTION delivery are all exercised by the harness.
COPY claude /usr/local/bin/claude
RUN chmod 0755 /usr/local/bin/claude
WORKDIR /testbed
RUN printf 'provider\n' > README \
 && git init -q \
 && git add -A \
 && git -c user.name=fixture -c user.email=fixture@example.invalid commit -qm base
CMD ["sh", "-c", "while :; do sleep 3600; done"]