# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM alpine:3.20
RUN apk add --no-cache git patch curl \
 && mkdir -p /testbed /logs/verifier /usr/local/bin \
 && chmod 0777 /logs/verifier
# A fake `claude` CLI that emits the provider's stream-json transcript shape
# to stdout (the retained agent transcript), echoes the resolved MCP header
# credential toward the model endpoint (the capture plane's persistence
# redaction is exercised against a real exchange), and writes the answer into
# the frozen work tree. It proves the provider plumbing without a real
# Anthropic subscription: the command argv, the ANTHROPIC_* environment, the
# AIPERF_INSTRUCTION delivery and the AIPERF_MCP_AUTH_* carrier are all
# exercised by the harness.
COPY claude /usr/local/bin/claude
RUN chmod 0755 /usr/local/bin/claude
WORKDIR /testbed
RUN printf 'provider\n' > README \
 && git init -q \
 && git add -A \
 && git -c user.name=fixture -c user.email=fixture@example.invalid commit -qm base
CMD ["sh", "-c", "while :; do sleep 3600; done"]
