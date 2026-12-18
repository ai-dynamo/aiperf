# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
FROM alpine:3.20
RUN apk add --no-cache git && mkdir -p /work /logs/verifier
RUN printf '#!/bin/sh\nprintf result > /work/result.txt\n' > /usr/local/bin/aiperf-task-agent \
    && chmod +x /usr/local/bin/aiperf-task-agent
WORKDIR /work
