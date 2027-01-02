# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM alpine:3.20
RUN apk add --no-cache git patch python3 \
 && mkdir -p /testbed /work /logs/verifier /opt/loop \
 && chmod 0777 /work /logs/verifier
COPY loop.py /opt/loop/loop.py
WORKDIR /testbed
RUN printf 'capture-loop\n' > README \
 && git init -q \
 && git add -A \
 && git -c user.name=fixture -c user.email=fixture@example.invalid commit -qm base
