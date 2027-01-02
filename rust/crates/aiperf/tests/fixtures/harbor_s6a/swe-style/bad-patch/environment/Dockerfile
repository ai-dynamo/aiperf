# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /testbed-native copy of fixtures/harbor_samples/swe-style: the same
# member, with the buggy file committed in a Git base for the native aiperf-shell preset.
FROM alpine:3.20
RUN apk add --no-cache git \
 && mkdir -p /testbed /logs/verifier && chmod 0777 /logs/verifier
COPY case.txt buggy.txt /fixture/
WORKDIR /testbed
RUN cp /fixture/buggy.txt buggy.txt \
 && git init -q && git add -A \
 && git -c user.name=fixture -c user.email=fixture@example.invalid commit -qm base
