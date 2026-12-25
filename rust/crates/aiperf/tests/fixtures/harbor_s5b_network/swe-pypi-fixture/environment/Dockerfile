# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
FROM alpine:3.20
RUN apk add --no-cache git patch python3 \
 && mkdir -p /testbed /logs/verifier && chmod 0777 /logs/verifier
WORKDIR /testbed
RUN printf 'def answer():\n    return 41\n' > app.py \
 && git init -q \
 && git add -A \
 && git -c user.name=fixture -c user.email=fixture@example.invalid commit -qm base
