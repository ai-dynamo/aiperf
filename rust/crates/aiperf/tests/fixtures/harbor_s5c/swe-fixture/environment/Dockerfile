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
# Untracked, non-ignored build artifacts the image leaves in the work tree
# (the SWE-bench psf__requests-1142 shape: a `build/lib/` copy of the package
# beside the committed sources). They are the image's, not the agent's work.
RUN mkdir -p build/lib \
 && cp app.py build/lib/app.py \
 && printf '\000\001\002\377' > build/lib/_native.bin
