# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM python:3.12-slim@sha256:423ed6ab25b1921a477529254bfeeabf5855151dc2c3141699a1bfc852199fbf
# inspect-ai 0.3.297 does not import acp.helpers (absent from ACP 1.0.0), so it
# runs on ACP 1.x; pin both, plus openai at or above Inspect's 3.4.0 provider floor.
RUN pip install --no-cache-dir inspect-ai==0.3.297 agent-client-protocol==1.1.0 openai==3.69.1 \
    && mkdir -p /environment /work /logs/verifier \
    && chmod 0777 /work /logs/verifier
COPY driver.py inspect_task.py /environment/
RUN chmod 0755 /environment/driver.py
# Inspect's public OpenAI provider requires a nonempty SDK token even when the
# selected endpoint authenticates no requests. This fixed fixture marker is not
# an upstream credential; host-owned key material is never passed to the image.
ENV OPENAI_API_KEY=inspect-keyless-fixture-marker
CMD ["sh", "-c", "while :; do sleep 3600; done"]
