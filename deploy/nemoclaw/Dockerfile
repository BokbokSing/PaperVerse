ARG NEMOCLAW_BASE_IMAGE=agentd-nemoclaw-runtime:latest
FROM ${NEMOCLAW_BASE_IMAGE}

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends openssh-client \
    && rm -rf /var/lib/apt/lists/*
