# syntax=docker/dockerfile:1.7
# PGW endpoint (`pgw sdk serve`) as a container, for teams that run Kubernetes in their own account.
#
# NOT BUILT OR RUN. Checked only by tests/deploy/test_aws_customer_template.py (structure) and, by hand, with
# `docker build --check` when a Docker daemon is at hand. What is known to be missing:
#   - the pgw-sdk wheel was not on the public package index on 2026-12-01: pass PGW_WHEEL_URL (https) or build
#     with the index once the release is published; PGW_WHEEL_SHA256 is required either way;
#   - only the pgw-sdk wheel is hash-checked here, its dependencies are not (the provider images use a full
#     hash-locked requirements file; there is no such lock for the client library yet);
#   - the root helper (`pgw sdk hold-idle`: CPU idle states, interrupt coalescing, busy polling) cannot run in an
#     unprivileged container; it belongs on the node. The speed in a pod has not been measured.
#
#   docker build -f deploy/aws/customer/endpoint.Dockerfile --build-arg PGW_WHEEL_SHA256=<sha256> \
#       [--build-arg PGW_WHEEL_URL=https://.../pgw_sdk-0.1.0-...whl] -t pgw-endpoint:0.1.0 deploy/aws/customer
#   docker run -p 8000:8000 -v pgw-data:/var/lib/pgw -v /path/to/key:/run/secrets/pgw/api-key:ro pgw-endpoint:0.1.0
#
# The API key is a mounted file (a Kubernetes Secret volume), never a build argument or an environment variable.
ARG PYTHON_IMAGE=python:3.12-slim-bookworm@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df

FROM ${PYTHON_IMAGE}
ARG PGW_VERSION=0.1.0
ARG PGW_WHEEL_URL=""
ARG PGW_WHEEL_SHA256
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
RUN python -m venv /opt/pgw \
    && mkdir /tmp/release \
    && if [ -n "${PGW_WHEEL_URL}" ]; then \
         python -c 'import sys, urllib.request; u = sys.argv[1]; assert u.startswith("https://"); urllib.request.urlretrieve(u, "/tmp/release/" + u.split("?")[0].rsplit("/", 1)[1])' "${PGW_WHEEL_URL}"; \
       else \
         /opt/pgw/bin/pip download --no-deps --only-binary :all: -d /tmp/release "pgw-sdk==${PGW_VERSION}"; \
       fi \
    && echo "${PGW_WHEEL_SHA256:?PGW_WHEEL_SHA256 is required}  $(ls /tmp/release/*.whl)" | sha256sum -c - \
    && /opt/pgw/bin/pip install /tmp/release/*.whl --extra-index-url "${TORCH_INDEX_URL}" \
    && rm -rf /tmp/release \
    && /opt/pgw/bin/pgw --help > /dev/null
RUN groupadd --system --gid 10001 pgw \
    && useradd --system --uid 10001 --gid pgw --home-dir /var/lib/pgw --shell /usr/sbin/nologin pgw \
    && mkdir -p /var/lib/pgw/cache /var/lib/pgw/state \
    && chown -R pgw:pgw /var/lib/pgw
ENV PATH=/opt/pgw/bin:$PATH \
    HOME=/var/lib/pgw \
    PGW_CACHE_DIR=/var/lib/pgw/cache \
    PGW_STATE_DIR=/var/lib/pgw/state \
    PGW_KEY_FILE=/run/secrets/pgw/api-key \
    PGW_PORT=8000
USER 10001:10001
VOLUME ["/var/lib/pgw"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=30m --retries=5 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ['PGW_PORT'] + '/healthz', timeout=5)"]
# `pgw setup` first (machine and link check, the model's public data, the first masks), then the port.
# PGW_MODEL (optional) names the model; without it the key's own model is served.
ENTRYPOINT ["/bin/bash", "-euc", "pgw setup ${PGW_MODEL:+--model \"$PGW_MODEL\"} --api-key-file \"$PGW_KEY_FILE\" && exec pgw sdk serve --host 0.0.0.0 --port \"$PGW_PORT\" ${PGW_MODEL:+--model \"$PGW_MODEL\"} --api-key-file \"$PGW_KEY_FILE\" ${PGW_TOKEN_FILE:+--token-file \"$PGW_TOKEN_FILE\"}"]
