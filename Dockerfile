# Guard Ensemble vLLM image
# ------------------------------------------------------------------------------
# > Runs most efficiently on a card with native FP8 quantization support,
# > e.g. g6e.xlarge EC2 instances (NVIDIA L40S GPU / 48GB)
# |
# > Also supports non-native FP8 platforms at the cost of performance;
# > smallest recommended EC2 instance type is g5.xlarge (NVIDIA A10G / 24GB)
# |
# > Performance given ~2500 records (20,0000+ prompts)
# > - g6e.xlarge L40S -> ~16min
# > - g5.xlarge  A10G -> ~37min

FROM python:3.14-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /uvx /bin/
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PATH=/opt/venv/bin:$PATH
WORKDIR /app

FROM base AS gpu-reqs
COPY pyproject.toml uv.lock ./
COPY core/pyproject.toml ./core/
COPY api/pyproject.toml ./api/
RUN uv export --frozen --only-group gpu --no-hashes --no-header --no-annotate \
    -o /gpu-requirements.txt

FROM base
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=gpu-reqs /gpu-requirements.txt /tmp/gpu-requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/venv \
    && uv pip install --python /opt/venv/bin/python -r /tmp/gpu-requirements.txt

COPY pyproject.toml uv.lock ./
COPY core/pyproject.toml ./core/
COPY api/pyproject.toml ./api/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --group gpu --group kernel --no-install-workspace

COPY README.md ./
COPY core/ ./core/
COPY src/ ./src/
COPY prompts/ ./prompts/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --group gpu --group kernel

COPY --from=peakcom/s5cmd:v2.3.0 /s5cmd /usr/local/bin/s5cmd

RUN mkdir -p /cache && chmod 1777 /cache

ENV VLLM_USE_FLASHINFER_SAMPLER=0 \
    VLLM_CACHE_ROOT=/cache/vllm \
    TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor \
    TRITON_CACHE_DIR=/cache/triton

ENTRYPOINT ["guard-ensemble"]
