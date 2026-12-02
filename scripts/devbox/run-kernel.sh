#!/usr/bin/env bash

# !! DEVBOX ONLY !!
#
# Run Jupyter Kernel, opening sockets that will be forwarded over SSH.
#
# Requires Docker image been built on host via the Dockerfile at repo root:
#
#   $ docker build -t guard-ensemble .
#
# This script can be executed remotely via ssh via `ssh-kernel.sh`
#
# Examples:
#
#   scripts/devbox/run-kernel.sh            # start the kernel, no-op if already running
#   scripts/devbox/run-kernel.sh --detach   # start the kernel in the background
#   scripts/devbox/run-kernel.sh stop       # stop the kernel
#

set -eou pipefail

NAME=guard-kernel
IMAGE=guard-ensemble
RUNTIME_DIR=/tmp/svim-k

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

if [[ "${1:-}" == "stop" ]]; then
  docker rm -f "$NAME" >/dev/null 2>&1 && echo "stopped $NAME" || echo "$NAME not running"
  exit 0
fi

if [[ -n "$(docker ps -q -f "name=^${NAME}$")" ]]; then
  echo "$NAME already running"
  exit 0
fi

DETACH=""

if [[ "${1:-}" == "--detach" ]]; then
  DETACH="1"
fi

kernel_args=(
  --kernel=python3
  --KernelManager.transport=ipc
  --KernelManager.ip=/run/kernel/k
)

docker run \
  --name "$NAME" \
  --rm \
  ${DETACH:+--detach} \
  --entrypoint jupyter \
  --user "$(id -u):$(id -g)" \
  --gpus all \
  --network host \
  -e HOME=/tmp \
  -e GUARD_ENSEMBLE_TABLE=guard-ensemble-dev-main \
  -e GUARD_ENSEMBLE_VERSION="dev-alpha-0" \
  -e MIRROR_DATA_ACCESS_KEY_ID \
  -e MIRROR_DATA_SECRET_ACCESS_KEY \
  -e MIRROR_DATA_BUCKET \
  -e JUPYTER_RUNTIME_DIR=/run/kernel \
  -v /opt/dlami/nvme/models:/models \
  -v vllm-cache:/tmp/.cache/vllm \
  -v "$RUNTIME_DIR":/run/kernel \
  -v "$PWD:/app" \
  "$IMAGE" \
  kernel "${kernel_args[@]}"
