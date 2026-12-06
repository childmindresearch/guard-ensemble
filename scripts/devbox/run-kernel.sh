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
SOCKET_DIR=/tmp/svim-k

runtime_dir="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
creds="$runtime_dir/guard-ensemble-aws-credentials"

scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT

sudo rm -rf /tmp/svim-k && mkdir /tmp/svim-k
mkdir "$scratch"/{models,cache}

(
  umask 077
  cat >"$creds" <<EOF
[data]
aws_access_key_id = $MIRROR_DATA_ACCESS_KEY_ID
aws_secret_access_key = $MIRROR_DATA_SECRET_ACCESS_KEY
EOF
)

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
  -v "$scratch/models:/models" \
  -v "$scratch/cache:/cache" \
  -v "$SOCKET_DIR":/run/kernel \
  -v "$PWD:/app" \
  -v ~/.aws/config:/tmp/.aws/config:ro \
  -v "$creds:/run/secrets/aws-credentials:ro" \
  -e USER="$(id -un)" \
  -e HOME=/tmp \
  -e GUARD_ENSEMBLE_TABLE=guard-ensemble-dev-main \
  -e GUARD_ENSEMBLE_VERSION=dev-alpha-0 \
  -e GUARD_ENSEMBLE_LOAD_FORMAT=tensorizer \
  -e MODEL_CACHE_BUCKET=guard-ensemble-prod-model-cache \
  -e MIRROR_DATA_BUCKET \
  -e MIRROR_DATA_PROFILE=data \
  -e MIRROR_RESEARCH_ID=5 \
  -e JUPYTER_RUNTIME_DIR=/run/kernel \
  -e AWS_CONFIG_FILE=/tmp/.aws/config \
  -e AWS_PROFILE=pipeline \
  -e AWS_SHARED_CREDENTIALS_FILE=/run/secrets/aws-credentials \
  "$IMAGE" \
  kernel "${kernel_args[@]}"
