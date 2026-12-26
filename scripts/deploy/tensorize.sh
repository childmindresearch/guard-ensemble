#!/usr/bin/env bash

set -euo pipefail

# Runs on CPU by default (hf mode), syncing one model at a time from S3 into a
# temporary directory so no GPU or NVMe volume is required. Set MODELS_DIR to
# mount local checkpoints already on disk (e.g. /opt/dlami/nvme/models).

docker_args=()
if [[ -n "${MODELS_DIR:-}" ]]; then
  docker_args+=(-v "$MODELS_DIR:/models")
fi

docker run --rm \
  "${docker_args[@]}" \
  -e MODEL_CACHE_BUCKET="${MODEL_CACHE_BUCKET:-guard-ensemble-prod-model-cache}" \
  guard-ensemble tensorize \
  "$@"
