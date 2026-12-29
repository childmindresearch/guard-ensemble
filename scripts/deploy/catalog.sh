#!/usr/bin/env bash

set -euo pipefail

docker run --rm \
  -e HF_TOKEN \
  -e MODEL_CACHE_BUCKET="${MODEL_CACHE_BUCKET:-guard-ensemble-prod-model-cache}" \
  guard-ensemble catalog \
  "$@"
