#!/usr/bin/env bash

docker run --rm --gpus all \
  -v /opt/dlami/nvme/models:/models \
  guard-ensemble tensorize \
  --bucket guard-ensemble-prod-model-cache \
  "$@"
