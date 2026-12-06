#!/usr/bin/env bash

docker run --rm --gpus all \
  -v /opt/dlami/nvme/models:/models \
  --entrypoint python guard-ensemble \
  -m guard_ensemble.llm.tensorize \
  --bucket guard-ensemble-prod-model-cache
