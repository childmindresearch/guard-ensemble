#!/usr/bin/env bash

# Streams weights through tensorizer, so run tensorize-models.sh first. This
# doubles as a pre-deploy check of the loader path the pipeline uses.

docker run --rm --gpus all \
  -e GUARD_ENSEMBLE_LOAD_FORMAT=tensorizer \
  --entrypoint python guard-ensemble \
  -m guard_ensemble.llm.stage_cache \
  --bucket guard-ensemble-prod-model-cache \
  --load-format tensorizer
