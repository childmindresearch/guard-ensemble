#!/usr/bin/env bash

# Streams weights through tensorizer, so run tensorize-models.sh first. This
# doubles as a pre-deploy check of the loader path the pipeline uses.
#
# Extra arguments are passed to the module. To verify a staged cache from a
# fresh container, as the pipeline would see it:
#
#   scripts/devbox/stage-cache.sh --pull --no-push
#
# Every model should then log "Directly load AOT compilation from path ..."
# instead of "Compiling a graph ...".

docker run --rm --gpus all \
  -e GUARD_ENSEMBLE_LOAD_FORMAT=tensorizer \
  --entrypoint python guard-ensemble \
  -m guard_ensemble.llm.stage_cache \
  --bucket guard-ensemble-prod-model-cache \
  --load-format tensorizer \
  "$@"
