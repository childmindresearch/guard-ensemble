"""Build the compile cache for every model and push it to the model cache bucket.

Loads each model through the same worker path the pipeline uses, so vLLM
compiles with identical config and writes its artifacts under
`cache.COMPILE_CACHE_DIR`, then syncs that directory to S3 where
`guard_ensemble.cli` pulls it from at the start of each run.

Run on the devbox inside the guard-ensemble image, on the same instance type as
the Batch compute environment (compiled kernels are GPU specific). Do not mount
the kernel's `vllm-cache` volume so only artifacts from this exact image get
uploaded:

    docker run --rm --gpus all \\
        -v /opt/dlami/nvme/models:/models \\
        -v ~/.aws:/root/.aws:ro -e AWS_PROFILE=pipeline \\
        guard-ensemble precompile --bucket guard-ensemble-prod-model-cache

Re-run after any change that invalidates compiled graphs: a vLLM or torch
upgrade, a new model, or edits to a model's `llm_kwargs` in the catalog.

Pass `--load-format tensorizer` to stream the weights from the tensorized
objects in the bucket instead of reading safetensors from /models. The compile
cache is identical either way (the load format is not part of vLLM's cache
key), but this exercises the exact loader path the pipeline uses in production
before it is deployed. The HF config/tokenizer files vLLM still needs are
synced from the bucket, so /models does not have to be mounted.
"""

import os

import structlog
import tyro

from guard_ensemble.llm.catalog import MODEL_KEYS, LoadFormat, Model

log = structlog.stdlib.get_logger()


def command(
    models: tuple[Model, ...] = MODEL_KEYS,
    *,
    bucket: str | None = os.environ.get("MODEL_CACHE_BUCKET"),
    load_format: LoadFormat | None = None,
    pull: bool = False,
    push: bool = True,
) -> None:
    """Build the vLLM compile cache and push it to the model cache bucket."""
    os.environ.setdefault("GUARD_ENSEMBLE_WORKER_LOG", "stderr")

    from guard_ensemble import logger
    from guard_ensemble.llm import cache, catalog, runner

    logger.configure_logging()
    if bucket is not None:
        os.environ["MODEL_CACHE_BUCKET"] = bucket
    if load_format is not None:
        os.environ["GUARD_ENSEMBLE_LOAD_FORMAT"] = load_format
    if bucket is not None and catalog.load_format() == "tensorizer":
        cache.sync_models(bucket)
    if pull and bucket is not None:
        cache.pull(bucket)
    for model in models:
        with structlog.contextvars.bound_contextvars(model=model):
            runner.load(model)
    runner.stop()
    if not push:
        return
    if bucket is None:
        log.info(
            "COMPILE_CACHE_BUILT",
            message="Compile cache built; no bucket, skipping upload",
            cache_dir=str(cache.COMPILE_CACHE_DIR),
        )
        return
    cache.push(bucket)


if __name__ == "__main__":
    tyro.cli(command)
