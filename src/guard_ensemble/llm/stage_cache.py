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
        --entrypoint python guard-ensemble \\
        -m guard_ensemble.llm.stage_cache --bucket guard-ensemble-prod-model-cache

Re-run after any change that invalidates compiled graphs: a vLLM or torch
upgrade, a new model, or edits to a model's `llm_kwargs` in the catalog.

Pass `--load-format tensorizer` to stream the weights from the tensorized
objects in the bucket instead of reading safetensors from /models. The compile
cache is identical either way (the load format is not part of vLLM's cache
key), but this exercises the exact loader path the pipeline uses in production
before it is deployed. The HF config/tokenizer files vLLM still needs are
synced from the bucket, so /models does not have to be mounted.
"""

from __future__ import annotations

import os

os.environ.setdefault("GUARD_ENSEMBLE_WORKER_LOG", "stderr")

import tyro

from guard_ensemble import logger
from guard_ensemble.llm import cache, catalog, runner
from guard_ensemble.llm.catalog import MODEL_KEYS, LoadFormat, Model


def main(
    models: tuple[Model, ...] = tuple(sorted(MODEL_KEYS)),
    *,
    bucket: str | None = os.environ.get("MODEL_CACHE_BUCKET"),
    load_format: LoadFormat | None = None,
) -> None:
    """Compile `models` into the local cache and upload it to `bucket`.

    Args:
        models: Catalog keys to compile; defaults to every model.
        bucket: Model cache bucket to upload to; skip the upload when unset.
        load_format: How the workers read weights; overrides
            GUARD_ENSEMBLE_LOAD_FORMAT. `tensorizer` needs `bucket`.
    """
    logger.configure_logging()
    # The workers inherit the environment, which is how the catalog selects
    # the loader and locates the tensorized objects
    if bucket is not None:
        os.environ["MODEL_CACHE_BUCKET"] = bucket
    if load_format is not None:
        os.environ["GUARD_ENSEMBLE_LOAD_FORMAT"] = load_format
    if bucket is not None and catalog.load_format() == "tensorizer":
        # vLLM still reads config/tokenizer files from /models; fetch them the
        # same way the pipeline does (shards excluded, so this is quick). In
        # safetensors mode /models is expected to be mounted from the devbox.
        cache.sync_models(bucket)
    for model in models:
        print(f"{model}: loading", flush=True)
        runner.load(model)
    runner.stop()
    if bucket is None:
        print(
            f"compile cache built under {cache.COMPILE_CACHE_DIR}; no bucket, skipping upload"
        )
        return
    cache.push(bucket)


if __name__ == "__main__":
    tyro.cli(main)
