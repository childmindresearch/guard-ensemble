"""Download model checkpoints from HuggingFace and upload them to S3.

Pulls each model one at a time using `huggingface_hub.snapshot_download` with
`catalog.HF_ALLOW_PATTERNS` and syncs it to `s3://<bucket>/models/<model>/`.
When `--models-dir` is omitted, each model is staged in a temporary directory
and deleted after upload so small EBS volumes (e.g. a general-purpose EC2
instance) only need enough disk space for one checkpoint at a time.

Gated repositories (such as `meta-llama/Llama-Guard-3-8B` and
`google/shieldgemma-9b`) require `HF_TOKEN` in the environment:

    docker run --rm \\
        -e HF_TOKEN \\
        guard-ensemble download --bucket guard-ensemble-prod-model-cache
"""

import os
import shutil
import subprocess
import tempfile
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import tyro

from guard_ensemble.llm.catalog import (
    HF_ALLOW_PATTERNS,
    MODEL_KEYS,
    Model,
    model_config,
    model_uri,
)

# Under `docker run` without -t, stdout is a pipe and Python block-buffers it,
# so unflushed progress would only appear once the whole run finishes
echo = partial(print, flush=True)


def command(
    models: tuple[Model, ...] = MODEL_KEYS,
    *,
    bucket: str | None = os.environ.get("MODEL_CACHE_BUCKET"),
    models_dir: Path | None = None,
    keep_local: bool = False,
) -> None:
    """Download model checkpoints from HuggingFace and upload them to S3."""
    if bucket is None and models_dir is None:
        raise ValueError(
            "Specify --bucket or --models-dir (or set MODEL_CACHE_BUCKET)."
        )

    from huggingface_hub import snapshot_download

    for model in models:
        repo = model_config(model)["repo"]
        ctx = (
            tempfile.TemporaryDirectory(prefix=f"download-{model}-")
            if models_dir is None
            else nullcontext(models_dir / model)
        )
        with ctx as raw_dst:
            dst = Path(raw_dst)
            dst.mkdir(parents=True, exist_ok=True)

            echo(f"{model}: downloading {repo} -> {dst}")
            snapshot_download(
                repo,
                local_dir=str(dst),
                allow_patterns=HF_ALLOW_PATTERNS,
            )
            shutil.rmtree(dst / ".cache", ignore_errors=True)

            if bucket is None:
                continue

            uri = model_uri(bucket, model)
            echo(f"{model}: uploading -> {uri}")
            subprocess.run(["s5cmd", "sync", f"{dst}/", uri], check=True)
            if models_dir is not None and not keep_local:
                shutil.rmtree(dst)


if __name__ == "__main__":
    tyro.cli(command)
