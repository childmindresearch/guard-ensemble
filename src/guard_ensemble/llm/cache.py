"""Compile cache persistence.

vLLM's torch.compile artifacts plus the Inductor and Triton kernel caches all
live under `COMPILE_CACHE_DIR` (VLLM_CACHE_ROOT, TORCHINDUCTOR_CACHE_DIR and
TRITON_CACHE_DIR point inside it, see the Dockerfile). Every Batch run starts
from a fresh container, so the pipeline pulls a pre-built copy from the model
cache bucket at startup; it never writes back. The cache is produced on the
devbox with `python -m guard_ensemble.llm.warm_cache`, which has write access
to the bucket.

The S3 prefix is keyed by the vLLM and torch versions, so an upgrade starts
from an empty cache instead of mixing with stale artifacts. The compiled
kernels are also specific to the GPU, so the cache must be built on the same
instance type the pipeline runs on.
"""

import os
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import structlog

from guard_ensemble.llm import catalog

COMPILE_CACHE_DIR = Path(os.environ.get("GUARD_ENSEMBLE_COMPILE_CACHE_DIR", "/cache"))

MODELS_DIR = Path("/models")

log = structlog.stdlib.get_logger()


def sync_models(bucket: str) -> None:
    """Mirror the HF checkpoint directories from the model cache bucket.

    vLLM always needs the config and tokenizer files on disk. In tensorizer
    mode the weights are streamed from S3 instead, so the shards are skipped.
    """
    exclude = (
        ["--exclude", "*.safetensors"] if catalog.load_format() == "tensorizer" else []
    )
    subprocess.run(
        ["s5cmd", "sync", *exclude, f"s3://{bucket}/models/*", f"{MODELS_DIR}/"],
        check=True,
    )


def prefix(bucket: str) -> str:
    tags = []
    for pkg in ("vllm", "torch"):
        try:
            tags.append(f"{pkg}-{version(pkg)}")
        except PackageNotFoundError:
            tags.append(f"{pkg}-unknown")
    return f"s3://{bucket}/compile-cache/{'_'.join(tags)}/"


def pull(bucket: str) -> bool:
    """Populate the local cache from S3; a miss is logged, not raised."""
    COMPILE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    src = prefix(bucket)
    result = subprocess.run(
        ["s5cmd", "--log", "error", "sync", f"{src}*", f"{COMPILE_CACHE_DIR}/"],
        check=False,
    )
    if result.returncode:
        log.warning("Compile cache pull failed; compiling from scratch", prefix=src)
        return False
    log.info("Compile cache pulled", prefix=src)
    return True


def push(bucket: str) -> None:
    """Upload the local cache to S3 (devbox only; the pipeline role is read-only)."""
    dst = prefix(bucket)
    subprocess.run(
        ["s5cmd", "--log", "error", "sync", f"{COMPILE_CACHE_DIR}/", dst],
        check=True,
    )
    log.info("Compile cache pushed", prefix=dst)