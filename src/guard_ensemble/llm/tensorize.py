"""Serialize model weights with CoreWeave's tensorizer for fast streamed loads.

Produces one `model.tensors` file per model and uploads it to the model cache
bucket at the location `catalog.tensorizer_uri` expects. The pipeline then
loads it when GUARD_ENSEMBLE_LOAD_FORMAT=tensorizer (see `catalog.loader_kwargs`).

Run on the devbox inside the guard-ensemble image, with the HuggingFace
checkpoints at /models/<model>:

    docker run --rm --gpus all \\
        -v /opt/dlami/nvme/models:/models \\
        -v ~/.aws:/root/.aws:ro -e AWS_PROFILE=pipeline \\
        --entrypoint python guard-ensemble \\
        -m guard_ensemble.llm.tensorize --bucket guard-ensemble-prod-model-cache

Modes:

- hf (default): repacks the safetensors shards into a single tensorizer file on
  the CPU, no GPU needed. vLLM streams the HF-format tensors and then applies
  the catalog's online FP8 quantization exactly as it does for safetensors.
- vllm: loads the model through vLLM (GPU required) and serializes the
  post-quantization module state. Loads fastest (deserialized straight into
  GPU memory, no quantization pass) but vLLM warns that tensorizer with
  quantization is unstable, so validate outputs against hf mode first.

Re-running overwrites the object in S3; vLLM detects the format automatically.
"""

from __future__ import annotations

import json
import os
import subprocess
from functools import partial
from pathlib import Path
from typing import Literal

import tyro

from guard_ensemble.llm.catalog import MODEL_KEYS, Model, model_config, tensorizer_uri

Mode = Literal["hf", "vllm"]

# Under `docker run` without -t, stdout is a pipe and Python block-buffers it,
# so unflushed progress would only appear once the whole run finishes
echo = partial(print, flush=True)


def _shards(src: Path) -> list[Path]:
    index = src / "model.safetensors.index.json"
    if index.exists():
        names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        names = sorted(p.name for p in src.glob("*.safetensors"))
    if not names:
        raise FileNotFoundError(f"no safetensors checkpoint under {src}")
    return [src / name for name in names]


def _serialize_hf(src: Path, out: Path) -> None:
    from safetensors import safe_open
    from tensorizer import TensorSerializer, TensorType

    serializer = TensorSerializer(str(out))
    idx = 0
    try:
        for shard in _shards(src):
            echo(f"  {shard.name}")
            with safe_open(shard, framework="pt", device="cpu") as f:
                for name in f.keys():  # noqa: SIM118
                    serializer.write_tensor(
                        idx, name, TensorType.PARAM, f.get_tensor(name)
                    )
                    idx += 1
    finally:
        serializer.close()


def _serialize_vllm(model: Model, src: Path, out: Path) -> None:
    from vllm import EngineArgs
    from vllm.model_executor.model_loader.tensorizer import (
        TensorizerConfig,
        tensorize_vllm_model,
    )

    kwargs: dict = {**model_config(model)["llm_kwargs"], "enforce_eager": True}
    tensorize_vllm_model(
        EngineArgs(model=str(src), **kwargs),
        TensorizerConfig(tensorizer_uri=str(out)),
    )


def main(
    models: tuple[Model, ...] = tuple(sorted(MODEL_KEYS)),
    *,
    mode: Mode = "hf",
    models_dir: Path = Path("/models"),
    bucket: str | None = os.environ.get("MODEL_CACHE_BUCKET"),
    keep_local: bool = False,
) -> None:
    for model in models:
        src = models_dir / model
        out = src / "model.tensors"
        echo(f"{model}: serializing ({mode}) -> {out}")
        if mode == "hf":
            _serialize_hf(src, out)
        else:
            _serialize_vllm(model, src, out)
        echo(f"{model}: {out.stat().st_size / 2**30:.2f} GiB")
        if bucket is None:
            continue
        uri = tensorizer_uri(bucket, model)
        echo(f"{model}: uploading -> {uri}")
        subprocess.run(["s5cmd", "cp", str(out), uri], check=True)
        if not keep_local:
            out.unlink()


if __name__ == "__main__":
    tyro.cli(main)
