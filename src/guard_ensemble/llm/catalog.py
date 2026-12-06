import os
from typing import Any, Literal, TypedDict, cast, get_args

Guard = Literal[
    "llama_guard",
    "shieldgemma",
    "granite_guardian",
    "qwen_guard",
]

Domain = Literal["qwen3_4b_2507"]

Model = Guard | Domain

GUARD_KEYS: frozenset[Guard] = frozenset(get_args(Guard))

MODEL_KEYS: frozenset[Model] = frozenset({*GUARD_KEYS, *get_args(Domain)})

# How vLLM reads weights at startup, selected via GUARD_ENSEMBLE_LOAD_FORMAT:
# - safetensors: the HF checkpoint synced to /models/<model> (default)
# - tensorizer: a single model.tensors file streamed from the model cache
#   bucket straight into the engine process, skipping the disk entirely. Files
#   are produced once with `python -m guard_ensemble.llm.tensorize`.
LoadFormat = Literal["safetensors", "tensorizer"]

TENSORIZED_PREFIX = "tensorized"


def load_format() -> LoadFormat:
    fmt = os.environ.get("GUARD_ENSEMBLE_LOAD_FORMAT", "safetensors")
    if fmt not in get_args(LoadFormat):
        raise ValueError(f"GUARD_ENSEMBLE_LOAD_FORMAT: unsupported value {fmt!r}")
    return cast(LoadFormat, fmt)


def tensorizer_uri(bucket: str, model: Model) -> str:
    return f"s3://{bucket}/{TENSORIZED_PREFIX}/{model}/model.tensors"


def loader_kwargs(model: Model) -> dict[str, Any]:
    """Extra `vllm.LLM` kwargs implementing the configured load format."""
    if load_format() != "tensorizer":
        return {}
    bucket = os.environ["MODEL_CACHE_BUCKET"]
    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    return {
        "load_format": "tensorizer",
        # vLLM rebuilds its nested `tensorizer_config` dict from top-level keys
        # of model_loader_extra_config (EngineArgs.create_load_config), so the
        # TensorizerConfig fields have to be passed flat.
        "model_loader_extra_config": {
            "tensorizer_uri": tensorizer_uri(bucket, model),
            # tensorizer's built-in default endpoint is CoreWeave's object store
            "s3_endpoint": f"https://s3.{region or 'us-east-1'}.amazonaws.com",
            "num_readers": 8,
        },
    }


class ModelConfig(TypedDict):
    repo: str
    llm_kwargs: dict[str, Any]


def model_config(model: Model) -> ModelConfig:
    match model:
        case "llama_guard":
            return {
                "repo": "meta-llama/Llama-Guard-3-8B",
                "llm_kwargs": {
                    "max_model_len": 4096,
                    "quantization": "fp8_per_tensor",
                },
            }
        case "shieldgemma":
            return {
                "repo": "google/shieldgemma-9b",
                "llm_kwargs": {
                    "max_model_len": 4096,
                    "quantization": "fp8_per_tensor",
                    "gpu_memory_utilization": 0.85,
                },
            }
        case "granite_guardian":
            return {
                "repo": "ibm-granite/granite-guardian-3.3-8b",
                "llm_kwargs": {
                    "max_model_len": 4096,
                    "quantization": "fp8_per_tensor",
                },
            }
        case "qwen_guard":
            return {
                "repo": "Qwen/Qwen3Guard-Gen-8B",
                "llm_kwargs": {
                    "max_model_len": 4096,
                    "quantization": "fp8_per_tensor",
                },
            }
        case "qwen3_4b_2507":
            return {
                "repo": "Qwen/Qwen3-4B-Instruct-2507",
                "llm_kwargs": {
                    "max_model_len": 8192,
                    "quantization": "fp8_per_tensor",
                    "disable_log_stats": False,
                    "max_num_seqs": 512,
                },
            }
