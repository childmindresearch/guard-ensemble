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

GUARD_KEYS: tuple[Guard, ...] = get_args(Guard)

MODEL_KEYS: tuple[Model, ...] = (*GUARD_KEYS, *get_args(Domain))

LoadFormat = Literal["safetensors", "tensorizer"]

MODELS_PREFIX = "models"
TENSORIZED_PREFIX = "tensorized"

HF_ALLOW_PATTERNS = ["*.json", "*.safetensors", "*.jinja"]


def load_format() -> LoadFormat:
    fmt = os.environ.get("GUARD_ENSEMBLE_LOAD_FORMAT", "safetensors")
    if fmt not in get_args(LoadFormat):
        raise ValueError(f"GUARD_ENSEMBLE_LOAD_FORMAT: unsupported value {fmt!r}")
    return cast(LoadFormat, fmt)


def model_uri(bucket: str, model: Model) -> str:
    return f"s3://{bucket}/{MODELS_PREFIX}/{model}/"


def tensorizer_uri(bucket: str, model: Model) -> str:
    return f"s3://{bucket}/{TENSORIZED_PREFIX}/{model}/model.tensors"


def loader_kwargs(model: Model) -> dict[str, Any]:
    if load_format() != "tensorizer":
        return {}
    bucket = os.environ["MODEL_CACHE_BUCKET"]
    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    return {
        "load_format": "tensorizer",
        "model_loader_extra_config": {
            "tensorizer_uri": tensorizer_uri(bucket, model),
            "s3_endpoint": f"https://s3.{region or 'us-east-1'}.amazonaws.com",
            "num_readers": 32,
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
                    "max_num_seqs": 512,
                },
            }
        case "shieldgemma":
            return {
                "repo": "google/shieldgemma-9b",
                "llm_kwargs": {
                    "max_model_len": 4096,
                    "quantization": "fp8_per_tensor",
                    "max_num_seqs": 512,
                },
            }
        case "granite_guardian":
            return {
                "repo": "ibm-granite/granite-guardian-3.3-8b",
                "llm_kwargs": {
                    "max_model_len": 4096,
                    "quantization": "fp8_per_tensor",
                    "max_num_seqs": 512,
                },
            }
        case "qwen_guard":
            return {
                "repo": "Qwen/Qwen3Guard-Gen-8B",
                "llm_kwargs": {
                    "max_model_len": 4096,
                    "quantization": "fp8_per_tensor",
                    "max_num_seqs": 512,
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
