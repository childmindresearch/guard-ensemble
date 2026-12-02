from typing import Any, Literal, TypedDict, get_args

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
