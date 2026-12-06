import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import polars as pl
from guard_ensemble_core.db import entities as S

from guard_ensemble.domains import model as domain
from guard_ensemble.domains.prompts import domain_prompts
from guard_ensemble.guards import model as guard
from guard_ensemble.llm.catalog import MODEL_KEYS, Model
from guard_ensemble.util import save_out_jsonl

PROMPTS = domain_prompts()


@dataclass
class DispatchConfig:
    save_raw_out: bool = False


_DISPATCH_CONFIG = DispatchConfig()


def config(*, save_raw_out: bool = False):
    _DISPATCH_CONFIG.save_raw_out = save_raw_out


class ModelDispatch(Protocol):
    def __call__(
        self, df: pl.DataFrame, *, validate: bool = True
    ) -> tuple[pl.DataFrame, pl.DataFrame]: ...


@dataclass(frozen=True)
class ModelSuccess:
    success = True
    tagged_df: pl.DataFrame
    invalid_df: pl.DataFrame


@dataclass(frozen=True)
class ModelFailure:
    success = False
    tagged_df: pl.DataFrame


type ModelResult = ModelSuccess | ModelFailure


def model_dispatch(model: Model) -> ModelDispatch:
    match model:
        case "llama_guard":
            return guard.run_llama_guard
        case "shieldgemma":
            return guard.run_shieldgemma
        case "granite_guardian":
            return guard.run_granite_guardian
        case "qwen_guard":
            return guard.run_qwen_guard
        case "qwen3_4b_2507":
            return lambda df, validate=True: domain.run(df, PROMPTS, validate=validate)


def run_safe(model: Model, df: pl.DataFrame, validate: bool = True) -> ModelResult:
    run = model_dispatch(model)
    try:
        tagged_df, invalid_df = run(df, validate=validate)
        return ModelSuccess(tagged_df, invalid_df)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        tagged_df = df.with_columns(pl.lit(False).alias(f"{model}_success"))
        return ModelFailure(tagged_df)


## Run Suite


def run_safe_out(
    guard: Model,
    df: pl.DataFrame,
    id: str,
    timestamp: str,
    out_dir: Path | None = None,
    validate: bool = True,
) -> ModelResult:
    guard_out = run_safe(guard, df, validate=validate)
    if _DISPATCH_CONFIG.save_raw_out:
        out_status = "success" if guard_out.success else "failure"
        out_stem = f"{timestamp}_ensemble-{id}_{guard}_{out_status}_out"
        save_out_jsonl(guard_out.tagged_df, out_stem, out_dir)
    return guard_out


def run_all(
    df: pl.DataFrame, run_ctx: S.RunCtx, out_dir: Path | None = None
) -> pl.DataFrame:
    """Run every model over the valid rows and return their outputs as one frame.

    Each model contributes a ``*_success`` column. A model that crashed
    contributes only that column, set to False. Rows that fail input validation
    are saved aside and are absent from the result; ``entry.assess`` treats a
    fetched entry with no row as failed.
    """
    valid_df, invalid_df = guard.validate_df(df)

    id = run_ctx.run_id
    ts = run_ctx.started_at.strftime("%Y-%m-%dT%H-%M-%SZ")

    if not invalid_df.is_empty():
        invalid_stem = f"{ts}_ensemble-{id}_pipeline_invalid"
        save_out_jsonl(
            invalid_df.with_columns(data_valid=pl.lit(False)), invalid_stem, out_dir
        )
    if valid_df.is_empty():
        return valid_df

    combined_df = valid_df
    for model in MODEL_KEYS:
        result = run_safe_out(model, valid_df, id, ts, out_dir, validate=False)
        combined_df = combined_df.hstack(
            result.tagged_df.drop(valid_df.columns, strict=False)
        )

    combined_stem = f"{ts}_ensemble-{id}_pipeline_success"
    save_out_jsonl(combined_df, combined_stem, out_dir)

    return combined_df
