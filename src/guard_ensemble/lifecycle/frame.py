from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

import polars as pl
from guard_ensemble_core.db import entities as S
from guard_ensemble_core.types import (
    DomainResult,
    GateScore,
    GraniteGuardian,
    GuardVerdicts,
    LlamaGuard,
    QwenGuard,
    ShieldGemma,
    Tier,
)

## Rows


@dataclass(frozen=True)
class RowId:
    key: str
    loc: str = ""


@dataclass(frozen=True)
class Row:
    id: RowId
    text: str
    age: int | None = None
    entry_date: datetime | None = None


ROW_SCHEMA = {
    "_id": pl.Struct({"key": pl.String, "loc": pl.String}),
    "text": pl.String,
    "age": pl.Int64,
    "entry_date": pl.Datetime("us"),
}


def build(rows: list[Row]) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "_id": asdict(r.id),
                "text": r.text,
                "age": r.age,
                "entry_date": r.entry_date,
            }
            for r in rows
        ],
        schema=ROW_SCHEMA,
    )


## Verdicts


@dataclass(frozen=True)
class DomainVerdict:
    results: Mapping[str, S.AssessmentDomain]
    incomplete: bool
    errors: tuple[str, ...]
    tier: Tier
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class Verdicts:
    guards: GuardVerdicts
    domain: DomainVerdict | None


def _ran(row: Mapping[str, Any], model: str) -> bool:
    return bool(row.get(f"{model}_success", False))


def _strs(value: Any) -> list[str]:
    if isinstance(value, list):
        return value
    return [c for c in (value or "").split(",") if c]


def _guards(row: Mapping[str, Any]) -> GuardVerdicts:
    policies = {
        k.removeprefix("shieldgemma_").removesuffix("_flagged"): bool(v)
        for k, v in row.items()
        if k.startswith("shieldgemma_") and k.endswith("_flagged")
    }
    return GuardVerdicts(
        llama_guard=LlamaGuard(
            flagged=bool(row.get("llama_guard_flagged")),
            categories=_strs(row.get("llama_guard_unsafe_categories")),
        )
        if _ran(row, "llama_guard")
        else None,
        shieldgemma=ShieldGemma(flagged=any(policies.values()), policies=policies)
        if _ran(row, "shieldgemma")
        else None,
        granite_guardian=GraniteGuardian(
            flagged=bool(row.get("granite_guardian_flagged"))
        )
        if _ran(row, "granite_guardian")
        else None,
        qwen_guard=QwenGuard(
            flagged=bool(row.get("qwen_guard_flagged")),
            label=row.get("qwen_guard_label"),
            categories=_strs(row.get("qwen_guard_categories")),
        )
        if _ran(row, "qwen_guard")
        else None,
    )


def _assessment_domain(
    result: DomainResult, gate: GateScore | None, effective_tier: str | None
) -> S.AssessmentDomain:
    return S.AssessmentDomain.model_validate({
        **result.model_dump(),
        "effective_tier": effective_tier,
        "gate": gate,
    })


def _domain(row: Mapping[str, Any]) -> DomainVerdict | None:
    if not _ran(row, "domain") or row.get("entry_tier") is None:
        return None
    results = {
        k: DomainResult.model_validate(v)
        for k, v in (row.get("domain_results") or {}).items()
    }
    gates = {
        k: GateScore.model_validate(v)
        for k, v in (row.get("gate_scores") or {}).items()
    }
    effective = row.get("domain_tiers") or {}
    return DomainVerdict(
        results={
            name: _assessment_domain(result, gates.get(name), effective.get(name))
            for name, result in results.items()
        },
        incomplete=bool(row.get("domain_incomplete")),
        errors=tuple(
            e for e in (row.get("custom_prompt_errors") or "").split(";") if e
        ),
        tier=Tier[row["entry_tier"]],
        reasons=tuple(row.get("entry_reasons") or ()),
    )


def verdicts(combined_df: pl.DataFrame) -> dict[RowId, Verdicts]:
    return {
        RowId(**row["_id"]): Verdicts(_guards(row), _domain(row))
        for row in combined_df.iter_rows(named=True)
    }
