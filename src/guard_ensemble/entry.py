from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

import polars as pl
from guard_ensemble_core.db import entities as S
from guard_ensemble_core.types import DomainResult, GateScore, Tier

from guard_ensemble.llm.catalog import Guard
from guard_ensemble.sources import mirror
from guard_ensemble.sources.mirror import (
    TEXT_ENTRY_TYPES,
    MirrorEntry,
    MirrorMetadata,
    MirrorObject,
)

## Diff


type Diff = Literal["new", "changed", "retry", "clean"]


def classify(prev: S.Source | None, meta: MirrorMetadata, init_all: bool) -> Diff:
    if prev is None:
        return "new"
    if prev.etag != meta.etag:
        return "changed"
    if prev.unresolved or init_all:
        return "retry"
    return "clean"


## Model verdicts


@dataclass(frozen=True)
class LlamaGuard:
    flagged: bool | None
    categories: tuple[str, ...]


@dataclass(frozen=True)
class ShieldGemma:
    policies: Mapping[str, bool | None]

    @property
    def flagged(self) -> bool | None:
        return any(self.policies.values()) or None


@dataclass(frozen=True)
class GraniteGuardian:
    flagged: bool | None


@dataclass(frozen=True)
class QwenGuard:
    flagged: bool | None
    label: str | None
    categories: tuple[str, ...]


type GuardVerdict = LlamaGuard | ShieldGemma | GraniteGuardian | QwenGuard


@dataclass(frozen=True)
class DomainVerdict:
    results: Mapping[str, DomainResult]
    gate_scores: Mapping[str, GateScore]
    incomplete: bool
    errors: tuple[str, ...]
    tier: Tier
    reasons: tuple[str, ...]


## State


@dataclass(frozen=True)
class Unchanged:
    """Diff showed no changes"""


@dataclass(frozen=True)
class Listed:
    """Listed in bucket ot yet fetched."""


@dataclass(frozen=True)
class Skipped:
    reason: Literal["entry_type", "not_in_study"]


@dataclass(frozen=True)
class Invalid:
    reason: Literal["body", "text"]


@dataclass(frozen=True)
class Fetched:
    entry: MirrorEntry
    participant_code: str | None


@dataclass(frozen=True)
class Assessed:
    entry: MirrorEntry
    participant_code: str | None
    guards: Mapping[Guard, GuardVerdict | None]  # None: that guard model failed
    domain: DomainVerdict | None  # None: the domain model failed


type State = Unchanged | Listed | Skipped | Invalid | Fetched | Assessed


## Entry


@dataclass(frozen=True)
class Entry:
    meta: MirrorMetadata
    prev: S.Source | None
    diff: Diff
    state: State

    @property
    def key(self) -> str:
        return self.meta.key

    @property
    def pending(self) -> bool:
        return self.diff != "clean"


def listed(meta: MirrorMetadata, prev: S.Source | None, init_all: bool) -> Entry:
    diff = classify(prev, meta, init_all)
    return Entry(meta, prev, diff, Unchanged() if diff == "clean" else Listed())


def pending(entries: list[Entry]) -> list[Entry]:
    return [e for e in entries if e.pending]


## Fetch


def participant_code(entry: MirrorEntry, research_id: int) -> str | None:
    for r in entry.user.user_research or []:
        if r.research_id == research_id:
            return r.platform_external_id
    return None


def skip_reason(meta: MirrorMetadata) -> Literal["entry_type"] | None:
    return None if meta.entry_type in TEXT_ENTRY_TYPES else "entry_type"


def fetched(entry: MirrorEntry, research_id: int) -> Skipped | Invalid | Fetched:
    if research_id not in [r.research_id for r in entry.user.user_research or []]:
        return Skipped("not_in_study")
    if not entry.text.strip():
        return Invalid("text")
    return Fetched(entry, participant_code(entry, research_id))


def with_state(e: Entry, state: State) -> Entry:
    return replace(e, state=state)


## Frame boundary


def to_frame(entries: list[Entry]) -> pl.DataFrame:
    objects = [
        MirrorObject(meta=e.meta, entry=e.state.entry)
        for e in entries
        if isinstance(e.state, Fetched)
    ]
    return mirror.frame_objects(objects)


def _ran(row: Mapping[str, Any], model: str) -> bool:
    return bool(row.get(f"{model}_success", False))


def _strs(value: Any) -> tuple[str, ...]:
    if isinstance(value, list):
        return tuple(value)
    return tuple(c for c in (value or "").split(",") if c)


def _guards(row: Mapping[str, Any]) -> dict[Guard, GuardVerdict | None]:
    policies = {
        k.removeprefix("shieldgemma_").removesuffix("_flagged"): v
        for k, v in row.items()
        if k.startswith("shieldgemma_") and k.endswith("_flagged")
    }
    return {
        "llama_guard": LlamaGuard(
            flagged=row.get("llama_guard_flagged"),
            categories=_strs(row.get("llama_guard_unsafe_categories")),
        )
        if _ran(row, "llama_guard")
        else None,
        "shieldgemma": ShieldGemma(policies) if _ran(row, "shieldgemma") else None,
        "granite_guardian": GraniteGuardian(row.get("granite_guardian_flagged"))
        if _ran(row, "granite_guardian")
        else None,
        "qwen_guard": QwenGuard(
            flagged=row.get("qwen_guard_flagged"),
            label=row.get("qwen_guard_label"),
            categories=_strs(row.get("qwen_guard_categories")),
        )
        if _ran(row, "qwen_guard")
        else None,
    }


def _domain(row: Mapping[str, Any]) -> DomainVerdict | None:
    if not _ran(row, "domain") or row.get("entry_tier") is None:
        return None
    results = row.get("domain_results") or {}
    gate_scores = row.get("gate_scores") or {}
    return DomainVerdict(
        results={k: DomainResult.model_validate(v) for k, v in results.items()},
        gate_scores={k: GateScore.model_validate(v) for k, v in gate_scores.items()},
        incomplete=bool(row.get("domain_incomplete")),
        errors=tuple(
            e for e in (row.get("custom_prompt_errors") or "").split(";") if e
        ),
        tier=Tier[row["entry_tier"]],
        reasons=tuple(row.get("entry_reasons") or ()),
    )


def assess(entries: list[Entry], combined_df: pl.DataFrame) -> list[Entry]:
    rows = {row["_meta"]["key"]: row for row in combined_df.iter_rows(named=True)}
    out: list[Entry] = []
    for e in entries:
        row = rows.get(e.key)
        if isinstance(e.state, Fetched) and row is not None:
            state = Assessed(
                e.state.entry, e.state.participant_code, _guards(row), _domain(row)
            )
            out.append(with_state(e, state))
        else:
            out.append(e)
    return out
