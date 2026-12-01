from typing import Any, TypedDict

import polars as pl

from guard_ensemble.domains import tiers
from guard_ensemble.domains.config import RED_RAISE
from guard_ensemble.domains.types import DomainResult, Tier


def parse_tier(k: str | None) -> Tier | None:
    return Tier.__members__.get(k) if k is not None else None


def raised_red(result: DomainResult) -> bool:
    return (result.get("tier_probs") or {}).get("red", 0) >= RED_RAISE


def domain_tier(result: DomainResult) -> Tier | None:
    tier = parse_tier(result.get("tier"))
    raisable = result.get("scored") and tier in {Tier.green, Tier.yellow}
    return Tier.red if raisable and raised_red(result) >= RED_RAISE else tier


class EntryTier(TypedDict):
    entry_tier: str
    entry_reasons: list[str]


ENTRY_TIER_SCHEMA = {
    "entry_tier": pl.String,
    "entry_reasons": pl.List(pl.String),
}


def entry_tier(row: dict[str, Any]) -> EntryTier:
    """The entry's final tier, the reasons for it, and the yellow concerns."""
    results: dict[str, DomainResult] = row["domain_results"]
    domain_tiers = {domain: domain_tier(result) for domain, result in results.items()}
    raised_reasons = [
        f"red_probability:{domain}"
        for domain, tier in domain_tiers.items()
        if tier == "red" and tier != results[domain]["tier"]
    ]
    flags = frozenset(
        flag for result in results.values() for flag in result.get("flags") or []
    )

    maximum = tiers._maximum(domain_tiers)
    escalation = tiers._escalate(maximum.tier, flags, domain_tiers)
    minimum = tiers._minimum(row.get("age"), flags)
    incomplete = bool(row.get("domain_incomplete")) or maximum.incomplete
    unknown = tiers._unknown_floor(incomplete)
    final = tiers.floor_tier(
        maximum.tier,
        escalation.tier,
        minimum.tier,
        unknown.tier,
        escalation.reasons,
        minimum.reasons,
        unknown.reasons,
    )
    reasons = raised_reasons + final.reasons
    return {
        "entry_tier": final.tier.name,
        "entry_reasons": reasons,
    }


def with_entry_tier(df: pl.DataFrame) -> pl.DataFrame:
    rows = [entry_tier(row) for row in df.iter_rows(named=True)]
    return df.hstack(pl.from_dicts(rows, schema=ENTRY_TIER_SCHEMA))
