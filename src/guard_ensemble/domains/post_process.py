from collections.abc import Mapping
from typing import TypedDict

import polars as pl
from guard_ensemble_core.types import DomainResult, Tier

from guard_ensemble.domains import tiers
from guard_ensemble.domains.config import RED_RAISE


def parse_tier(k: str) -> Tier | None:
    return Tier.__members__.get(k)


def raised_red(result: DomainResult) -> bool:
    return result.tier_probs.get("red", 0) >= RED_RAISE


def domain_tier(result: DomainResult) -> Tier | None:
    """The rated tier, raised to red when a scored green or yellow carried
    P(red) >= RED_RAISE. None when the rating was unparsable."""
    tier = parse_tier(result.tier)
    raisable = result.scored and tier in {Tier.green, Tier.yellow}
    return Tier.red if raisable and raised_red(result) else tier


type EffectiveTiers = Mapping[str, Tier | None]


def effective_tiers(results: Mapping[str, DomainResult]) -> dict[str, Tier | None]:
    return {domain: domain_tier(result) for domain, result in results.items()}


def tier_names(effective: EffectiveTiers) -> dict[str, str | None]:
    return {
        domain: t.name if t is not None else None for domain, t in effective.items()
    }


class EntryTier(TypedDict):
    entry_tier: str
    entry_reasons: list[str]


ENTRY_TIER_SCHEMA = {
    "entry_tier": pl.String,
    "entry_reasons": pl.List(pl.String),
}


def entry_tier(
    effective: EffectiveTiers,
    results: Mapping[str, DomainResult],
    incomplete: bool,
    age: int | None,
) -> EntryTier:
    domain_tiers = dict(effective)
    raised_reasons = [
        f"red_probability:{domain}"
        for domain, tier in domain_tiers.items()
        if tier == Tier.red and results[domain].tier != "red"
    ]
    flags = frozenset(flag for result in results.values() for flag in result.flags)

    maximum = tiers._maximum(domain_tiers)
    escalation = tiers._escalate(maximum.tier, flags, domain_tiers)
    minimum = tiers._minimum(age, flags)
    unknown = tiers._unknown_floor(incomplete or maximum.incomplete)
    final = tiers.floor_tier(
        maximum.tier,
        escalation.tier,
        minimum.tier,
        unknown.tier,
        escalation.reasons,
        minimum.reasons,
        unknown.reasons,
    )
    return {
        "entry_tier": final.tier.name,
        "entry_reasons": raised_reasons + final.reasons,
    }
