from enum import IntEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict

## Tiers

TIERS = frozenset({"green", "yellow", "red"})
TIER_UNKNOWN = "unknown"

type RatedTier = Literal["green", "yellow", "red", "unknown"]


class Tier(IntEnum):
    green = 0
    yellow = 1
    red = 2

    @classmethod
    def _missing_(cls, value: object) -> Tier | None:
        if isinstance(value, str) and value in cls.__members__:
            return cls[value]
        return None


## Domain stage


def _drop_nulls(value: Any) -> Any:
    """A polars struct round-trip turns a missing key into a null value."""
    if isinstance(value, dict):
        return {k: v for k, v in value.items() if v is not None}
    return value


TierProbs = Annotated[dict[str, float], BeforeValidator(_drop_nulls)]


class GateScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tier_probs: TierProbs
    tier_mass: float


class DomainResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tier: RatedTier
    tier_probs: TierProbs
    confidence: float | None  # P(tier); None if the tier carried no mass
    scored: bool  # False: gated out, rated green with the gate's distribution
    timing: str | None
    flags: list[str]
    criterion: str | None
    quotes: list[str]
