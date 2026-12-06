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


## Guard stage


class LlamaGuard(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    flagged: bool
    categories: list[str]


class ShieldGemma(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    flagged: bool
    policies: dict[str, bool]


class GraniteGuardian(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    flagged: bool


class QwenGuard(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    flagged: bool
    label: str | None = None
    categories: list[str]


type GuardVerdict = LlamaGuard | ShieldGemma | GraniteGuardian | QwenGuard


class GuardVerdicts(BaseModel):
    """One field per guard model. None: that model produced nothing for this
    entry, so the field is absent when persisted."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    llama_guard: LlamaGuard | None = None
    shieldgemma: ShieldGemma | None = None
    granite_guardian: GraniteGuardian | None = None
    qwen_guard: QwenGuard | None = None

    def items(self) -> list[tuple[str, GuardVerdict | None]]:
        return [(name, getattr(self, name)) for name in GuardVerdicts.model_fields]


## Domain stage


def _drop_nulls(value: Any) -> Any:
    """A polars struct round-trip turns a missing key into a null value."""
    if isinstance(value, dict):
        return {k: v for k, v in value.items() if v is not None}
    return value


TierProbs = Annotated[dict[str, float], BeforeValidator(_drop_nulls)]


class GateScore(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tier_probs: TierProbs
    tier_mass: float


class DomainResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tier: RatedTier
    tier_probs: TierProbs
    confidence: float | None = None
    scored: bool
    timing: str | None = None
    flags: list[str]
    criterion: str | None = None
    quotes: list[str]
