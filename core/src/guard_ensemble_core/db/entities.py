from datetime import UTC, datetime
from typing import Annotated, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, PlainSerializer

from guard_ensemble_core import util
from guard_ensemble_core.db import config as db_config
from guard_ensemble_core.types import DomainResult, GateScore, GuardVerdicts, Tier

type DispatchStatus = Literal["success", "incomplete", "failed"]

## Models


def epoch() -> datetime:
    return datetime.fromtimestamp(0, tz=UTC)


class LastModifiedMarker(BaseModel):
    model_config = ConfigDict(extra="ignore")

    value: Optional[datetime] = Field(default_factory=epoch)  # noqa: UP045
    updated_at: Optional[datetime] = Field(default_factory=epoch)  # noqa: UP045


type ItemKind = Literal["run", "source"]

type SourceStatus = Literal[
    "assessed",
    "incomplete",
    "failed",
    "skipped_type",
    "invalid",
    "unlinked",
    "superseded",
    "deleted",
]


class Source(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    key: str
    etag: str
    last_modified: datetime
    source: Literal["mirror", "chat-drop"] = "mirror"
    mirror_entry_id: int | None = Field(alias="_mirror_entry_id", default=None)
    mirror_user_id: int | None = Field(alias="_mirror_user_id", default=None)
    status: SourceStatus
    attempts: int = 1
    run_id: str
    processed_at: datetime
    deleted_at: datetime | None = None

    @property
    def unresolved(self) -> bool:
        return self.status == "failed" or self.status == "incomplete"


class RunCtx(BaseModel):
    run_id: str = Field(default_factory=lambda: str(uuid4()))
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    pipeline_version: str
    prompts_version: str


class RunCounts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_listed: int = 0
    n_new: int = 0
    n_changed: int = 0
    n_deleted: int = 0
    n_fetched: int = 0
    n_invalid: int = 0
    n_unlinked: int = 0
    n_written: int = 0
    n_failed: int = 0
    n_superseded: int = 0
    tier_counts: dict[str, int] = Field(default_factory=dict)
    guard_failures: list[str] = Field(default_factory=list)
    domain_failed: bool = False


class Run(RunCtx, RunCounts):
    model_config = ConfigDict(extra="forbid")

    finished_at: datetime


def assessment_pk(participant_code: str) -> str:
    return f"{db_config.ASSESSMENT_PK_PREFIX}{participant_code}"


def assessment_sk(entry_date: datetime, entry_id: int) -> str:
    return f"{db_config.ASSESSMENT_SK_PREFIX}{util.iso_utc(entry_date)}#{entry_id}"


type AssessmentStatus = Literal["complete", "partial", "superseded"]


def _tier_name(tier: Tier) -> str:
    return tier.name


# Override Pydantic'z serialization of `IntEnum` as `int` in json mode
TierName = Annotated[Tier, PlainSerializer(_tier_name, when_used="json")]


class AssessmentDomain(DomainResult):
    effective_tier: TierName | None = None
    gate: GateScore | None = None


class Assessment(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    schema_version: int = db_config.SCHEMA_VERSION

    # Relation
    participant_code: str

    # Mirror
    mirror_entry_id: int
    mirror_user_id: int
    mirror_research_id: int
    mirror_entry_date: datetime
    mirror_entry_type: str
    mirror_key: str
    mirror_pulled_at: datetime
    mirror_source_etag: str
    mirror_source_last_modified: datetime | None = None
    mirror_flags: dict[str, bool | None]

    # Summary
    entry_tier: TierName
    entry_reasons: list[str]
    any_guard_flagged: bool
    status: AssessmentStatus

    # Run
    run_id: str
    assessed_at: datetime
    pipeline_version: str
    prompts_version: str

    # Detail
    guards: GuardVerdicts
    domains: dict[str, AssessmentDomain] = Field(default_factory=dict)
    domain_incomplete: bool
    domain_errors: list[str]

    @property
    def pk(self) -> str:
        return assessment_pk(self.participant_code)

    @property
    def sk(self) -> str:
        return assessment_sk(self.mirror_entry_date, self.mirror_entry_id)
