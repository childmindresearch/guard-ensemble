from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, Optional
from uuid import uuid4

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    PlainSerializer,
    Tag,
    TypeAdapter,
)

from guard_ensemble_core import util
from guard_ensemble_core.db import config as db_conf
from guard_ensemble_core.types import DomainResult, GateScore, GuardVerdicts, Tier

type DispatchStatus = Literal["success", "incomplete", "failed"]

# Meta -------------------------------------------------------------------------


type ItemKind = Literal["run", "source", "oversized"]


# Marker -----------------------------------------------------------------------


def epoch() -> datetime:
    return datetime.fromtimestamp(0, tz=UTC)


class LastModifiedMarker(BaseModel):
    model_config = ConfigDict(extra="ignore")

    value: Optional[datetime] = Field(default_factory=epoch)  # noqa: UP045
    updated_at: Optional[datetime] = Field(default_factory=epoch)  # noqa: UP045


# Source -----------------------------------------------------------------------


type SourceName = Literal["mirror", "bucket-drop"]

type SourceStatus = Literal[
    "assessed",
    "deduplicated",
    "oversized",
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
    source: SourceName = "mirror"
    status: SourceStatus
    attempts: int = 1
    run_id: str
    processed_at: datetime
    deleted_at: datetime | None = None

    mirror_entry_id: int | None = Field(
        alias="_mirror_entry_id", default=None, deprecated=True
    )
    mirror_user_id: int | None = Field(
        alias="_mirror_user_id", default=None, deprecated=True
    )

    @property
    def unresolved(self) -> bool:
        return self.status == "failed" or self.status == "incomplete"


# Shared Sort Keys -------------------------------------------------------------


def shared_entry_sk(entry_date: datetime, entry_id: int) -> str:
    return f"{db_conf.SHARED_ENTRY_SK_PREFIX}{util.iso_utc(entry_date)}#{entry_id}"


def shared_prompt_sk(timestamp: datetime, service: str, text_sha256: str) -> str:
    return (
        f"{db_conf.SHARED_PROMPT_SK_PREFIX}"
        f"{util.iso_utc(timestamp)}#{service}#{text_sha256[:16]}"
    )


# Assessment --------------------------------------------------------------------


type AssessmentKey = tuple[str, str]


def assessment_pk(participant_code: str) -> str:
    return f"{db_conf.ASSESSMENT_PK_PREFIX}{participant_code}"


type AssessmentStatus = Literal["complete", "partial", "superseded"]


class AssessmentDigest(BaseModel):
    pk: str
    sk: str
    status: AssessmentStatus
    prompts_version: str


def _tier_name(tier: Tier) -> str:
    return tier.name


def _tier_from_name(v: object) -> object:
    return Tier[v] if isinstance(v, str) else v


# Override Pydantic'z de/serialization of `IntEnum` between `int` in json mode
TierName = Annotated[
    Tier,
    BeforeValidator(_tier_from_name),
    PlainSerializer(_tier_name, when_used="json"),
]


class AssessmentDomain(DomainResult):
    effective_tier: TierName | None = None
    gate: GateScore | None = None


class AssessmentBase(BaseModel):
    schema_version: int = db_conf.SCHEMA_VERSION

    participant_code: str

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


class Assessment(AssessmentBase):
    model_config = ConfigDict(populate_by_name=True)

    source_name: Literal["mirror"] = "mirror"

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

    @property
    def pk(self) -> str:
        return assessment_pk(self.participant_code)

    @property
    def sk(self) -> str:
        return shared_entry_sk(self.mirror_entry_date, self.mirror_entry_id)


class PromptAssessment(AssessmentBase):
    model_config = ConfigDict(populate_by_name=True)

    source_name: Literal["bucket-drop"] = "bucket-drop"

    # Prompt
    prompt_study_id: str
    prompt_submission_id: str
    prompt_service: str
    prompt_timestamp: datetime
    prompt_text_sha256: str
    prompt_n_chars: int
    prompt_key: str
    prompt_loc: str
    prompt_source_etag: str
    prompt_source_last_modified: datetime | None = None

    @property
    def pk(self) -> str:
        return assessment_pk(self.participant_code)

    @property
    def sk(self) -> str:
        return shared_prompt_sk(
            self.prompt_timestamp, self.prompt_service, self.prompt_text_sha256
        )


def _assessment_source_name(v: Any) -> str:
    if isinstance(v, Mapping):
        return v.get("source_name") or "mirror"
    return getattr(v, "source_name", None) or "mirror"


type AnyAssessment = Annotated[
    Annotated[Assessment, Tag("mirror")]
    | Annotated[PromptAssessment, Tag("bucket-drop")],
    Discriminator(_assessment_source_name),
]

ANY_ASSESSMENT_ADAPTER: TypeAdapter[AnyAssessment] = TypeAdapter(AnyAssessment)


# Oversized --------------------------------------------------------------------


type OversizedKey = tuple[str, str]


def oversized_pk(participant_code: str) -> str:
    return f"{db_conf.OVERSIZED_PK_PREFIX}{participant_code}"


class OversizedDigest(BaseModel):
    pk: str
    sk: str
    max_chars: int


class OversizedBase(BaseModel):
    schema_version: int = db_conf.SCHEMA_VERSION

    participant_code: str

    # Size
    n_chars: int
    max_chars: int

    # Run
    run_id: str
    flagged_at: datetime
    pipeline_version: str
    prompts_version: str


class OversizedEntry(OversizedBase):
    model_config = ConfigDict(populate_by_name=True)

    source_name: Literal["mirror"] = "mirror"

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

    @property
    def pk(self) -> str:
        return oversized_pk(self.participant_code)

    @property
    def sk(self) -> str:
        return shared_entry_sk(self.mirror_entry_date, self.mirror_entry_id)


class OversizedPrompt(OversizedBase):
    model_config = ConfigDict(populate_by_name=True)

    source_name: Literal["bucket-drop"] = "bucket-drop"

    # Prompt
    prompt_study_id: str
    prompt_submission_id: str
    prompt_service: str
    prompt_timestamp: datetime
    prompt_text_sha256: str
    prompt_key: str
    prompt_loc: str
    prompt_source_etag: str
    prompt_source_last_modified: datetime | None = None

    @property
    def pk(self) -> str:
        return oversized_pk(self.participant_code)

    @property
    def sk(self) -> str:
        return shared_prompt_sk(
            self.prompt_timestamp, self.prompt_service, self.prompt_text_sha256
        )


type AnyOversized = Annotated[
    Annotated[OversizedEntry, Tag("mirror")]
    | Annotated[OversizedPrompt, Tag("bucket-drop")],
    Discriminator(_assessment_source_name),
]

ANY_OVERSIZED_ADAPTER: TypeAdapter[AnyOversized] = TypeAdapter(AnyOversized)


# Run --------------------------------------------------------------------------


class RunCtx(BaseModel):
    run_id: str = Field(default_factory=lambda: str(uuid4()))
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    pipeline_version: str
    prompts_version: str


class SourceRunCounts(BaseModel):
    n_listed: int = 0
    n_fetched: int = 0


class RunCounts(BaseModel):
    n_listed: int = 0
    n_new: int = 0
    n_changed: int = 0
    n_deleted: int = 0
    n_fetched: int = 0
    n_prompts: int = 0
    n_deduplicated: int = 0
    n_oversized: int = 0
    n_invalid: int = 0
    n_unlinked: int = 0
    n_written: int = 0
    n_failed: int = 0
    n_superseded: int = 0
    by_source: dict[SourceName, SourceRunCounts] = Field(default_factory=dict)
    tier_counts: dict[str, int] = Field(default_factory=dict)
    guard_failures: list[str] = Field(default_factory=list)
    domain_failed: bool = False


class Run(RunCtx, RunCounts):
    finished_at: datetime
