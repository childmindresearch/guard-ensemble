import os
from datetime import UTC, datetime
from enum import IntEnum
from functools import cache
from typing import TYPE_CHECKING, Annotated, Any, Literal, NotRequired, TypedDict

import boto3
from boto3.dynamodb.conditions import ConditionBase, Key
from pydantic import BaseModel, ConfigDict, PlainSerializer

if TYPE_CHECKING:
    from types_boto3_dynamodb.service_resource import DynamoDBServiceResource, Table

TABLE_NAME = os.getenv("GUARD_ENSEMBLE_TABLE")


SOURCE_PK_PREFIX = "MIRROR_OBJECT#"
SOURCE_SK = "META"
RUN_PK_PREFIX = "RUN#"
RUN_SK_PREFIX = "STARTED_AT#"
ASSESSMENT_PK_PREFIX = "PARTICIPANT#"
ASSESSMENT_SK_PREFIX = "ENTRY#"

SCHEMA_VERSION = 1

## Client


def create_dynamodb() -> DynamoDBServiceResource:
    return boto3.resource("dynamodb", region_name="us-east-1")


@cache
def get_table(dynamodb: DynamoDBServiceResource | None = None) -> Table:
    if not TABLE_NAME:
        raise RuntimeError("GUARD_ENSEMBLE_TABLE environment variable is unset")
    return (dynamodb or create_dynamodb()).Table(TABLE_NAME)


def iso_utc(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


## Types


class Tier(IntEnum):
    green = 0
    yellow = 1
    red = 2


TierName = Annotated[Tier, PlainSerializer(lambda t: t.name, return_type=str)]

## Models


def assessment_pk(participant_code: str) -> str:
    return f"{ASSESSMENT_PK_PREFIX}{participant_code}"


def assessment_sk(entry_date: datetime, entry_id: int) -> str:
    return f"{ASSESSMENT_SK_PREFIX}{iso_utc(entry_date)}#{entry_id}"


type AssessmentStatus = Literal["complete", "partial", "superseded"]


class Assessment(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    schema_version: int = SCHEMA_VERSION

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
    guards: dict[str, dict[str, Any]]
    domains: dict[str, dict[str, Any]]
    domain_incomplete: bool
    domain_errors: list[str]

    @property
    def pk(self) -> str:
        return assessment_pk(self.participant_code)

    @property
    def sk(self) -> str:
        return assessment_sk(self.mirror_entry_date, self.mirror_entry_id)


class TierQuery(TypedDict):
    IndexName: str
    KeyConditionExpression: ConditionBase
    ExclusiveStartKey: NotRequired[dict[str, Any]]


def assessments_by_tier(tier: Tier, table: Table | None = None) -> list[Assessment]:
    entry_tier = tier.name
    table = table or get_table()
    items: list[dict[str, Any]] = []

    kwargs: TierQuery = {
        "IndexName": "tier-gsi",
        "KeyConditionExpression": Key("entry_tier").eq(entry_tier),
    }
    while True:
        page = table.query(**kwargs)
        items.extend(page["Items"])
        if "LastEvaluatedKey" not in page:
            return [
                Assessment.model_validate({**item, "entry_tier": entry_tier})
                for item in items
                if (entry_tier := Tier.__members__.get(item.get("entry_tier") or ""))
                is not None
            ]
        kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]


def risk_assessments(table: Table | None = None) -> list[Assessment]:
    table = table or get_table()
    red_as = assessments_by_tier(Tier.red, table)
    yellow_as = assessments_by_tier(Tier.yellow, table)
    return red_as + yellow_as
