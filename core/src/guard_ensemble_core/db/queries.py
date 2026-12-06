import json
import random
import time
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict

import structlog
from boto3.dynamodb.conditions import ConditionBase, Key
from pydantic import ValidationError

from guard_ensemble_core.db import config as db_conf
from guard_ensemble_core.db import entities as S
from guard_ensemble_core.db import lib as db_lib
from guard_ensemble_core.types import Tier

if TYPE_CHECKING:
    from types_boto3_dynamodb.service_resource import Table


logger = structlog.stdlib.get_logger()


# Markers ----------------------------------------------------------------------


def get_last_modified_marker(table: Table) -> S.LastModifiedMarker:
    key = {"pk": db_conf.LAST_MODIFIED_MARKER_PK, "sk": "META"}
    item = table.get_item(Key=key).get("Item", {})
    return S.LastModifiedMarker.model_validate(item)


# Sources ----------------------------------------------------------------------


def sources_by_keys(table: Table, keys: list[str]) -> dict[str, S.Source]:
    client = table.meta.client

    invalid = 0
    unique_keys = list(dict.fromkeys(keys))
    found: dict[str, S.Source] = {}

    for chunk in db_lib.chunk(unique_keys, db_conf.BATCH_GET_MAX_KEYS):
        request: dict = {table.name: {"Keys": [db_lib.source_key(k) for k in chunk]}}
        attempt = 0
        while request:
            resp = client.batch_get_item(RequestItems=request)
            for item in resp.get("Responses", {}).get(table.name, []):
                try:
                    src = S.Source.model_validate(item)
                except ValidationError as e:
                    logger.error(
                        "DB_VALIDATION_FAILED",
                        message="Invalid entity returned from database",
                        model="Source",
                        errors=json.loads(
                            e.json(include_url=False, include_input=False)
                        ),
                    )
                    invalid += 1
                    continue
                found[src.key] = src

            request = resp.get("UnprocessedKeys") or {}
            if request:
                attempt += 1
                if attempt > db_conf.BATCH_GET_MAX_RETRIES:
                    n = len(request[table.name]["Keys"])
                    raise RuntimeError(
                        f"select_sources: {n} keys still unprocessed after "
                        f"{db_conf.BATCH_GET_MAX_RETRIES} retries"
                    )
                delay = min(2**attempt, 20) * random.uniform(0.5, 1.0)
                logger.warning(
                    "DB_KEYS_UNPROCESSED",
                    method="guard_ensemble_core.db.queries.select_sources",
                    num_unprocessed=len(request[table.name]["Keys"]),
                    attempt=attempt,
                    delay=delay,
                )
                time.sleep(delay)

    logger.info(
        "DB_BATCH_GET_COMPLETED",
        model="Source",
        num_requested=len(unique_keys),
        num_found=len(found),
        num_invalid=invalid,
    )

    return found


def sources_by_status(table: Table, status: S.SourceStatus) -> dict[str, S.Source]:
    items: list[dict[str, Any]] = []

    status_cond = Key("status").eq(status)
    kind_cond = Key("item_kind").eq("source")

    kwargs: TierQuery = {
        "IndexName": "status-gsi",
        "KeyConditionExpression": status_cond & kind_cond,
    }
    while True:
        page = table.query(**kwargs)
        items.extend(page["Items"])
        if "LastEvaluatedKey" not in page:
            sources: list[S.Source] = []
            for item in items:
                try:
                    sources.append(S.Source.model_validate(item))
                except ValidationError as e:
                    logger.error(
                        "DB_VALIDATION_FAILED",
                        message="Invalid entity returned from database",
                        model="Source",
                        errors=json.loads(
                            e.json(include_url=False, include_input=False)
                        ),
                    )
                    continue
            return {source.key: source for source in sources}
        kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]


# Assessments ------------------------------------------------------------------


class TierQuery(TypedDict):
    IndexName: str
    KeyConditionExpression: ConditionBase
    ExclusiveStartKey: NotRequired[dict[str, Any]]


def assessments_by_tier(table: Table, tier: Tier) -> list[S.Assessment]:
    entry_tier = tier.name
    items: list[dict[str, Any]] = []

    tier_cond = Key("entry_tier").eq(entry_tier)
    sk_cond = Key("sk").begins_with(db_conf.ASSESSMENT_SK_PREFIX)

    kwargs: TierQuery = {
        "IndexName": "tier-gsi",
        "KeyConditionExpression": tier_cond & sk_cond,
    }
    while True:
        page = table.query(**kwargs)
        items.extend(page["Items"])
        if "LastEvaluatedKey" not in page:
            return [
                S.Assessment.model_validate({**item, "entry_tier": entry_tier})
                for item in items
                if (entry_tier := Tier.__members__.get(item.get("entry_tier") or ""))
            ]
        kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]


def risk_assessments(table: Table) -> list[S.Assessment]:
    red_as = assessments_by_tier(table, Tier.red)
    yellow_as = assessments_by_tier(table, Tier.yellow)
    return red_as + yellow_as
