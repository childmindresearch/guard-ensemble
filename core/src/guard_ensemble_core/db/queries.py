import random
import time
from collections.abc import Iterable, Iterator
from datetime import datetime
from itertools import batched, islice
from typing import TYPE_CHECKING, Any, Unpack

import structlog
from boto3.dynamodb.conditions import Key

from guard_ensemble_core import util
from guard_ensemble_core.db import config as db_conf
from guard_ensemble_core.db import entities as S
from guard_ensemble_core.db import lib as db_lib
from guard_ensemble_core.types import Tier

if TYPE_CHECKING:
    from types_boto3_dynamodb.service_resource import Table
    from types_boto3_dynamodb.type_defs import (
        QueryInputTableQueryTypeDef,
        ScanInputTableScanTypeDef,
    )

logger = structlog.stdlib.get_logger()


# Iterators --------------------------------------------------------------------


def _scan_items(
    table: Table, **kwargs: Unpack[ScanInputTableScanTypeDef]
) -> Iterator[dict[str, Any]]:
    while True:
        page = table.scan(**kwargs)
        yield from page["Items"]
        if not (lek := page.get("LastEvaluatedKey")):
            return
        kwargs["ExclusiveStartKey"] = lek


def _query_items(
    table: Table, **kwargs: Unpack[QueryInputTableQueryTypeDef]
) -> Iterator[dict[str, Any]]:
    while True:
        page = table.query(**kwargs)
        yield from page["Items"]
        if not (lek := page.get("LastEvaluatedKey")):
            return
        kwargs["ExclusiveStartKey"] = lek


def _batch_get_items(
    table: Table,
    keys: Iterable[dict[str, Any]],
    *,
    projection_expression: str | None = None,
    expression_attribute_names: dict[str, str] | None = None,
) -> Iterator[dict[str, Any]]:
    client = table.meta.client
    max_retries = db_conf.BATCH_GET_MAX_RETRIES

    for chunk in batched(keys, db_conf.BATCH_GET_MAX_KEYS):
        table_req: dict[str, Any] = {"Keys": list(chunk)}
        if projection_expression is not None:
            table_req["ProjectionExpression"] = projection_expression
        if expression_attribute_names is not None:
            table_req["ExpressionAttributeNames"] = expression_attribute_names
        request: dict[str, Any] = {table.name: table_req}
        for attempt in range(1, max_retries + 2):
            resp = client.batch_get_item(RequestItems=request)
            yield from resp.get("Responses", {}).get(table.name, [])

            request = resp.get("UnprocessedKeys") or {}
            if not request:
                break
            n = len(request[table.name]["Keys"])
            if attempt > max_retries:
                raise RuntimeError(
                    f"batch_get_item: {n} keys left unprocessed after {max_retries} retries"
                )
            delay = min(2**attempt, 20) * random.uniform(0.5, 1.0)
            logger.warning(
                "DB_KEYS_UNPROCESSED", num_unprocessed=n, attempt=attempt, delay=delay
            )
            time.sleep(delay)


# Markers ----------------------------------------------------------------------


def get_last_modified_marker(
    table: Table, source: S.SourceName = "mirror"
) -> S.LastModifiedMarker:
    db_key = db_lib.last_modified_marker_key(source)
    item = table.get_item(Key=db_key).get("Item", {})
    return S.LastModifiedMarker.model_validate(item)


# Sources ----------------------------------------------------------------------


type SourceKey = tuple[S.SourceName, str]
type SourceIndex = dict[SourceKey, S.Source]


def sources_by_status(
    table: Table, status: S.SourceStatus
) -> dict[SourceKey, S.Source]:
    status_cond = Key("status").eq(status)
    kind_cond = Key("item_kind").eq("source")
    cond = status_cond & kind_cond

    items = _query_items(table, IndexName="status-gsi", KeyConditionExpression=cond)
    return {(s.source, s.key): s for s in db_lib.validate_all(S.Source, items)}


def sources_by_keys(
    table: Table, keys: Iterable[SourceKey]
) -> dict[SourceKey, S.Source]:
    unique_keys = list(dict.fromkeys(keys))
    db_keys = (db_lib.source_key(source, key) for source, key in unique_keys)
    items = list(_batch_get_items(table, db_keys))
    sources = list(db_lib.validate_all(S.Source, items))

    logger.info(
        "DB_BATCH_GET_COMPLETED",
        type="Source",
        num_requested=len(unique_keys),
        num_found=len(sources),
        num_invalid=len(items) - len(sources),
    )
    return {(s.source, s.key): s for s in sources}


# Assessments ------------------------------------------------------------------


def assessment_digests_by_keys(
    table: Table, keys: Iterable[S.AssessmentKey]
) -> dict[S.AssessmentKey, S.AssessmentDigest]:
    unique_keys = list(dict.fromkeys(keys))
    db_keys = ({"pk": pk, "sk": sk} for pk, sk in unique_keys)
    items = list(
        _batch_get_items(
            table,
            db_keys,
            projection_expression="pk, sk, #s, prompts_version",
            expression_attribute_names={"#s": "status"},
        )
    )
    found = list(db_lib.validate_all(S.AssessmentDigest, items))

    logger.info(
        "DB_BATCH_GET_COMPLETED",
        type="AssessmentDigest",
        num_requested=len(unique_keys),
        num_found=len(found),
        num_invalid=len(items) - len(found),
    )
    return {(a.pk, a.sk): a for a in found}


def _assessments_by_tier(
    table: Table, tier: Tier, *, since: datetime | None = None
) -> list[S.AnyAssessment]:
    cond = Key("entry_tier").eq(tier.name)
    if since:
        cond = cond & Key("assessed_at").gte(util.iso_utc(since))
    items = _query_items(table, IndexName="tier-gsi", KeyConditionExpression=cond)
    return list(
        db_lib.validate_with(S.ANY_ASSESSMENT_ADAPTER, items, type_name="AnyAssessment")
    )


def risk_assessments(
    table: Table, *, since: datetime | None = None
) -> list[S.AnyAssessment]:
    red_as = _assessments_by_tier(table, Tier.red, since=since)
    yellow_as = _assessments_by_tier(table, Tier.yellow, since=since)
    return red_as + yellow_as


def assessments_by_participant_code(
    table: Table, participant_code: str
) -> list[S.AnyAssessment]:
    cond = Key("pk").eq(f"{db_conf.ASSESSMENT_PK_PREFIX}{participant_code}")
    items = _query_items(table, KeyConditionExpression=cond)
    return list(
        db_lib.validate_with(S.ANY_ASSESSMENT_ADAPTER, items, type_name="AnyAssessment")
    )


# Oversized --------------------------------------------------------------------


def oversized_digests_by_keys(
    table: Table, keys: Iterable[S.OversizedKey]
) -> dict[S.OversizedKey, S.OversizedDigest]:
    unique_keys = list(dict.fromkeys(keys))
    db_keys = ({"pk": pk, "sk": sk} for pk, sk in unique_keys)
    items = list(
        _batch_get_items(
            table,
            db_keys,
            projection_expression="pk, sk, max_chars",
        )
    )
    found = list(db_lib.validate_all(S.OversizedDigest, items))

    logger.info(
        "DB_BATCH_GET_COMPLETED",
        type="OversizedDigest",
        num_requested=len(unique_keys),
        num_found=len(found),
        num_invalid=len(items) - len(found),
    )
    return {(o.pk, o.sk): o for o in found}


def oversized_by_participant_code(
    table: Table, participant_code: str
) -> list[S.AnyOversized]:
    cond = Key("pk").eq(S.oversized_pk(participant_code))
    items = _query_items(table, KeyConditionExpression=cond)
    return list(
        db_lib.validate_with(S.ANY_OVERSIZED_ADAPTER, items, type_name="AnyOversized")
    )


def oversized_items(
    table: Table, *, since: datetime | None = None
) -> list[S.AnyOversized]:
    cond = Key("item_kind").eq("oversized")
    if since:
        cond = cond & Key("flagged_at").gte(util.iso_utc(since))
    items = _query_items(
        table,
        IndexName="flagged-kind-gsi",
        KeyConditionExpression=cond,
    )
    return list(
        db_lib.validate_with(S.ANY_OVERSIZED_ADAPTER, items, type_name="AnyOversized")
    )


# Runs -------------------------------------------------------------------------


def runs(table: Table, limit: int = 10) -> list[S.Run]:
    cond = Key("item_kind").eq("run")
    items = _query_items(
        table,
        IndexName="kind-gsi",
        KeyConditionExpression=cond,
        ScanIndexForward=False,
        Limit=limit,
    )
    return list(db_lib.validate_all(S.Run, islice(items, limit)))
