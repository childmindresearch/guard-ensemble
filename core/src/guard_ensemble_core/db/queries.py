import logging
import random
import time
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict

from boto3.dynamodb.conditions import ConditionBase, Key
from guard_ensemble_core.db import config, helpers
from guard_ensemble_core.db import entities as S
from guard_ensemble_core.types import Tier

if TYPE_CHECKING:
    from types_boto3_dynamodb.service_resource import Table


logger = logging.getLogger(__name__)


def _chunks[T](xs: list[T], n: int):
    for i in range(0, len(xs), n):
        yield xs[i : i + n]


def select_sources(keys: list[str], table: Table) -> dict[str, S.Source]:
    client = table.meta.client

    unique_keys = list(dict.fromkeys(keys))  # dedupe, keep order
    found: dict[str, S.Source] = {}

    for chunk in _chunks(unique_keys, config.BATCH_GET_MAX_KEYS):
        request: dict = {table.name: {"Keys": [helpers.source_key(k) for k in chunk]}}
        attempt = 0
        while request:
            resp = client.batch_get_item(RequestItems=request)
            for item in resp.get("Responses", {}).get(table.name, []):
                src = S.Source.model_validate(item)
                found[src.key] = src

            request = resp.get("UnprocessedKeys") or {}
            if request:
                attempt += 1
                if attempt > config.BATCH_GET_MAX_RETRIES:
                    n = len(request[table.name]["Keys"])
                    raise RuntimeError(
                        f"select_sources: {n} keys still unprocessed after "
                        f"{config.BATCH_GET_MAX_RETRIES} retries"
                    )
                delay = min(2**attempt, 20) * random.uniform(0.5, 1.0)
                logger.warning(
                    "select_sources: %d unprocessed keys, retry %d in %.1fs",
                    len(request[table.name]["Keys"]),
                    attempt,
                    delay,
                )
                time.sleep(delay)

    logger.info(
        "select_sources: %d keys requested, %d found", len(unique_keys), len(found)
    )
    return found


class TierQuery(TypedDict):
    IndexName: str
    KeyConditionExpression: ConditionBase
    ExclusiveStartKey: NotRequired[dict[str, Any]]


def assessments_by_tier(tier: Tier, table: Table) -> list[S.Assessment]:
    entry_tier = tier.name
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
                S.Assessment.model_validate({**item, "entry_tier": entry_tier})
                for item in items
                if (entry_tier := Tier.__members__.get(item.get("entry_tier") or ""))
            ]
        kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]


def risk_assessments(table: Table) -> list[S.Assessment]:
    red_as = assessments_by_tier(Tier.red, table)
    yellow_as = assessments_by_tier(Tier.yellow, table)
    return red_as + yellow_as
