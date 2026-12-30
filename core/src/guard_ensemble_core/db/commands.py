from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import structlog
from botocore.exceptions import ClientError

from guard_ensemble_core import util
from guard_ensemble_core.db import entities as S
from guard_ensemble_core.db import lib as db_lib

if TYPE_CHECKING:
    from types_boto3_dynamodb.service_resource import Table

logger = structlog.stdlib.get_logger()

## Markers


def put_last_modified_marker(
    table: Table, marker: S.LastModifiedMarker, source: S.SourceName = "mirror"
):
    db_key = db_lib.last_modified_marker_key(source)
    item = db_lib.unpack_entity(marker, db_key)
    table.put_item(Item=item)


## Sources


def put_sources(table: Table, sources: list[S.Source], overwrite: bool = False) -> int:
    written = 0
    for src in sources:
        kwargs: dict[str, Any] = {}
        if overwrite is False:
            kwargs["ConditionExpression"] = (
                "attribute_not_exists(etag) OR etag <> :etag "
                "OR #s IN (:failed, :incomplete)"
            )
            kwargs["ExpressionAttributeNames"] = {"#s": "status"}
            kwargs["ExpressionAttributeValues"] = {
                ":etag": src.etag,
                ":failed": "failed",
                ":incomplete": "incomplete",
            }
        try:
            db_keys = db_lib.source_key(src.source, src.key)
            item = db_lib.unpack_entity(src, db_keys, item_kind="source")
            table.put_item(Item=item, **kwargs)
            written += 1
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "ConditionalCheckFailedException":
                raise
            logger.info(
                "DB_PUT_DISMISSED",
                message="Source already exists for ETag",
                type="Source",
                source=src.source,
                key=src.key,
                etag=src.etag,
            )

    logger.info(
        "DB_PUTS_COMPLETED",
        message="Entities recorded to database",
        type="Source",
        num_listed=len(sources),
        num_written=written,
    )

    return written


## Assessment Items


def put_assessments(table: Table, entities: Sequence[S.AnyAssessment]) -> int:
    n = 0
    for a in entities:
        try:
            table.put_item(
                Item=db_lib.unpack_entity(a, {"pk": a.pk, "sk": a.sk}),
                ConditionExpression=(
                    "attribute_not_exists(assessed_at) OR assessed_at <= :assessed_at"
                ),
                ExpressionAttributeValues={":assessed_at": util.iso_utc(a.assessed_at)},
            )
            n += 1
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "ConditionalCheckFailedException":
                raise

            logger.warning(
                "DB_PUT_FAILED",
                message="Newer Assessment exists for item",
                type="Assessment",
                source_name=a.source_name,
                pk=a.pk,
                sk=a.sk,
            )

    logger.info(
        "DB_PUTS_COMPLETED",
        message="Entities recorded to database",
        type="Assessment",
        num_listed=len(entities),
        num_written=n,
    )

    return n


## Oversized Items


def put_oversized(table: Table, entities: Sequence[S.AnyOversized]) -> int:
    n = 0
    for item in entities:
        try:
            table.put_item(
                Item=db_lib.unpack_entity(
                    item, {"pk": item.pk, "sk": item.sk}, item_kind="oversized"
                ),
                ConditionExpression=(
                    "attribute_not_exists(flagged_at) OR flagged_at <= :flagged_at"
                ),
                ExpressionAttributeValues={
                    ":flagged_at": util.iso_utc(item.flagged_at)
                },
            )
            n += 1
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "ConditionalCheckFailedException":
                raise

            logger.warning(
                "DB_PUT_FAILED",
                message="Newer Oversized item exists",
                type="Oversized",
                source_name=item.source_name,
                pk=item.pk,
                sk=item.sk,
            )

    logger.info(
        "DB_PUTS_COMPLETED",
        message="Entities recorded to database",
        type="Oversized",
        num_listed=len(entities),
        num_written=n,
    )

    return n


## Runs


def put_run(table: Table, run: S.Run) -> None:
    table.put_item(
        Item=db_lib.unpack_entity(
            run, db_lib.run_key(run.run_id, run.started_at), item_kind="run"
        )
    )

    logger.info(
        "DB_PUT_COMPLETED",
        message="Entity recorded to database",
        type="Run",
        id=run.run_id,
        started_at=util.iso_utc(run.started_at),
    )


## Supersede Assessments (TBD)

# def supersede_assessments(
#     entry_ids: list[int],
#     reason: str,
#     run_ctx: RunCtx,
#     table: Table | None = None,
# ) -> int:
#     table = table or get_table()
#     now = iso_utc(datetime.now(UTC))
#     n = 0
#     for entry_id in entry_ids:
#         resp = table.query(
#             IndexName=ENTRY_GSI,
#             KeyConditionExpression="mirror_entry_id = :id",
#             ExpressionAttributeValues={":id": entry_id},
#         )
#         for key in resp.get("Items", []):
#             table.update_item(
#                 Key={"pk": key["pk"], "sk": key["sk"]},
#                 UpdateExpression=(
#                     "SET #s = :sup, superseded_at = :at, superseded_reason = :why, "
#                     "superseded_by_run = :run"
#                 ),
#                 ConditionExpression="#s <> :sup",
#                 ExpressionAttributeNames={"#s": "status"},
#                 ExpressionAttributeValues={
#                     ":sup": "superseded",
#                     ":at": now,
#                     ":why": reason,
#                     ":run": run_ctx.run_id,
#                 },
#             )
#             n += 1
#     return n
