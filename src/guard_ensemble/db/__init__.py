import hashlib
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import structlog
from botocore.exceptions import ClientError
from guard_ensemble_core import util
from guard_ensemble_core.db import client as db_client
from guard_ensemble_core.db import entities as S
from guard_ensemble_core.db import lib as db_lib

from guard_ensemble import env
from guard_ensemble.domains.config import PROMPTS_DIR

if TYPE_CHECKING:
    from types_boto3_dynamodb.service_resource import Table

logger = structlog.stdlib.get_logger()


## Versions


def pipeline_version() -> str:
    if v := os.getenv("GUARD_ENSEMBLE_VERSION"):
        return v
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except OSError, subprocess.CalledProcessError:
        return "unknown"


def prompts_version(prompts_dir: Path = PROMPTS_DIR) -> str:
    h = hashlib.sha256()
    for path in sorted(p for p in prompts_dir.rglob("*") if p.is_file()):
        rel = path.relative_to(prompts_dir)
        if rel.parts[0] == "kev":
            continue
        h.update(str(rel).encode())
        h.update(b"\0")
        h.update(path.read_bytes())
    return f"sha256:{h.hexdigest()}"


## Run Item


def create_run_ctx(artifact_uri: str | None = None) -> S.RunCtx:
    return S.RunCtx(
        pipeline_version="dev-alpha-0",
        prompts_version=prompts_version(),
        artifact_uri=artifact_uri,
    )


def to_run(run_ctx: S.RunCtx, counts: S.RunCounts) -> S.Run:
    return S.Run.model_validate({
        **run_ctx.model_dump(),
        "finished_at": datetime.now(UTC),
        **counts.model_dump(),
    })


def put_run(run: S.Run, table: Table | None = None) -> None:
    table = table or db_client.get_table(env.TABLE_NAME)
    table.put_item(
        Item=db_lib.unpack_entity(
            run, db_lib.run_key(run.run_id, run.started_at), item_kind="run"
        )
    )

    logger.info(
        "DB_PUT_COMPLETED",
        message="Entity recorded to database",
        model="Run",
        id=run.run_id,
        started_at=util.iso_utc(run.started_at),
    )


## Source Items


def put_sources(
    sources: list[S.Source], table: Table | None = None, overwrite: bool = False
) -> int:
    table = table or db_client.get_table(env.TABLE_NAME)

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
            db_keys = db_lib.source_key(src.key)
            item = db_lib.unpack_entity(src, db_keys, item_kind="source")
            table.put_item(Item=item, **kwargs)
            written += 1
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "ConditionalCheckFailedException":
                raise
            logger.info(
                "DB_PUT_DISMISSED",
                message="Source already exists for ETag",
                model="Source",
                key=src.key,
                etag=src.etag,
            )

    logger.info(
        "DB_PUTS_COMPLETED",
        message="Entities recorded to database",
        model="Source",
        num_listed=len(sources),
        num_written=written,
    )

    return written


## Assessment Items


def put_assessments(entities: list[S.Assessment], table: Table | None = None) -> int:
    table = table or db_client.get_table(env.TABLE_NAME)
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
                message="Newer Assessment exists for Mirror entry",
                model="Assessment",
                mirror_entry_id=a.mirror_entry_id,
            )

    logger.info(
        "DB_PUTS_COMPLETED",
        message="Entities recorded to database",
        model="Assessment",
        num_listed=len(entities),
        num_written=n,
    )

    return n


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
