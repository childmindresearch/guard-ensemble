import sys
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import structlog
from guard_ensemble_core.db import client as db_client
from guard_ensemble_core.db import commands as db_commands
from guard_ensemble_core.db import entities as S
from guard_ensemble_core.db import queries as db_queries

from guard_ensemble import derive, dispatch, env
from guard_ensemble import entry as E
from guard_ensemble.entry import Entry, Fetched, State
from guard_ensemble.sources import mirror
from guard_ensemble.sources.mirror import MirrorMetadata

if TYPE_CHECKING:
    from types_boto3_dynamodb.service_resource import Table
    from types_boto3_s3 import S3Client

logger = structlog.stdlib.get_logger()


## List


def list_entries(
    table: Table, listing: list[MirrorMetadata], init_all: bool = False
) -> list[Entry]:
    unresolved = {
        **db_queries.sources_by_status(table, "failed"),
        **db_queries.sources_by_status(table, "incomplete"),
    }
    lookup = [m.key for m in listing if m.key not in unresolved]
    sources = {**unresolved, **db_queries.sources_by_keys(table, lookup)}
    return [E.listed(m, sources.get(m.key), init_all) for m in listing]


## Fetch


def fetch_state(
    s3_client: S3Client, meta: MirrorMetadata, research_id: int, bucket: str
) -> State:
    reason = E.skip_reason(meta)
    if reason is not None:
        return E.Skipped(reason)
    body = mirror.fetch_entry(s3_client, meta, bucket=bucket)
    if body is None:
        return E.Invalid("body")
    return E.fetched(body, research_id)


def fetch(
    entries: list[Entry], research_id: int, bucket: str = env.MIRROR_DATA_BUCKET
) -> list[Entry]:
    s3_client = mirror.create_s3_client()
    out = [
        E.with_state(e, fetch_state(s3_client, e.meta, research_id, bucket))
        if e.pending
        else e
        for e in entries
    ]

    logger.info(
        "MIRROR_FETCH_COMPLETED",
        message="Fetched objects from Mirror data bucket",
        num_pending=sum(e.pending for e in out),
        num_fetched=sum(isinstance(e.state, Fetched) for e in out),
    )

    return out


## Run


def complete_run(table: Table, ctx: S.RunCtx, counts: S.RunCounts) -> S.Run:
    run_record = derive.to_run(ctx, counts)
    db_commands.put_run(table, run_record)

    logger.info(
        "RUN_COMPLETED",
        message="Run completed",
        run_id=ctx.run_id,
        counts=counts.model_dump(),
    )

    return run_record


def run(*, rebuild: bool = False) -> S.Run:
    ctx = derive.create_run_ctx()

    logger.info("RUN_STARTED", message="Run started", run_id=ctx.run_id)

    table = db_client.get_table(env.TABLE_NAME)

    last_modified_marker = db_queries.get_last_modified_marker(table)
    listing = mirror.pull_listing(since=last_modified_marker.value)

    entries = list_entries(table, listing, init_all=rebuild)

    if not any(e.pending for e in entries):
        return complete_run(table, ctx, derive.run_counts(entries))

    entries = fetch(entries, env.MIRROR_RESEARCH_ID)

    if any(isinstance(e.state, Fetched) for e in entries):
        combined_df = dispatch.run_all(E.to_frame(entries), ctx)
        entries = E.assess(entries, combined_df)

    now = datetime.now(UTC)
    sources = derive.sources(entries, ctx, now)
    db_commands.put_sources(table, sources, overwrite=rebuild)

    assessments = derive.assessments(entries, ctx, env.MIRROR_RESEARCH_ID)
    n_written = db_commands.put_assessments(table, assessments)

    run_record = complete_run(
        table, ctx, derive.run_counts(entries, n_written=n_written)
    )

    if derive.domain_failed(entries):
        logger.critical(
            "DOMAIN_MODEL_FAILED",
            message="Domain model task failed",
            run_id=ctx.run_id,
        )
        sys.exit(1)

    newest_entry = max(entries, key=lambda e: e.meta.last_modified)
    next_marker = S.LastModifiedMarker(
        value=newest_entry.meta.last_modified, updated_at=datetime.now(UTC)
    )

    db_commands.put_last_modified_marker(table, next_marker)

    return run_record
