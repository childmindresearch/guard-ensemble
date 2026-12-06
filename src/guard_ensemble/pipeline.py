import sys
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import polars as pl
import structlog
from guard_ensemble_core.db import client as db_client
from guard_ensemble_core.db import entities as S
from guard_ensemble_core.db import queries as db_queries
from toolz import groupby

from guard_ensemble import db, dispatch, env
from guard_ensemble.dispatch import ModelSuccess
from guard_ensemble.sources import mirror
from guard_ensemble.sources.mirror import MirrorMetadata

if TYPE_CHECKING:
    from types_boto3_dynamodb.service_resource import Table

logger = structlog.stdlib.get_logger()


def obj_keys(df: pl.DataFrame) -> list[str]:
    if df.is_empty() or "_meta" not in df.columns:
        return []
    return df["_meta"].struct.field("key").to_list()


def complete_run(ctx: S.RunCtx, counts: S.RunCounts) -> S.Run:
    run_record = db.to_run(ctx, counts)
    db.put_run(run_record)

    logger.info(
        "RUN_COMPLETED",
        message="Run completed",
        run_id=ctx.run_id,
        counts=counts.model_dump(),
    )

    return run_record


## Diff Sources


Status = Literal["new", "changed", "retry", "ok"]


def classify(src: S.Source | None, meta: MirrorMetadata, init_all: bool) -> Status:
    if src is None:
        return "new"
    if src.etag != meta.etag:
        return "changed"
    if src.unresolved or init_all:
        return "retry"
    return "ok"


def diff_sources(
    table: Table, listing: list[MirrorMetadata], init_all: bool = False
) -> S.SourceDiff[MirrorMetadata]:
    failed = db_queries.sources_by_status(table, "failed")
    sources = db_queries.sources_by_keys(
        table,
        [m.key for m in listing if m.key not in failed or failed[m.key].etag != m.etag],
    )
    by = groupby(lambda meta: classify(sources.get(meta.key), meta, init_all), listing)
    return S.SourceDiff(
        len(listing),
        sources,
        by.get("new", []),
        by.get("changed", []),
        by.get("retry", []),
    )


def run(*, out_dir: Path | None = None, rebuild: bool = False) -> S.Run:
    ctx = db.create_run_ctx()

    logger.info("RUN_STARTED", message="Run started", run_id=ctx.run_id)

    table = db_client.get_table(env.TABLE_NAME)

    last_modified_marker = db_queries.get_last_modified_marker(table)
    manifest = mirror.pull_listing(since=last_modified_marker.value)

    diff = diff_sources(table, manifest, init_all=rebuild)

    pending = diff.pending

    if not pending:
        return complete_run(ctx, db.run_counts(diff, n_fetched=0, n_invalid=0))

    objects = mirror.fetch_objects(pending)
    fetched_keys = {r.meta.key for r in objects}
    df = mirror.frame_objects(objects)

    result = dispatch.run_all(df, ctx, out_dir)

    if not result.success:
        invalid_keys = set(obj_keys(result.tagged_df))
        statuses = db.source_statuses(
            pending,
            fetched_keys=fetched_keys,
            invalid_keys=invalid_keys,
            unlinked_keys=set(),
        )
        db.put_sources(pending, statuses, ctx, existing=diff.sources, overwrite=rebuild)
        return complete_run(
            ctx,
            db.run_counts(diff, n_fetched=len(objects), n_invalid=len(invalid_keys)),
        )

    assert isinstance(result, ModelSuccess)
    invalid_keys = set(obj_keys(result.invalid_df))
    n_invalid = len(invalid_keys)

    if db.domain_failed(result.tagged_df):
        n_failed = len(objects) - n_invalid
        db.put_sources(pending, "failed", ctx, existing=diff.sources, overwrite=rebuild)
        complete_run(
            ctx,
            db.run_counts(
                diff,
                n_fetched=len(objects),
                n_invalid=n_invalid,
                combined_df=result.tagged_df,
                n_failed=n_failed,
            ),
        )
        logger.critical(
            "DOMAIN_MODEL_FAILED",
            message="Domain model task failed",
            run_id=ctx.run_id,
            num_failed=n_failed,
        )
        sys.exit(1)

    combined_df = result.tagged_df

    assessments, unlinked_keys = db.to_assessments(combined_df, ctx)
    n_written = db.put_assessments(assessments)

    # TBD
    n_superseded = 0

    statuses = db.source_statuses(
        pending,
        fetched_keys=fetched_keys,
        invalid_keys=invalid_keys,
        unlinked_keys=set(unlinked_keys),
    )
    db.put_sources(pending, statuses, ctx, existing=diff.sources, overwrite=rebuild)

    return complete_run(
        ctx,
        db.run_counts(
            diff,
            n_fetched=len(objects),
            n_invalid=n_invalid,
            combined_df=combined_df,
            assessments=assessments,
            unlinked_keys=unlinked_keys,
            n_written=n_written,
            n_superseded=n_superseded,
        ),
    )
