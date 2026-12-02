import logging
import sys
from pathlib import Path
from typing import Literal

import polars as pl
from guard_ensemble_core.db import client, queries
from guard_ensemble_core.db import entities as S
from toolz import groupby

from guard_ensemble import db, dispatch, env
from guard_ensemble.dispatch import ModelSuccess
from guard_ensemble.sources import mirror

logger = logging.getLogger(__name__)


def obj_keys(df: pl.DataFrame) -> list[str]:
    if df.is_empty() or "_meta" not in df.columns:
        return []
    return df["_meta"].struct.field("key").to_list()


def end_run(ctx: S.RunCtx, counts: S.RunCounts) -> S.Run:
    run_record = db.to_run(ctx, counts)
    db.put_run(run_record)
    logger.info("run %s completed: %s", ctx.run_id, counts)
    return run_record


## Diff Sources


Status = Literal["new", "changed", "retry", "ok"]


def classify(
    src: S.Source | None, meta: mirror.MirrorMetadata, init_all: bool
) -> Status:
    if src is None:
        return "new"
    if src.etag != meta.etag:
        return "changed"
    if src.unresolved or init_all:
        return "retry"
    return "ok"


def diff_sources(
    manifest: mirror.Manifest, init_all: bool = False
) -> S.SourceDiff[mirror.MirrorMetadata]:
    table = client.get_table(env.TABLE_NAME)
    sources = queries.select_sources([m.key for m in manifest], table)
    by = groupby(lambda m: classify(sources.get(m.key), m, init_all), manifest)
    return S.SourceDiff(
        len(manifest),
        sources,
        by.get("new", []),
        by.get("changed", []),
        by.get("retry", []),
    )


def run(*, out_dir: Path | None = None, rebuild: bool = False) -> S.Run:
    ctx = db.create_run_ctx()
    logger.info("run %s started", ctx.run_id)

    manifest = mirror.pull_manifest()
    diff = diff_sources(manifest, init_all=rebuild)
    pending = diff.pending
    if not pending:
        return end_run(ctx, db.run_counts(diff, n_fetched=0, n_invalid=0))

    records = mirror.fetch_records(pending)
    fetched_keys = {r.meta.key for r in records}
    df = mirror.frame_records(records)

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
        return end_run(
            ctx,
            db.run_counts(diff, n_fetched=len(records), n_invalid=len(invalid_keys)),
        )

    assert isinstance(result, ModelSuccess)
    invalid_keys = set(obj_keys(result.invalid_df))
    n_invalid = len(invalid_keys)

    if db.domain_failed(result.tagged_df):
        n_failed = len(records) - n_invalid
        db.put_sources(pending, "failed", ctx, existing=diff.sources, overwrite=rebuild)
        end_run(
            ctx,
            db.run_counts(
                diff,
                n_fetched=len(records),
                n_invalid=n_invalid,
                combined_df=result.tagged_df,
                n_failed=n_failed,
            ),
        )
        logger.error("run %s: domain stage failed for %d rows", ctx.run_id, n_failed)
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

    return end_run(
        ctx,
        db.run_counts(
            diff,
            n_fetched=len(records),
            n_invalid=n_invalid,
            combined_df=combined_df,
            assessments=assessments,
            unlinked_keys=unlinked_keys,
            n_written=n_written,
            n_superseded=n_superseded,
        ),
    )
