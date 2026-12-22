import sys
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import structlog
from guard_ensemble_core.db import client as db_client
from guard_ensemble_core.db import commands as db_commands
from guard_ensemble_core.db import entities as S
from guard_ensemble_core.db import queries as db_queries

from guard_ensemble import env
from guard_ensemble.adapters import mirror
from guard_ensemble.lifecycle import frame, records, state
from guard_ensemble.lifecycle.state import Props, Ref
from guard_ensemble.pipeline import dispatch

if TYPE_CHECKING:
    from types_boto3_dynamodb.service_resource import Table

logger = structlog.stdlib.get_logger()


## List


def index_refs[P: Props, C](
    table: Table, listing: list[P], init_all: bool = False
) -> list[Ref[P, C]]:
    unresolved = {
        **db_queries.sources_by_status(table, "failed"),
        **db_queries.sources_by_status(table, "incomplete"),
    }
    lookup = [
        (m.source, m.key) for m in listing if (m.source, m.key) not in unresolved
    ]
    sources = {**unresolved, **db_queries.sources_by_keys(table, lookup)}
    return [state.into_ref(m, sources.get((m.source, m.key)), init_all) for m in listing]


def next_marker[P: Props, C](refs: list[Ref[P, C]]) -> S.LastModifiedMarker:
    newest = max(r.props.last_modified for r in refs)
    return S.LastModifiedMarker(value=newest, updated_at=datetime.now(UTC))


##


def mirror_refs(table: Table, rebuild: bool) -> list[mirror.MirrorRef]:
    marker = db_queries.get_last_modified_marker(table, source="mirror")
    listing = mirror.scan(since=marker.value)
    return index_refs(table, listing, init_all=rebuild)


## Persist


def complete_run(table: Table, ctx: S.RunCtx, counts: S.RunCounts) -> S.Run:
    run_record = records.to_run(ctx, counts)
    db_commands.put_run(table, run_record)

    logger.info(
        "RUN_COMPLETED",
        message="Run completed",
        run_id=ctx.run_id,
        counts=counts.model_dump(),
    )

    return run_record


def persist_mirror(
    table: Table, ctx: S.RunCtx, scored: list[mirror.MirrorRef], rebuild: bool
) -> S.Run:
    sources = records.sources(scored, ctx, datetime.now(UTC), tag=mirror.source_tags)
    assessments = mirror.assessments(scored, ctx, env.MIRROR_RESEARCH_ID)

    db_commands.put_sources(table, sources, overwrite=rebuild)

    n_written = db_commands.put_assessments(table, assessments)

    counts = records.run_counts(scored, assessments, n_written=n_written)
    run_record = complete_run(table, ctx, counts)

    if records.domain_failed(scored):
        logger.critical(
            "DOMAIN_MODEL_FAILED",
            message="Domain model task failed",
            run_id=ctx.run_id,
        )
        sys.exit(1)

    return run_record


## Run


def run(*, rebuild: bool = False) -> S.Run:
    ctx = records.create_run_ctx()

    logger.info("RUN_STARTED", message="Run started", run_id=ctx.run_id)

    table = db_client.get_table(env.TABLE_NAME)

    listed = mirror_refs(table, rebuild)

    if not any(o.pending for o in listed):
        return complete_run(table, ctx, records.run_counts(listed, []))

    resolved = mirror.resolve_refs(listed, env.MIRROR_RESEARCH_ID)

    rows = state.keep_rows(resolved)
    if rows:
        combined_df = dispatch.run_all(frame.build(rows), ctx)
        scored = state.map_scored(resolved, frame.verdicts(combined_df))
    else:
        scored = resolved

    run = persist_mirror(table, ctx, scored, rebuild)

    db_commands.put_last_modified_marker(table, next_marker(scored), source="mirror")

    return run
