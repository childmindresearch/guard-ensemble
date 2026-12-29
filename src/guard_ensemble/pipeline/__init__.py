import sys
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import structlog
from guard_ensemble_core.db import client as db_client
from guard_ensemble_core.db import commands as db_commands
from guard_ensemble_core.db import entities as S
from guard_ensemble_core.db import queries as db_queries

from guard_ensemble import env
from guard_ensemble.adapters import bucket_drop, mirror
from guard_ensemble.lifecycle import frame, records, state
from guard_ensemble.lifecycle.state import Props, Ref
from guard_ensemble.pipeline import dispatch

if TYPE_CHECKING:
    from types_boto3_dynamodb.service_resource import Table

logger = structlog.stdlib.get_logger()


## List


def unresolved_sources(table: Table) -> db_queries.SourceIndex:
    return {
        **db_queries.sources_by_status(table, "failed"),
        **db_queries.sources_by_status(table, "incomplete"),
    }


def assign_refs[P: Props, C](
    table: Table,
    listing: list[P],
    unresolved: db_queries.SourceIndex,
    init_all: bool = False,
) -> list[Ref[P, C]]:
    lookup = [(m.source, m.key) for m in listing if (m.source, m.key) not in unresolved]
    sources = {**unresolved, **db_queries.sources_by_keys(table, lookup)}
    return [
        state.into_ref(m, sources.get((m.source, m.key)), init_all) for m in listing
    ]


def next_marker[P: Props, C](refs: list[Ref[P, C]]) -> S.LastModifiedMarker:
    newest = max(r.props.last_modified for r in refs)
    return S.LastModifiedMarker(value=newest, updated_at=datetime.now(UTC))


##


def plan_mirror(
    table: Table, unresolved: db_queries.SourceIndex, rebuild: bool
) -> list[mirror.MirrorRef]:
    since = (
        None
        if rebuild
        else db_queries.get_last_modified_marker(table, source="mirror").value
    )
    listing = mirror.scan(since=since)
    return assign_refs(table, listing, unresolved, init_all=rebuild)


def plan_bucket_drop(
    table: Table, unresolved: db_queries.SourceIndex, rebuild: bool
) -> list[bucket_drop.ChatLogRef]:
    since = (
        None
        if rebuild
        else db_queries.get_last_modified_marker(table, source="bucket-drop").value
    )
    listing = bucket_drop.scan(since=since)
    return assign_refs(table, listing, unresolved, init_all=rebuild)


## Dedup


def dedup_prompts(
    table: Table, refs: list[bucket_drop.ChatLogRef], *, rebuild: bool
) -> list[bucket_drop.ChatLogRef]:
    seen: set[S.AssessmentKey] = set()
    candidates: list[tuple[frame.RowId, S.AssessmentKey]] = []
    skip_ids: set[frame.RowId] = set()

    # Intra-run dedup: newest upload wins when cumulative exports overlap in one run.
    ordered = sorted(
        refs, key=lambda r: (r.props.last_modified, r.props.key), reverse=True
    )
    for ref in ordered:
        for row_id, a_key in bucket_drop.prompt_keys(ref):
            if a_key in seen:
                skip_ids.add(row_id)
            else:
                seen.add(a_key)
                candidates.append((row_id, a_key))

    n_intra_skipped = len(skip_ids)
    n_db_skipped = 0

    # Cross-run DB dedup: skip prompts already assessed as "complete" unless rebuilding.
    if not rebuild and candidates:
        existing = db_queries.assessment_digests_by_keys(
            table, (a_key for _, a_key in candidates)
        )
        db_skips = {
            row_id
            for row_id, a_key in candidates
            if (prev := existing.get(a_key)) is not None and prev.status == "complete"
        }
        n_db_skipped = len(db_skips)
        skip_ids.update(db_skips)

    out = state.skip_rows(refs, skip_ids) if skip_ids else refs

    logger.info(
        "BUCKET_DROP_DEDUP_COMPLETED",
        message="Deduplicated user prompts before model dispatch",
        num_candidates=len(candidates) + n_intra_skipped,
        num_intra_skipped=n_intra_skipped,
        num_db_skipped=n_db_skipped,
        num_kept=len(candidates) - n_db_skipped,
        num_objects_deduplicated=sum(
            isinstance(r.state, state.Deduplicated) for r in out
        ),
    )

    return out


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


def persist(
    table: Table,
    ctx: S.RunCtx,
    mirror_refs: list[mirror.MirrorRef],
    bucket_drop_refs: list[bucket_drop.ChatLogRef],
    rebuild: bool,
) -> S.Run:
    now = datetime.now(UTC)
    all_refs: list[Ref[Any, Any]] = [*mirror_refs, *bucket_drop_refs]

    assessments: list[S.AnyAssessment] = [
        *mirror.assessments(mirror_refs, ctx),
        *bucket_drop.assessments(bucket_drop_refs, ctx),
    ]
    sources = [
        *records.sources(mirror_refs, ctx, now, tag=mirror.source_tags),
        *records.sources(bucket_drop_refs, ctx, now),
    ]

    n_written = db_commands.put_assessments(table, assessments)
    db_commands.put_sources(table, sources, overwrite=rebuild)

    counts = records.run_counts(all_refs, assessments, n_written=n_written)
    run_record = complete_run(table, ctx, counts)

    if records.domain_failed(all_refs):
        logger.critical(
            "DOMAIN_MODEL_FAILED",
            message="Domain model task failed",
            run_id=ctx.run_id,
        )
        sys.exit(1)

    return run_record


## Run


type RunTargets = tuple[S.SourceName, *tuple[S.SourceName, ...]]


def run(*, rebuild: bool = False, targets: RunTargets = ("mirror",)) -> S.Run:
    ctx = records.create_run_ctx()

    logger.info("RUN_STARTED", message="Run started", run_id=ctx.run_id)

    table = db_client.get_table(env.TABLE_NAME)
    unresolved = unresolved_sources(table)

    mirror_refs = plan_mirror(table, unresolved, rebuild) if "mirror" in targets else []
    bucket_drop_refs = (
        plan_bucket_drop(table, unresolved, rebuild) if "bucket-drop" in targets else []
    )

    mirror_pending = any(r.pending for r in mirror_refs)
    bucket_drop_pending = any(r.pending for r in bucket_drop_refs)

    if not (mirror_pending or bucket_drop_pending):
        counts = records.run_counts([*mirror_refs, *bucket_drop_refs], [])
        return complete_run(table, ctx, counts)

    if mirror_pending:
        mirror_refs = mirror.resolve_refs(mirror_refs)

    if bucket_drop_pending:
        bucket_drop_refs = bucket_drop.resolve_refs(bucket_drop_refs)
        bucket_drop_refs = dedup_prompts(table, bucket_drop_refs, rebuild=rebuild)

    rows = state.keep_rows([*mirror_refs, *bucket_drop_refs])

    if rows:
        combined_df = dispatch.run_all(frame.build(rows), ctx)
        verdicts = frame.verdicts(combined_df)
        mirror_refs = state.map_scored(mirror_refs, verdicts)
        bucket_drop_refs = state.map_scored(bucket_drop_refs, verdicts)

    run_record = persist(table, ctx, mirror_refs, bucket_drop_refs, rebuild)

    if mirror_pending:
        db_commands.put_last_modified_marker(
            table, next_marker(mirror_refs), source="mirror"
        )
    if bucket_drop_pending:
        db_commands.put_last_modified_marker(
            table, next_marker(bucket_drop_refs), source="bucket-drop"
        )

    return run_record
