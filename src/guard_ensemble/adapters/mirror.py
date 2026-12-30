import datetime
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import structlog
from guard_ensemble_core.db import entities as S
from guard_ensemble_core.types import Tier

from guard_ensemble.backends import mirror as backend
from guard_ensemble.backends.mirror import MirrorEntry, MirrorMetadata
from guard_ensemble.lifecycle import records, state
from guard_ensemble.lifecycle.frame import Row, RowId
from guard_ensemble.lifecycle.state import (
    Invalid,
    Oversized,
    Ref,
    Rejected,
    Resolved,
    Scored,
)

if TYPE_CHECKING:
    from types_boto3_s3 import S3Client

logger = structlog.stdlib.get_logger()

type MirrorRef = Ref[MirrorMetadata, MirrorEntry]
type FetchResult = Rejected | Invalid | Resolved[MirrorEntry]


## Aliases


def scan(since: datetime.datetime | None = None) -> list[MirrorMetadata]:
    return backend.scan(since=since)


## Resolve


def _process_entry(meta: MirrorMetadata, entry: MirrorEntry | None) -> FetchResult:
    if entry is None:
        return Invalid("failed_schema")
    research_id = backend.with_env().RESEARCH_ID
    if research_id not in [r.research_id for r in entry.user.user_research or []]:
        return Rejected("skipped_study")
    if not entry.text.strip():
        return Invalid("text")
    return Resolved(
        content=entry,
        participant_code=backend.participant_code(entry, research_id),
        rows=(Row(RowId(meta.key), entry.text, entry_date=entry.created_on),),
    )


def _fetch_ref(
    s3_client: S3Client,
    ref: MirrorRef,
) -> FetchResult:
    meta = ref.props
    if not backend.is_text_entry(meta):
        return Rejected("skipped_type")
    entry = backend.fetch_entry(s3_client, meta)
    return _process_entry(meta, entry)


def resolve_refs(refs: list[MirrorRef]) -> list[MirrorRef]:
    s3_client = backend.create_s3_client()
    out = state.batch_resolve(
        refs,
        lambda r: _fetch_ref(s3_client, r),
        max_workers=backend.FETCH_WORKERS,
    )

    logger.info(
        "MIRROR_FETCH_COMPLETED",
        message="Fetched objects from Mirror data bucket",
        num_pending=sum(r.pending for r in out),
        num_fetched=sum(isinstance(r.state, Resolved) for r in out),
        num_skipped=sum(isinstance(r.state, Rejected) for r in out),
        num_invalid=sum(isinstance(r.state, Invalid) for r in out),
    )

    return out


## Source


# TODO: Dedicated Mirror source fields are deprecated. This function only
#       remains for backwards compatibility.
#       ~
#       Remove when data model is stable!
def source_tags(meta: MirrorMetadata) -> Mapping[str, Any]:
    return {"mirror_entry_id": meta.entry_id, "mirror_user_id": meta.user_id}


## Assessment


def escalate(
    tier: Tier, reasons: Sequence[str], flags: dict[str, bool]
) -> tuple[Tier, list[str]]:
    floor = max(
        Tier.yellow if flags["concerning"] else Tier.green,
        Tier.red if flags["high_risk"] else Tier.green,
    )
    if floor <= tier:
        return tier, list(reasons)
    return floor, [*reasons, "mirror_escalated"]


def to_assessment(ref: MirrorRef, run_ctx: S.RunCtx) -> S.Assessment | None:
    scored = ref.state

    if not isinstance(scored, Scored):
        return None

    base = records.assessment_base(scored, RowId(ref.props.key), run_ctx)

    if base is None:
        return None

    entry = scored.content
    flags = backend.flags(entry)
    tier, reasons = escalate(base.entry_tier, base.entry_reasons, flags)
    research_id = backend.with_env().RESEARCH_ID

    return S.Assessment.model_validate({
        **dict(base),
        "entry_tier": tier,
        "entry_reasons": reasons,
        "mirror_entry_id": ref.props.entry_id,
        "mirror_user_id": ref.props.user_id,
        "mirror_research_id": research_id,
        "mirror_entry_date": entry.created_on,
        "mirror_entry_type": entry.entry_type,
        "mirror_key": ref.props.key,
        "mirror_pulled_at": ref.props.pulled_at,
        "mirror_source_etag": ref.props.etag,
        "mirror_source_last_modified": ref.props.last_modified,
        "mirror_flags": flags,
    })


def assessments(refs: list[MirrorRef], run_ctx: S.RunCtx) -> list[S.Assessment]:
    return [a for r in refs if (a := to_assessment(r, run_ctx)) is not None]


## Oversized


def to_oversized(
    ref: MirrorRef, max_chars: int, run_ctx: S.RunCtx
) -> S.OversizedEntry | None:
    st = ref.state

    if not isinstance(st, Oversized | Scored) or not st.oversized_rows:
        return None

    base = records.oversized_base(st, st.oversized_rows[0], max_chars, run_ctx)
    if base is None:
        return None

    entry = st.content
    flags = backend.flags(entry)
    research_id = backend.with_env().RESEARCH_ID

    return S.OversizedEntry.model_validate({
        **dict(base),
        "mirror_entry_id": ref.props.entry_id,
        "mirror_user_id": ref.props.user_id,
        "mirror_research_id": research_id,
        "mirror_entry_date": entry.created_on,
        "mirror_entry_type": entry.entry_type,
        "mirror_key": ref.props.key,
        "mirror_pulled_at": ref.props.pulled_at,
        "mirror_source_etag": ref.props.etag,
        "mirror_source_last_modified": ref.props.last_modified,
        "mirror_flags": flags,
    })


def oversized_entries(
    refs: list[MirrorRef], max_chars: int, run_ctx: S.RunCtx
) -> list[S.OversizedEntry]:
    return [o for r in refs if (o := to_oversized(r, max_chars, run_ctx)) is not None]
