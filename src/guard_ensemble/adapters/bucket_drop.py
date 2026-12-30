import datetime
from typing import TYPE_CHECKING

import structlog
from guard_ensemble_core.db import entities as S

from guard_ensemble.backends import bucket_drop as backend
from guard_ensemble.backends.bucket_drop import ChatLogMetadata, UserPrompt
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


type ChatLogRef = Ref[ChatLogMetadata, list[UserPrompt]]
type FetchResult = Rejected | Invalid | Resolved[list[UserPrompt]]


## Aliases


def scan(since: datetime.datetime | None = None) -> list[ChatLogMetadata]:
    return backend.scan(since=since)


## Resolve


def _process_prompts(
    meta: ChatLogMetadata, prompts: list[UserPrompt] | None
) -> FetchResult:
    if prompts is None:
        return Invalid("failed_schema")
    return Resolved(
        content=prompts,
        participant_code=meta.participant_code,
        rows=tuple(
            Row(
                RowId(meta.key, p.loc),
                p.text,
                entry_date=p.timestamp.replace(tzinfo=None),
            )
            for p in prompts
        ),
    )


def _fetch_ref(
    s3_client: S3Client,
    ref: ChatLogRef,
) -> FetchResult:
    meta = ref.props
    prompts = backend.fetch_user_prompts(s3_client, meta)
    return _process_prompts(meta, prompts)


def resolve_refs(refs: list[ChatLogRef]) -> list[ChatLogRef]:
    s3_client = backend.create_s3_client()
    out = state.batch_resolve(
        refs,
        lambda r: _fetch_ref(s3_client, r),
        max_workers=backend.FETCH_WORKERS,
    )

    logger.info(
        "BUCKET_DROP_FETCH_COMPLETED",
        message="Fetched objects from Bucket Drop data bucket",
        num_pending=sum(r.pending for r in out),
        num_fetched=sum(isinstance(r.state, Resolved) for r in out),
        num_skipped=sum(isinstance(r.state, Rejected) for r in out),
        num_invalid=sum(isinstance(r.state, Invalid) for r in out),
    )

    return out


## Projections


def prompt_keys(
    ref: ChatLogRef,
) -> list[tuple[RowId, S.AssessmentKey, S.OversizedKey]]:
    if not isinstance(ref.state, Resolved) or ref.state.participant_code is None:
        return []
    a_pk = S.assessment_pk(ref.state.participant_code)
    o_pk = S.oversized_pk(ref.state.participant_code)
    key = ref.props.key
    return [
        (
            RowId(key, p.loc),
            (a_pk, sk),
            (o_pk, sk),
        )
        for p in ref.state.content
        for sk in (S.shared_prompt_sk(p.timestamp, p.service, p.text_sha256),)
    ]


## Assessment


def _into_assessments(
    ref: ChatLogRef,
    run_ctx: S.RunCtx,
) -> list[S.PromptAssessment]:
    scored = ref.state

    if not isinstance(scored, Scored):
        return []

    key = ref.props.key

    return [
        S.PromptAssessment.model_validate({
            **dict(base),
            "prompt_study_id": p.study_id,
            "prompt_submission_id": p.submission_id,
            "prompt_service": p.service,
            "prompt_timestamp": p.timestamp,
            "prompt_text_sha256": p.text_sha256,
            "prompt_n_chars": p.n_chars,
            "prompt_key": key,
            "prompt_loc": p.loc,
            "prompt_source_etag": ref.props.etag,
            "prompt_source_last_modified": ref.props.last_modified,
        })
        for p in scored.content
        if (base := records.assessment_base(scored, RowId(key, p.loc), run_ctx))
        is not None
    ]


def assessments(refs: list[ChatLogRef], run_ctx: S.RunCtx) -> list[S.PromptAssessment]:
    return [a for r in refs for a in _into_assessments(r, run_ctx)]


## Oversized


def _into_oversized(
    ref: ChatLogRef,
    max_chars: int,
    run_ctx: S.RunCtx,
) -> list[S.OversizedPrompt]:
    st = ref.state

    if not isinstance(st, Oversized | Scored) or not st.oversized_rows:
        return []

    key = ref.props.key
    by_id = {row.id: row for row in st.oversized_rows}

    return [
        S.OversizedPrompt.model_validate({
            **dict(base),
            "prompt_study_id": p.study_id,
            "prompt_submission_id": p.submission_id,
            "prompt_service": p.service,
            "prompt_timestamp": p.timestamp,
            "prompt_text_sha256": p.text_sha256,
            "prompt_key": key,
            "prompt_loc": p.loc,
            "prompt_source_etag": ref.props.etag,
            "prompt_source_last_modified": ref.props.last_modified,
        })
        for p in st.content
        if (row := by_id.get(RowId(key, p.loc))) is not None
        and (base := records.oversized_base(st, row, max_chars, run_ctx)) is not None
    ]


def oversized_prompts(
    refs: list[ChatLogRef], max_chars: int, run_ctx: S.RunCtx
) -> list[S.OversizedPrompt]:
    return [o for r in refs for o in _into_oversized(r, max_chars, run_ctx)]
