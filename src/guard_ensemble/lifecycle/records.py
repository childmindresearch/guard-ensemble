from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from guard_ensemble_core.db import entities as S
from guard_ensemble_core.types import Tier

from guard_ensemble import env
from guard_ensemble.lifecycle.frame import Row, RowId
from guard_ensemble.lifecycle.state import (
    Deduplicated,
    Invalid,
    Oversized,
    Props,
    Ref,
    Rejected,
    Resolved,
    Scored,
    Synced,
    Unresolved,
)

## Completion


def completion(s: Scored[Any]) -> S.DispatchStatus:
    ran = [
        flag
        for v in s.verdicts.values()
        for flag in (
            *(g is not None for _, g in v.guards.items()),
            v.domain is not None,
        )
    ]
    if all(ran):
        return "success"
    if any(ran):
        return "incomplete"
    return "failed"


def domain_missing(s: Scored[Any]) -> bool:
    return any(v.domain is None for v in s.verdicts.values())


## Source


def source_status(r: Ref[Any, Any]) -> S.SourceStatus | None:
    state = r.state
    match state:
        case Synced():
            return None
        case Rejected():
            return "skipped_type"
        case Invalid():
            return "invalid"
        case Deduplicated():
            return "deduplicated"
        case Oversized(participant_code=None):
            return "unlinked"
        case Oversized():
            return "oversized"
        case Unresolved() | Resolved():
            # Pending but the run never got it through dispatch: retry next run.
            return "failed"
        case Scored() as s if domain_missing(s):
            return "failed"
        case Scored(participant_code=None):
            return "unlinked"
        case Scored() as s:
            return "assessed" if completion(s) == "success" else "incomplete"


type SourceTags[P] = Callable[[P], Mapping[str, Any]]


def _empty_tags(_props: Any) -> Mapping[str, Any]:
    return {}


def to_source[P: Props, C](
    r: Ref[P, C], run_ctx: S.RunCtx, now: datetime, tags: SourceTags[P] = _empty_tags
) -> S.Source | None:
    status = source_status(r)
    if status is None:
        return None
    prev = r.prev
    attempts = (
        prev.attempts + 1
        if prev is not None and prev.etag == r.props.etag and prev.unresolved
        else 1
    )
    return S.Source(
        key=r.props.key,
        etag=r.props.etag,
        last_modified=r.props.last_modified,
        source=r.props.source,
        status=status,
        attempts=attempts,
        run_id=run_ctx.run_id,
        processed_at=now,
        **tags(r.props),
    )


def sources[P: Props, C](
    refs: list[Ref[P, C]],
    run_ctx: S.RunCtx,
    now: datetime,
    tag: SourceTags[P] = _empty_tags,
) -> list[S.Source]:
    return [src for r in refs if (src := to_source(r, run_ctx, now, tag)) is not None]


## Assessment


def assessment_base(
    scored: Scored[Any], id: RowId, run_ctx: S.RunCtx
) -> S.AssessmentBase | None:
    participant_code = scored.participant_code
    verdicts = scored.verdicts.get(id)

    if participant_code is None or verdicts is None or verdicts.domain is None:
        return None

    guards = verdicts.guards
    domain = verdicts.domain

    return S.AssessmentBase(
        participant_code=participant_code,
        entry_tier=domain.tier,
        entry_reasons=list(domain.reasons),
        any_guard_flagged=any(g.flagged for _, g in guards.items() if g is not None),
        status="complete" if completion(scored) == "success" else "partial",
        run_id=run_ctx.run_id,
        assessed_at=run_ctx.started_at,
        pipeline_version=run_ctx.pipeline_version,
        prompts_version=run_ctx.prompts_version,
        guards=guards,
        domains=dict(domain.results),
        domain_incomplete=domain.incomplete,
        domain_errors=list(domain.errors),
    )


def oversized_base(
    state: Oversized[Any] | Scored[Any],
    row: Row,
    max_chars: int,
    run_ctx: S.RunCtx,
) -> S.OversizedBase | None:
    participant_code = state.participant_code
    if participant_code is None:
        return None

    return S.OversizedBase(
        participant_code=participant_code,
        n_chars=len(row.text),
        max_chars=max_chars,
        run_id=run_ctx.run_id,
        flagged_at=run_ctx.started_at,
        pipeline_version=run_ctx.pipeline_version,
        prompts_version=run_ctx.prompts_version,
    )


## Run


def _scored(refs: list[Ref[Any, Any]]) -> list[Scored[Any]]:
    return [r.state for r in refs if isinstance(r.state, Scored)]


def guard_failures(refs: list[Ref[Any, Any]]) -> list[str]:
    failed = {
        name
        for s in _scored(refs)
        for v in s.verdicts.values()
        for name, g in v.guards.items()
        if g is None
    }
    return sorted(failed)


def domain_failed(refs: list[Ref[Any, Any]]) -> bool:
    verdicts = [v for s in _scored(refs) for v in s.verdicts.values()]
    return bool(verdicts) and all(v.domain is None for v in verdicts)


def tier_counts(assessments: Sequence[S.AnyAssessment]) -> dict[str, int]:
    counts = {t.name: 0 for t in Tier}
    for a in assessments:
        counts[a.entry_tier.name] += 1
    return counts


def _prompt_count(r: Ref[Any, Any]) -> int:
    if r.props.source != "bucket-drop":
        return 0
    match r.state:
        case Deduplicated(n_skipped=n):
            return n
        case Oversized(oversized_rows=oversized, n_skipped=n):
            return len(oversized) + n
        case Resolved(rows=rows, oversized_rows=oversized, n_skipped=n):
            return len(rows) + len(oversized) + n
        case Scored(verdicts=verdicts, oversized_rows=oversized, n_skipped=n):
            return len(verdicts) + len(oversized) + n
        case _:
            return 0


def _skipped_count(r: Ref[Any, Any]) -> int:
    match r.state:
        case (
            Deduplicated(n_skipped=n)
            | Oversized(n_skipped=n)
            | Resolved(n_skipped=n)
            | Scored(n_skipped=n)
        ):
            return n
        case _:
            return 0


def _oversized_count(r: Ref[Any, Any]) -> int:
    match r.state:
        case (
            Oversized(oversized_rows=oversized)
            | Resolved(oversized_rows=oversized)
            | Scored(oversized_rows=oversized)
        ):
            return len(oversized)
        case _:
            return 0


def _by_source(refs: list[Ref[Any, Any]]) -> dict[S.SourceName, S.SourceRunCounts]:
    counts: dict[S.SourceName, S.SourceRunCounts] = {}
    for r in refs:
        src = r.props.source
        entry = counts.setdefault(src, S.SourceRunCounts())
        entry.n_listed += 1
        if isinstance(r.state, Deduplicated | Oversized | Resolved | Scored):
            entry.n_fetched += 1
    return counts


def run_counts(
    refs: list[Ref[Any, Any]],
    assessments: Sequence[S.AnyAssessment],
    *,
    n_written: int = 0,
    n_superseded: int = 0,
) -> S.RunCounts:
    states = [r.state for r in refs]
    return S.RunCounts(
        n_listed=len(refs),
        n_new=sum(r.diff == "new" for r in refs),
        n_changed=sum(r.diff == "changed" for r in refs),
        n_fetched=sum(
            isinstance(s, Deduplicated | Oversized | Resolved | Scored) for s in states
        ),
        n_prompts=sum(_prompt_count(r) for r in refs),
        n_deduplicated=sum(_skipped_count(r) for r in refs),
        n_oversized=sum(_oversized_count(r) for r in refs),
        n_invalid=sum(isinstance(s, Invalid) for s in states),
        n_unlinked=sum(
            isinstance(s, Scored | Oversized) and s.participant_code is None
            for s in states
        ),
        n_written=n_written,
        n_failed=sum(source_status(r) == "failed" for r in refs),
        n_superseded=n_superseded,
        by_source=_by_source(refs),
        tier_counts=tier_counts(assessments),
        guard_failures=guard_failures(refs),
        domain_failed=domain_failed(refs),
    )


def create_run_ctx() -> S.RunCtx:
    return S.RunCtx(
        pipeline_version=env.pipeline_version(),
        prompts_version=env.prompts_version(),
    )


def to_run(run_ctx: S.RunCtx, counts: S.RunCounts) -> S.Run:
    return S.Run.model_validate({
        **run_ctx.model_dump(),
        "finished_at": datetime.now(UTC),
        **counts.model_dump(),
    })
