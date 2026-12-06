from datetime import UTC, datetime
from typing import Any

from guard_ensemble_core.db import entities as S
from guard_ensemble_core.types import Tier

from guard_ensemble import env
from guard_ensemble.domains.post_process import domain_tier
from guard_ensemble.entry import (
    Assessed,
    DomainVerdict,
    Entry,
    Fetched,
    GraniteGuardian,
    GuardVerdict,
    Invalid,
    Listed,
    LlamaGuard,
    QwenGuard,
    ShieldGemma,
    Skipped,
    Unchanged,
)
from guard_ensemble.guards.profiles import SHIELDGEMMA_POLICIES
from guard_ensemble.llm.catalog import Guard
from guard_ensemble.sources.mirror import MirrorEntry

## Completion


def completion(a: Assessed) -> S.DispatchStatus:
    ran = [*(g is not None for g in a.guards.values()), a.domain is not None]
    if all(ran):
        return "success"
    if any(ran):
        return "incomplete"
    return "failed"


def assessment_status(a: Assessed) -> S.AssessmentStatus:
    return "complete" if completion(a) == "success" else "partial"


## Mirror flags


def mirror_flags(entry: MirrorEntry) -> dict[str, bool | None]:
    extra = entry.model_extra or {}
    return {
        "concerning": bool(extra.get("concerning")),
        "high_risk": bool(extra.get("high_risk")),
    }


def escalate(
    tier: Tier, reasons: tuple[str, ...], flags: dict[str, bool | None]
) -> tuple[Tier, tuple[str, ...]]:
    floor = max(
        Tier.yellow if flags["concerning"] else Tier.green,
        Tier.red if flags["high_risk"] else Tier.green,
    )
    if floor <= tier:
        return tier, reasons
    return floor, (*reasons, "mirror_escalated")


def final_tier(a: Assessed) -> Tier | None:
    if a.domain is None:
        return None
    tier, _ = escalate(a.domain.tier, a.domain.reasons, mirror_flags(a.entry))
    return tier


## Source


def source_status(e: Entry) -> S.SourceStatus | None:
    state = e.state
    match state:
        case Unchanged():
            return None
        case Skipped():
            return "skipped_type"
        case Invalid():
            return "invalid"
        case Listed() | Fetched():
            # Pending but the run never got it through dispatch: retry next run.
            return "failed"
        case Assessed(domain=None):
            return "failed"
        case Assessed(participant_code=None):
            return "unlinked"
        case Assessed() as a:
            return "assessed" if completion(a) == "success" else "incomplete"


def to_source(e: Entry, run_ctx: S.RunCtx, now: datetime) -> S.Source | None:
    status = source_status(e)
    if status is None:
        return None
    prev = e.prev
    retry = prev is not None and prev.etag == e.meta.etag and prev.unresolved
    return S.Source(
        key=e.meta.key,
        etag=e.meta.etag,
        last_modified=e.meta.last_modified,
        mirror_entry_id=e.meta.entry_id,
        mirror_user_id=e.meta.user_id,
        status=status,
        attempts=prev.attempts + 1 if prev is not None and retry else 1,
        run_id=run_ctx.run_id,
        processed_at=now,
    )


## Assessment


def _guard_detail(guard: Guard, v: GuardVerdict | None) -> dict[str, Any]:
    base: dict[str, Any] = {
        "success": v is not None,
        "flagged": v.flagged if v is not None else None,
    }
    match guard:
        case "llama_guard":
            cats = list(v.categories) if isinstance(v, LlamaGuard) else []
            return {**base, "categories": cats}
        case "shieldgemma":
            policies = (
                dict(v.policies)
                if isinstance(v, ShieldGemma)
                else dict.fromkeys(SHIELDGEMMA_POLICIES)
            )
            return {**base, "policies": policies}
        case "granite_guardian":
            assert v is None or isinstance(v, GraniteGuardian)
            return base
        case "qwen_guard":
            label = v.label if isinstance(v, QwenGuard) else None
            cats = list(v.categories) if isinstance(v, QwenGuard) else []
            return {**base, "label": label, "categories": cats}


def guard_detail(a: Assessed) -> dict[str, dict[str, Any]]:
    return {g: _guard_detail(g, v) for g, v in a.guards.items()}


def domain_detail(d: DomainVerdict) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name, result in d.results.items():
        eff = domain_tier(result)
        out[name] = {
            **result,
            "effective_tier": eff.name if eff is not None else None,
            "gate": d.gate_scores.get(name),
        }
    return out


def to_assessment(e: Entry, run_ctx: S.RunCtx, research_id: int) -> S.Assessment | None:
    match e.state:
        case Assessed(participant_code=str() as code, domain=DomainVerdict() as d) as a:
            pass
        case _:
            return None

    flags = mirror_flags(a.entry)
    tier, reasons = escalate(d.tier, d.reasons, flags)

    return S.Assessment(
        participant_code=code,
        mirror_entry_id=e.meta.entry_id,
        mirror_user_id=e.meta.user_id,
        mirror_research_id=research_id,
        mirror_entry_date=a.entry.created_on,
        mirror_entry_type=a.entry.entry_type,
        mirror_key=e.meta.key,
        mirror_pulled_at=e.meta.pulled_at,
        mirror_source_etag=e.meta.etag,
        mirror_source_last_modified=e.meta.last_modified,
        mirror_flags=flags,
        entry_tier=tier,
        entry_reasons=list(reasons),
        any_guard_flagged=any(
            bool(g.flagged) for g in a.guards.values() if g is not None
        ),
        status=assessment_status(a),
        run_id=run_ctx.run_id,
        assessed_at=run_ctx.started_at,
        pipeline_version=run_ctx.pipeline_version,
        prompts_version=run_ctx.prompts_version,
        guards=guard_detail(a),
        domains=domain_detail(d),
        domain_incomplete=d.incomplete,
        domain_errors=list(d.errors),
    )


## Collections


def sources(entries: list[Entry], run_ctx: S.RunCtx, now: datetime) -> list[S.Source]:
    out: list[S.Source] = []
    for e in entries:
        src = to_source(e, run_ctx, now)
        if src is not None:
            out.append(src)
    return out


def assessments(
    entries: list[Entry], run_ctx: S.RunCtx, research_id: int
) -> list[S.Assessment]:
    out: list[S.Assessment] = []
    for e in entries:
        a = to_assessment(e, run_ctx, research_id)
        if a is not None:
            out.append(a)
    return out


## Run


def _assessed(entries: list[Entry]) -> list[Assessed]:
    return [e.state for e in entries if isinstance(e.state, Assessed)]


def guard_failures(entries: list[Entry]) -> list[str]:
    failed = {g for a in _assessed(entries) for g, v in a.guards.items() if v is None}
    return sorted(failed)


def domain_failed(entries: list[Entry]) -> bool:
    assessed = _assessed(entries)
    return bool(assessed) and all(a.domain is None for a in assessed)


def tier_counts(entries: list[Entry]) -> dict[str, int]:
    counts = {t.name: 0 for t in Tier}
    for a in _assessed(entries):
        tier = final_tier(a)
        if tier is not None and a.participant_code is not None:
            counts[tier.name] += 1
    return counts


def run_counts(
    entries: list[Entry], *, n_written: int = 0, n_superseded: int = 0
) -> S.RunCounts:
    states = [e.state for e in entries]
    return S.RunCounts(
        n_listed=len(entries),
        n_new=sum(e.diff == "new" for e in entries),
        n_changed=sum(e.diff == "changed" for e in entries),
        n_fetched=sum(isinstance(s, Fetched | Assessed) for s in states),
        n_invalid=sum(isinstance(s, Invalid) for s in states),
        n_unlinked=sum(a.participant_code is None for a in _assessed(entries)),
        n_written=n_written,
        n_failed=sum(source_status(e) == "failed" for e in entries),
        n_superseded=n_superseded,
        tier_counts=tier_counts(entries),
        guard_failures=guard_failures(entries),
        domain_failed=domain_failed(entries),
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
