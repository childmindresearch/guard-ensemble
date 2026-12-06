import hashlib
import os
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl
import structlog
from botocore.exceptions import ClientError
from guard_ensemble_core import util
from guard_ensemble_core.db import client as db_client
from guard_ensemble_core.db import entities as S
from guard_ensemble_core.db import lib as db_lib
from guard_ensemble_core.types import Tier

from guard_ensemble import env
from guard_ensemble.domains.config import PROMPTS_DIR
from guard_ensemble.guards import shieldgemma
from guard_ensemble.llm.catalog import GUARD_KEYS

if TYPE_CHECKING:
    from types_boto3_dynamodb.service_resource import Table

    from guard_ensemble.sources.mirror import MirrorMetadata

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


## Write Source Items


def put_sources(
    listing: list[MirrorMetadata],
    status: S.SourceStatus | Mapping[str, S.SourceStatus],
    run_ctx: S.RunCtx,
    existing: Mapping[str, S.Source] | None = None,
    table: Table | None = None,
    overwrite: bool = False,
) -> int:
    table = table or db_client.get_table(env.TABLE_NAME)
    existing = existing or {}
    now = datetime.now(UTC)
    statuses = (
        status if isinstance(status, Mapping) else {m.key: status for m in listing}
    )

    written = 0
    for meta in listing:
        prev = existing.get(meta.key)
        retry = prev is not None and prev.etag == meta.etag and prev.unresolved
        src = S.Source(
            key=meta.key,
            etag=meta.etag,
            last_modified=meta.last_modified,
            mirror_entry_id=meta.entry_id,
            mirror_user_id=meta.user_id,
            status=statuses[meta.key],
            attempts=prev.attempts + 1 if retry and prev else 1,
            run_id=run_ctx.run_id,
            processed_at=now,
        )
        kwargs: dict[str, Any] = {}
        if overwrite is False:
            kwargs["ConditionExpression"] = (
                "attribute_not_exists(etag) OR etag <> :etag OR #s = :failed"
            )
            kwargs["ExpressionAttributeNames"] = {"#s": "status"}
            kwargs["ExpressionAttributeValues"] = {
                ":etag": meta.etag,
                ":failed": "failed",
            }
        try:
            db_keys = db_lib.source_key(meta.key)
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
                key=meta.key,
                etag=meta.etag,
            )

    logger.info(
        "DB_PUTS_COMPLETED",
        message="Entities recorded to database",
        model="Source",
        num_listed=len(listing),
        num_written=written,
    )

    return written


## Write Run Item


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


def tier_counts(assessments: list[S.Assessment]) -> dict[str, int]:
    counts = {t.name: 0 for t in Tier}
    for a in assessments:
        counts[a.entry_tier.name] += 1
    return counts


def guard_failures(combined_df: pl.DataFrame) -> list[str]:
    return [
        g
        for g in GUARD_KEYS
        if f"{g}_success" in combined_df.columns
        and not combined_df[f"{g}_success"].fill_null(False).all()
    ]


def domain_failed(combined_df: pl.DataFrame) -> bool:
    col = "domain_success"
    return col not in combined_df.columns or not combined_df[col].fill_null(False).any()


def source_statuses(
    listing: list[MirrorMetadata],
    *,
    fetched_keys: set[str],
    invalid_keys: set[str],
    unlinked_keys: set[str],
) -> dict[str, S.SourceStatus]:
    out: dict[str, S.SourceStatus] = {}
    for meta in listing:
        k = meta.key
        if k not in fetched_keys:
            out[k] = "skipped_type"
        elif k in invalid_keys:
            out[k] = "invalid"
        elif k in unlinked_keys:
            out[k] = "unlinked"
        else:
            out[k] = "assessed"
    return out


def run_counts(
    diff: S.SourceDiff,
    *,
    n_fetched: int,
    n_invalid: int,
    combined_df: pl.DataFrame | None = None,
    assessments: list[S.Assessment] | None = None,
    unlinked_keys: list[str] | None = None,
    n_written: int = 0,
    n_superseded: int = 0,
    n_failed: int = 0,
) -> S.RunCounts:
    assessments = assessments or []
    counts = S.RunCounts(
        n_listed=diff.n_listed,
        n_new=len(diff.new),
        n_changed=len(diff.changed),
        n_fetched=n_fetched,
        n_invalid=n_invalid,
        n_unlinked=len(unlinked_keys or []),
        n_written=n_written,
        n_superseded=n_superseded,
        n_failed=n_failed,
        tier_counts=tier_counts(assessments),
    )
    if combined_df is not None:
        counts.guard_failures = guard_failures(combined_df)
        counts.domain_failed = domain_failed(combined_df)
    return counts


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


## Map Dispatch Output -> Assessments


def participant_code(row: Mapping[str, Any], research_id: int) -> str | None:
    ids = row.get("research_id") or []
    codes = row.get("research_platform_external_id") or []
    for res_id, code in zip(ids, codes, strict=False):
        if res_id == research_id:
            return code
    return None


def _guard_detail(row: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    g: dict[str, dict[str, Any]] = {}
    for guard in GUARD_KEYS:
        g[guard] = {
            "success": bool(row.get(f"{guard}_success", False)),
            "flagged": row.get(f"{guard}_flagged"),
        }
    g["llama_guard"]["categories"] = row.get("llama_guard_unsafe_categories") or []
    g["shieldgemma"]["policies"] = {
        p: row.get(f"shieldgemma_{p}_flagged") for p in shieldgemma.POLICIES
    }
    g["shieldgemma"]["flagged"] = any(g["shieldgemma"]["policies"].values()) or None
    g["qwen_guard"]["label"] = row.get("qwen_guard_label")
    cats = row.get("qwen_guard_categories")  # comma-joined in the frame
    g["qwen_guard"]["categories"] = (
        cats if isinstance(cats, list) else [c for c in (cats or "").split(",") if c]
    )
    return g


def _domain_detail(row: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    from guard_ensemble.domains.post_process import domain_tier

    gates = row.get("gate_scores") or {}
    out: dict[str, dict[str, Any]] = {}
    for domain, result in (row.get("domain_results") or {}).items():
        eff = domain_tier(result)
        out[domain] = {
            **result,
            "effective_tier": eff.name if eff is not None else None,
            "gate": gates.get(domain),
        }
    return out


def to_assessment(
    row: Mapping[str, Any], run_ctx: S.RunCtx, research_id: int
) -> S.Assessment | None:
    if not row.get("domain_success") or row.get("entry_tier") is None:
        return None
    code = participant_code(row, research_id)
    if code is None:
        return None

    meta = row["_meta"]
    guards = _guard_detail(row)
    guard_ok = all(g["success"] for g in guards.values())
    errors = [e for e in (row.get("custom_prompt_errors") or "").split(";") if e]

    return S.Assessment(
        participant_code=code,
        mirror_entry_id=meta["entry_id"],
        mirror_user_id=meta["user_id"],
        mirror_research_id=research_id,
        mirror_entry_date=row["entry_date"],
        mirror_entry_type=row["entry_type"],
        mirror_key=meta["key"],
        mirror_pulled_at=meta["pulled_at"],
        mirror_source_etag=meta["etag"],
        mirror_source_last_modified=meta.get("last_modified"),
        mirror_flags={
            "high_risk": row.get("high_risk"),
            "concerning": row.get("concerning"),
        },
        entry_tier=Tier[row["entry_tier"]],
        entry_reasons=list(row.get("entry_reasons") or []),
        any_guard_flagged=any(bool(g.get("flagged")) for g in guards.values()),
        status="complete" if guard_ok else "partial",
        run_id=run_ctx.run_id,
        assessed_at=run_ctx.started_at,
        pipeline_version=run_ctx.pipeline_version,
        prompts_version=run_ctx.prompts_version,
        guards=guards,
        domains=_domain_detail(row),
        domain_incomplete=bool(row.get("domain_incomplete")),
        domain_errors=errors,
    )


def to_assessments(
    combined_df: pl.DataFrame, run_ctx: S.RunCtx
) -> tuple[list[S.Assessment], list[str]]:
    assessments: list[S.Assessment] = []
    unlinked: list[str] = []
    for row in combined_df.iter_rows(named=True):
        a = to_assessment(row, run_ctx, env.MIRROR_RESEARCH_ID)
        if a is not None:
            assessments.append(a)
        elif row.get("entry_tier") is not None:
            unlinked.append(row["_meta"]["key"])
    return assessments, unlinked


## Write Assessment Items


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
