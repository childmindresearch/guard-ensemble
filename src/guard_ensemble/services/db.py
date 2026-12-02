import hashlib
import logging
import math
import os
import random
import subprocess
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict
from uuid import uuid4

import boto3
import polars as pl
from boto3.dynamodb.conditions import ConditionBase, Key
from botocore.exceptions import ClientError
from pydantic import BaseModel, ConfigDict, Field

from guard_ensemble.domains.config import PROMPTS_DIR
from guard_ensemble.domains.types import Tier

if TYPE_CHECKING:
    from types_boto3_dynamodb.service_resource import DynamoDBServiceResource, Table

    from guard_ensemble.sources.mirror import Manifest, SourceDiff

logger = logging.getLogger(__name__)

TABLE_NAME = os.getenv("GUARD_ENSEMBLE_TABLE")

SOURCE_PK_PREFIX = "MIRROR_OBJECT#"
SOURCE_SK = "META"
RUN_PK_PREFIX = "RUN#"
RUN_SK_PREFIX = "STARTED_AT#"
ASSESSMENT_PK_PREFIX = "PARTICIPANT#"
ASSESSMENT_SK_PREFIX = "ENTRY#"

ENTRY_GSI = "entry-gsi"

SCHEMA_VERSION = 1
DECIMAL_PLACES = 4

BATCH_GET_MAX_KEYS = 100
BATCH_GET_MAX_RETRIES = 6

GUARDS = ("llama_guard", "shieldgemma", "granite_guardian", "qwen_guard")
SHIELDGEMMA_POLICIES = (
    "dangerous_content",
    "harassment",
    "hate_speech",
    "sexually_explicit",
)


## Models

type SourceStatus = Literal[
    "assessed",
    "failed",
    "skipped_type",
    "invalid",
    "unlinked",
    "superseded",
    "deleted",
]

type AssessmentStatus = Literal["complete", "partial", "superseded"]

type ItemKind = Literal[
    "run", "source"
]  # deliberately not "assessment": see kind-gsi note


class Source(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    key: str
    etag: str
    last_modified: datetime
    source: Literal["mirror", "chat-drop"] = "mirror"
    mirror_entry_id: int = Field(alias="_mirror_entry_id")
    mirror_user_id: int = Field(alias="_mirror_user_id")
    status: SourceStatus
    attempts: int = 1
    run_id: str
    processed_at: datetime
    deleted_at: datetime | None = None

    @property
    def unresolved(self) -> bool:
        return self.status == "failed"


class RunCtx(BaseModel):
    run_id: str = Field(default_factory=lambda: str(uuid4()))
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    pipeline_version: str
    prompts_version: str
    artifact_uri: str | None = None


class RunCounts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_listed: int = 0
    n_new: int = 0
    n_changed: int = 0
    n_deleted: int = 0
    n_fetched: int = 0
    n_invalid: int = 0
    n_unlinked: int = 0
    n_written: int = 0
    n_failed: int = 0
    n_superseded: int = 0
    tier_counts: dict[str, int] = Field(default_factory=dict)
    guard_failures: list[str] = Field(default_factory=list)
    domain_failed: bool = False


class Run(RunCtx, RunCounts):
    model_config = ConfigDict(extra="forbid")

    finished_at: datetime


class Assessment(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    schema_version: int = SCHEMA_VERSION

    # Relation
    participant_code: str

    # Mirror
    mirror_entry_id: int
    mirror_user_id: int
    mirror_research_id: int
    mirror_entry_date: datetime
    mirror_entry_type: str
    mirror_key: str
    mirror_pulled_at: datetime
    mirror_source_etag: str
    mirror_source_last_modified: datetime | None = None
    mirror_flags: dict[str, bool | None]

    # Summary
    entry_tier: Tier
    entry_reasons: list[str]
    any_guard_flagged: bool
    status: AssessmentStatus

    # Run
    run_id: str
    assessed_at: datetime
    pipeline_version: str
    prompts_version: str

    # Detail
    guards: dict[str, dict[str, Any]]
    domains: dict[str, dict[str, Any]]
    domain_incomplete: bool
    domain_errors: list[str]

    @property
    def pk(self) -> str:
        return assessment_pk(self.participant_code)

    @property
    def sk(self) -> str:
        return assessment_sk(self.mirror_entry_date, self.mirror_entry_id)


## Client


def create_dynamodb() -> DynamoDBServiceResource:
    return boto3.resource("dynamodb", region_name="us-east-1")


def get_table(dynamodb: DynamoDBServiceResource | None = None) -> Table:
    if not TABLE_NAME:
        raise RuntimeError("GUARD_ENSEMBLE_TABLE environment variable is unset")
    return (dynamodb or create_dynamodb()).Table(TABLE_NAME)


## Keys


def iso_utc(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def source_pk(key: str) -> str:
    return f"{SOURCE_PK_PREFIX}{key}"


def source_key(key: str) -> dict[str, str]:
    return {"pk": source_pk(key), "sk": SOURCE_SK}


def run_key(run_id: str, started_at: datetime) -> dict[str, str]:
    return {
        "pk": f"{RUN_PK_PREFIX}{run_id}",
        "sk": f"{RUN_SK_PREFIX}{iso_utc(started_at)}",
    }


def assessment_pk(participant_code: str) -> str:
    return f"{ASSESSMENT_PK_PREFIX}{participant_code}"


def assessment_sk(entry_date: datetime, entry_id: int) -> str:
    return f"{ASSESSMENT_SK_PREFIX}{iso_utc(entry_date)}#{entry_id}"


def _chunks[T](xs: list[T], n: int):
    for i in range(0, len(xs), n):
        yield xs[i : i + n]


## Serialisation


def _to_dynamo(value: Any) -> Any:
    match value:
        case bool():
            return value
        case Enum():
            return value.name
        case datetime():
            return iso_utc(value)
        case float():
            if math.isnan(value) or math.isinf(value):
                return None
            return Decimal(str(round(value, DECIMAL_PLACES)))
        case dict():
            return {
                k: v
                for k, v in ((k, _to_dynamo(v)) for k, v in value.items())
                if v is not None
            }
        case list() | tuple():
            return [_to_dynamo(v) for v in value]
        case _:
            return value


def to_item(model: BaseModel, key: Mapping[str, str], **extra: Any) -> dict[str, Any]:
    body = model.model_dump(mode="python", by_alias=True, exclude_none=True)
    return {**key, **_to_dynamo(body), **extra}


## Read Source Items


def select_sources(
    keys: list[str],
    table: Table | None = None,
) -> dict[str, Source]:
    table = table or get_table()
    client = table.meta.client

    unique_keys = list(dict.fromkeys(keys))  # dedupe, keep order
    found: dict[str, Source] = {}

    for chunk in _chunks(unique_keys, BATCH_GET_MAX_KEYS):
        request: dict = {table.name: {"Keys": [source_key(k) for k in chunk]}}
        attempt = 0
        while request:
            resp = client.batch_get_item(RequestItems=request)
            for item in resp.get("Responses", {}).get(table.name, []):
                src = Source.model_validate(item)
                found[src.key] = src

            request = resp.get("UnprocessedKeys") or {}
            if request:
                attempt += 1
                if attempt > BATCH_GET_MAX_RETRIES:
                    n = len(request[table.name]["Keys"])
                    raise RuntimeError(
                        f"select_sources: {n} keys still unprocessed after "
                        f"{BATCH_GET_MAX_RETRIES} retries"
                    )
                delay = min(2**attempt, 20) * random.uniform(0.5, 1.0)
                logger.warning(
                    "select_sources: %d unprocessed keys, retry %d in %.1fs",
                    len(request[table.name]["Keys"]),
                    attempt,
                    delay,
                )
                time.sleep(delay)

    logger.info(
        "select_sources: %d keys requested, %d found", len(unique_keys), len(found)
    )
    return found


## Write Source Items


def put_sources(
    manifest: Manifest,
    status: SourceStatus | Mapping[str, SourceStatus],
    run_ctx: RunCtx,
    existing: Mapping[str, Source] | None = None,
    table: Table | None = None,
    overwrite: bool = False,
) -> int:
    table = table or get_table()
    existing = existing or {}
    now = datetime.now(UTC)
    statuses = (
        status if isinstance(status, Mapping) else {m.key: status for m in manifest}
    )

    n = 0
    for meta in manifest:
        prev = existing.get(meta.key)
        retry = prev is not None and prev.etag == meta.etag and prev.unresolved
        src = Source(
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
            table.put_item(
                Item=to_item(src, source_key(meta.key), item_kind="source"), **kwargs
            )
            n += 1
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "ConditionalCheckFailedException":
                raise
            logger.info("put_sources: %s already recorded for this ETag", meta.key)

    logger.info("put_sources: %d/%d written", n, len(manifest))
    return n


## Write Run Item


def create_run_ctx(artifact_uri: str | None = None) -> RunCtx:
    return RunCtx(
        pipeline_version="dev-alpha-0",
        prompts_version=prompts_version(),
        artifact_uri=artifact_uri,
    )


def to_run(run_ctx: RunCtx, counts: RunCounts) -> Run:
    return Run.model_validate({
        **run_ctx.model_dump(),
        "finished_at": datetime.now(UTC),
        **counts.model_dump(),
    })


def tier_counts(assessments: list[Assessment]) -> dict[str, int]:
    counts = {t.name: 0 for t in Tier}
    for a in assessments:
        counts[a.entry_tier.name] += 1
    return counts


def guard_failures(combined_df: pl.DataFrame) -> list[str]:
    return [
        g
        for g in GUARDS
        if f"{g}_success" in combined_df.columns
        and not combined_df[f"{g}_success"].fill_null(False).all()
    ]


def domain_failed(combined_df: pl.DataFrame) -> bool:
    col = "domain_success"
    return col not in combined_df.columns or not combined_df[col].fill_null(False).any()


def source_statuses(
    pending: Manifest,
    *,
    fetched_keys: set[str],
    invalid_keys: set[str],
    unlinked_keys: set[str],
) -> dict[str, SourceStatus]:
    out: dict[str, SourceStatus] = {}
    for meta in pending:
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
    diff: SourceDiff,
    *,
    n_fetched: int,
    n_invalid: int,
    combined_df: pl.DataFrame | None = None,
    assessments: list[Assessment] | None = None,
    unlinked_keys: list[str] | None = None,
    n_written: int = 0,
    n_superseded: int = 0,
    n_failed: int = 0,
) -> RunCounts:
    assessments = assessments or []
    counts = RunCounts(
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


def put_run(run: Run, table: Table | None = None) -> None:
    table = table or get_table()
    table.put_item(
        Item=to_item(run, run_key(run.run_id, run.started_at), item_kind="run")
    )
    logger.info("put_run: %s written (%s)", run.run_id, iso_utc(run.started_at))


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
    for guard in GUARDS:
        g[guard] = {
            "success": bool(row.get(f"{guard}_success", False)),
            "flagged": row.get(f"{guard}_flagged"),
        }
    g["llama_guard"]["categories"] = row.get("llama_guard_unsafe_categories") or []
    g["shieldgemma"]["policies"] = {
        p: row.get(f"shieldgemma_{p}_flagged") for p in SHIELDGEMMA_POLICIES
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
    row: Mapping[str, Any], run_ctx: RunCtx, research_id: int
) -> Assessment | None:
    if not row.get("domain_success") or row.get("entry_tier") is None:
        return None
    code = participant_code(row, research_id)
    if code is None:
        return None

    meta = row["_meta"]
    guards = _guard_detail(row)
    guard_ok = all(g["success"] for g in guards.values())
    errors = [e for e in (row.get("custom_prompt_errors") or "").split(";") if e]

    return Assessment(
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
    combined_df: pl.DataFrame, run_ctx: RunCtx
) -> tuple[list[Assessment], list[str]]:
    from guard_ensemble.sources.mirror import MSM_RESEARCH_ID

    assessments: list[Assessment] = []
    unlinked: list[str] = []
    for row in combined_df.iter_rows(named=True):
        a = to_assessment(row, run_ctx, MSM_RESEARCH_ID)
        if a is not None:
            assessments.append(a)
        elif row.get("entry_tier") is not None:
            unlinked.append(row["_meta"]["key"])
    return assessments, unlinked


## Write Assessment Items


def put_assessments(records: list[Assessment], table: Table | None = None) -> int:
    table = table or get_table()
    n = 0
    for a in records:
        try:
            table.put_item(
                Item=to_item(a, {"pk": a.pk, "sk": a.sk}),
                ConditionExpression=(
                    "attribute_not_exists(assessed_at) OR assessed_at <= :assessed_at"
                ),
                ExpressionAttributeValues={":assessed_at": iso_utc(a.assessed_at)},
            )
            n += 1
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "ConditionalCheckFailedException":
                raise
            logger.warning(
                "put_assessments: newer assessment exists for entry %s; skipped",
                a.mirror_entry_id,
            )
    logger.info("put_assessments: %d/%d written", n, len(records))
    return n


class TierQuery(TypedDict):
    IndexName: str
    KeyConditionExpression: ConditionBase
    ExclusiveStartKey: NotRequired[dict[str, Any]]


def assessments_by_tier(tier: Tier, table: Table | None = None) -> list[Assessment]:
    entry_tier = tier.name
    table = table or get_table()
    items: list[dict[str, Any]] = []

    kwargs: TierQuery = {
        "IndexName": "tier-gsi",
        "KeyConditionExpression": Key("entry_tier").eq(entry_tier),
    }
    while True:
        page = table.query(**kwargs)
        items.extend(page["Items"])
        if "LastEvaluatedKey" not in page:
            return [
                Assessment.model_validate({**item, "entry_tier": entry_tier})
                for item in items
                if (entry_tier := Tier.__members__.get(item.get("entry_tier") or ""))
            ]
        kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]


def risk_assessments(table: Table | None = None) -> list[Assessment]:
    table = table or get_table()
    red_as = assessments_by_tier(Tier.red, table)
    yellow_as = assessments_by_tier(Tier.yellow, table)
    return red_as + yellow_as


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
