# ruff: noqa: UP045
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Optional

import boto3
import polars as pl
import structlog
from botocore.config import Config
from pydantic import BaseModel, ConfigDict, ValidationError

from guard_ensemble import env, util

logger = structlog.stdlib.get_logger()

if TYPE_CHECKING:
    from types_boto3_s3 import S3Client
    from types_boto3_s3.type_defs import ListObjectsV2RequestTypeDef, ObjectTypeDef


FETCH_WORKERS = 32


class MirrorEntryResearch(BaseModel):
    model_config = ConfigDict(extra="allow")

    research_id: int
    research_uid: str
    research_name: str
    created_on: datetime
    external_id: Optional[str] = None
    platform_external_id: Optional[str] = None


class MirrorEntryUser(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: int
    is_opted_in: Optional[bool] = None
    pronouns: Optional[str] = None
    region: Optional[str] = None
    zipcode: Optional[str] = None
    user_research: Optional[list[MirrorEntryResearch]] = []


class MirrorEntryMoodCheck(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: int
    created_on: datetime
    mood_type: Optional[str] = None
    pleasant_scale: Optional[float] = None
    energy_scale: Optional[float] = None
    description: Optional[str] = None


class MirrorEntry(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: int
    created_on: datetime
    text: str
    entry_type: str
    user: MirrorEntryUser
    mood_check: Optional[MirrorEntryMoodCheck] = None
    remix: Optional[list] = None
    transcription: Optional[str] = None
    summary: Optional[str] = None
    summary_en: Optional[str] = None
    prompt_en: Optional[str] = None
    prompt_lang: Optional[str] = None
    hidden: Optional[bool] = None
    summary_feedback: Optional[str] = None
    video_entry_type: Optional[str] = None
    presigned_url: Optional[str] = None
    summary_status: Optional[str] = None
    transcription_status: Optional[str] = None
    num_words: Optional[int] = None
    num_images_attached: Optional[int] = None
    num_drawings_attached: Optional[int] = None
    length_audio_or_video: Optional[float] = None
    vibe_check_after: Optional[float] = None
    was_reviewed: Optional[bool] = None
    remix_status: Optional[str] = None
    high_risk: Optional[bool] = None
    concerning: Optional[bool] = None
    recorded_on: Optional[datetime] = None
    media_location: Optional[str] = None


KEY_RE = re.compile(
    r"sub_(?P<user_id>\d+)"
    r"-entry_(?P<entry_id>\d+)"
    r"-remix_(?P<remix>\w+)"
    r"-timestamp_(?P<pulled_at>\d+)"
    r"-(?P<entry_type>[A-Za-z]+)"
    r"\.(?P<extension>\w+)$",
    re.ASCII,
)


class MirrorMetadata(BaseModel):
    key: str
    etag: str
    last_modified: datetime
    user_id: int
    entry_id: int
    remix: str
    pulled_at: datetime
    entry_type: str
    extension: str


class MirrorObject(BaseModel):
    meta: MirrorMetadata
    entry: MirrorEntry


def get_ro_access_secret():
    if not env.MIRROR_DATA_ACCESS_SECRET_ARN:
        raise RuntimeError(
            "Failed to access Mirror data: MIRROR_DATA_ACCESS_SECRET_ARN "
            "environment variable is unset"
        )

    secrets_client = boto3.client("secretsmanager")
    secret_resp = secrets_client.get_secret_value(
        SecretId=env.MIRROR_DATA_ACCESS_SECRET_ARN
    )
    creds = json.loads(secret_resp["SecretString"])
    access_key_id = creds["msm-mirror-data-access-key"]
    secret_access_key = creds["msm-mirror-data-secret-access-key"]
    return (access_key_id, secret_access_key)


def create_s3_client() -> S3Client:
    if env.MIRROR_DATA_PROFILE:
        return boto3.Session(profile_name=env.MIRROR_DATA_PROFILE).client("s3")

    access_key_id, secret_access_key = get_ro_access_secret()
    return boto3.client(
        "s3",
        region_name="us-east-1",
        aws_access_key_id=access_key_id,
        aws_secret_access_key=secret_access_key,
        config=Config(max_pool_connections=FETCH_WORKERS),
    )


def datetime_from_str_ts(ts: str):
    return datetime.fromtimestamp(int(ts) / 1000)


def convert_pulled_at(listing: list[dict]):
    return [
        {**meta, "pulled_at": datetime_from_str_ts(meta["pulled_at"])}
        for meta in listing
    ]


def re_dict(pattern: re.Pattern[str], string: str):
    result = pattern.search(string)
    return result.groupdict() if result else None


def parse_listing(objs: list[ObjectTypeDef]) -> list[MirrorMetadata]:
    return [
        MirrorMetadata.model_validate({
            **d,
            "key": o["Key"],
            "etag": o["ETag"],
            "last_modified": o["LastModified"],
        })
        for o in objs
        if (d := re_dict(KEY_RE, o["Key"]))
    ]


TEXT_ENTRY_TYPES = frozenset({"Written", "Guided"})


def entry_in_study(entry: MirrorEntry):
    return env.MIRROR_RESEARCH_ID in [
        r.research_id for r in entry.user.user_research or []
    ]


def fetch_entry(
    s3_client: S3Client, meta: MirrorMetadata, *, bucket: str = env.MIRROR_DATA_BUCKET
) -> MirrorEntry | None:
    resp = s3_client.get_object(Bucket=bucket, Key=meta.key)
    data = json.loads(resp["Body"].read().decode("utf-8"))
    try:
        return MirrorEntry(**data)
    except ValidationError as e:
        logger.error(
            "MIRROR_VALIDATION_FAILED",
            message="Object body failed validation",
            errors=json.loads(e.json(include_url=False, include_input=False)),
            key=meta.key,
            etag=meta.etag,
        )
        return None


def fetch_objects(
    listing: list[MirrorMetadata],
    *,
    bucket: str = env.MIRROR_DATA_BUCKET,
    curr_len: int = 0,
    limit: int | None = None,
    max_workers: int = FETCH_WORKERS,
) -> list[MirrorObject]:
    s3_client = create_s3_client()

    candidates = [m for m in listing if m.entry_type in TEXT_ENTRY_TYPES]
    skipped = len(listing) - len(candidates)
    invalid = 0
    objects: list[MirrorObject] = []

    def fetch_one(meta: MirrorMetadata) -> MirrorEntry | None:
        return fetch_entry(s3_client, meta, bucket=bucket)

    pool = ThreadPoolExecutor(max_workers=max_workers)
    try:
        for meta, entry in zip(candidates, pool.map(fetch_one, candidates)):
            if entry is None:
                invalid += 1
                continue

            if not entry_in_study(entry):
                skipped += 1
                continue

            objects.append(MirrorObject(meta=meta, entry=entry))

            if limit and (curr_len + len(objects)) >= limit:
                break
    finally:
        pool.shutdown(wait=True, cancel_futures=True)

    logger.info(
        "MIRROR_FETCH_COMPLETED",
        message="Fetched objects from Mirror data bucket",
        num_listed=len(listing),
        num_fetched=len(objects),
        num_skipped=skipped,
        num_invalid=invalid,
    )

    return objects


def pull(
    *, limit: int | None = 500, since: datetime | None = None
) -> list[MirrorObject]:
    s3_client = create_s3_client()

    cont_token = None
    objects = []

    while True:
        kwargs: ListObjectsV2RequestTypeDef = {"Bucket": env.MIRROR_DATA_BUCKET}
        if cont_token:
            kwargs["ContinuationToken"] = cont_token

        list_resp = s3_client.list_objects_v2(**kwargs)

        obj_list = list_resp["Contents"]

        if not obj_list:
            break

        meta = parse_listing(list_resp["Contents"])
        meta_since = [t for t in meta if t.pulled_at > since] if since else meta

        objects.extend(fetch_objects(meta_since, curr_len=len(objects), limit=limit))

        if limit and len(objects) > limit:
            break

        if list_resp.get("IsTruncated"):
            cont_token = list_resp["NextContinuationToken"]
        else:
            break

    return objects


def pull_listing(since: datetime | None = None) -> list[MirrorMetadata]:
    s3 = create_s3_client()
    paginator = s3.get_paginator("list_objects_v2")
    return parse_listing([
        obj
        for page in paginator.paginate(Bucket=env.MIRROR_DATA_BUCKET)
        for obj in page.get("Contents", [])
        if since is None or obj["LastModified"] >= since - timedelta(minutes=10)
    ])


##


def inner_struct_fields(col: str, df: pl.DataFrame):
    dtype = df.schema[col]
    assert isinstance(dtype, pl.List)
    inner = dtype.inner
    assert isinstance(inner, pl.Struct)
    return inner.fields


def research_column(name: str):
    return (
        pl
        .col("research")
        .list.eval(pl.element().struct.field(name))
        .alias(f"research_{name}")
    )


def frame_objects(objects: list[MirrorObject]):
    input = [rec.model_dump() for rec in objects]
    research = pl.col("user").struct.field("user_research").fill_null([])

    df = (
        pl
        .DataFrame(
            input, schema=util.polars_schema(MirrorObject), infer_schema_length=None
        )
        .unnest("entry")
        .with_columns(research=research)
    )

    fields = inner_struct_fields("research", df)

    return (
        df
        .with_columns(research_column(f.name) for f in fields)
        .drop("research")
        .with_columns(
            pl.col("created_on").alias("entry_date"),
            pl.col("user").name.prefix_fields("user_"),
            pl.col("user").alias("_user"),
        )
        .unnest("user")
        .drop("user_user_research")
        .rename({
            "research_research_id": "research_id",
            "research_research_uid": "research_uid",
        })
        .select(pl.exclude("meta"), "meta")
        .rename({"meta": "_meta"})
    )
