# ruff: noqa: UP045
import json
import logging
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Optional

import boto3
import polars as pl
from pydantic import BaseModel, ConfigDict, ValidationError

from guard_ensemble import util
from guard_ensemble.services import db

logger = logging.getLogger()

if TYPE_CHECKING:
    from types_boto3_s3.type_defs import ObjectTypeDef

MSM_RESEARCH_ID = 5

MIRROR_DATA_ACCESS_SECRET_ARN = os.getenv("MIRROR_DATA_ACCESS_SECRET_ARN")
MIRROR_DATA_BUCKET = os.getenv("MIRROR_DATA_BUCKET")

if not MIRROR_DATA_BUCKET:
    logger.critical("Missing `MIRROR_DATA_BUCKET` environment variable")
    sys.exit(1)

DEBUG = False


def config_debug(debug=False):
    global DEBUG
    DEBUG = debug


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


type Manifest = list[MirrorMetadata]


class MirrorRecord(BaseModel):
    meta: MirrorMetadata
    entry: MirrorEntry


def get_ro_access_secret():
    access_key_id_env = os.getenv("MIRROR_DATA_ACCESS_KEY_ID")
    secret_access_key_env = os.getenv("MIRROR_DATA_SECRET_ACCESS_KEY")

    if access_key_id_env and secret_access_key_env:
        return (access_key_id_env, secret_access_key_env)

    if not MIRROR_DATA_ACCESS_SECRET_ARN:
        raise RuntimeError(
            "Failed to access Mirror data: MIRROR_DATA_ACCESS_SECRET_ARN "
            "environment variable is unset"
        )

    secrets_client = boto3.client("secretsmanager")
    secret_resp = secrets_client.get_secret_value(
        SecretId=MIRROR_DATA_ACCESS_SECRET_ARN
    )
    creds = json.loads(secret_resp["SecretString"])
    access_key_id = creds["msm-mirror-data-access-key"]
    secret_access_key = creds["msm-mirror-data-secret-access-key"]
    return (access_key_id, secret_access_key)


def create_s3_client():
    access_key_id, secret_access_key = get_ro_access_secret()
    return boto3.client(
        "s3",
        region_name="us-east-1",
        aws_access_key_id=access_key_id,
        aws_secret_access_key=secret_access_key,
    )


def datetime_from_str_ts(ts: str):
    return datetime.fromtimestamp(int(ts) / 1000)


def convert_pulled_at(manifest: list[dict]):
    return [
        {**meta, "pulled_at": datetime_from_str_ts(meta["pulled_at"])}
        for meta in manifest
    ]


def re_dict(pattern: re.Pattern[str], string: str):
    result = pattern.search(string)
    return result.groupdict() if result else None


def parse_manifest(objs: list[ObjectTypeDef]) -> list[MirrorMetadata]:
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


def entry_in_study(entry: MirrorEntry):
    return MSM_RESEARCH_ID in [r.research_id for r in entry.user.user_research or []]


def fetch_records(
    manifest: list[MirrorMetadata],
    *,
    bucket: str = MIRROR_DATA_BUCKET,
    curr_len: int = 0,
    limit: int | None = None,
) -> list[MirrorRecord]:
    s3_client = create_s3_client()

    records = []
    for meta in manifest:
        if meta.entry_type not in {"Written", "Guided"}:
            if DEBUG:
                print("x", end="", flush=True)
            continue

        object_key = meta.key
        resp = s3_client.get_object(Bucket=bucket, Key=object_key)

        body = resp["Body"].read().decode("utf-8")
        data = json.loads(body)

        entry: MirrorEntry

        try:
            entry = MirrorEntry(**data)
        except ValidationError as e:
            if DEBUG:
                print(f"Validation failed: {e.errors()}")
            continue

        in_study = entry_in_study(entry)
        has_text = data.get("entry_type") in {"Written", "Guided"}

        if in_study and has_text:
            if DEBUG:
                print(".", end="", flush=True)
            records.append(MirrorRecord(meta=meta, entry=entry))

            if limit and (curr_len + len(records)) >= limit:
                break
        else:
            if DEBUG:
                print("x", end="", flush=True)

    return records


def pull(
    *, limit: int | None = 500, since: datetime | None = None
) -> list[MirrorRecord]:
    if not MIRROR_DATA_BUCKET:
        raise ValueError(
            "Failed to pull Mirror data: MIRROR_DATA_BUCKET environment "
            "variable is unset"
        )
    s3_client = create_s3_client()

    cont_token = None
    records = []

    while True:
        kwargs = {"Bucket": MIRROR_DATA_BUCKET}
        if cont_token:
            kwargs["ContinuationToken"] = cont_token

        list_resp = s3_client.list_objects_v2(**kwargs)

        obj_list = list_resp["Contents"]

        if not obj_list:
            break

        meta = parse_manifest(list_resp["Contents"])
        meta_since = [t for t in meta if t.pulled_at > since] if since else meta

        records.extend(fetch_records(meta_since, curr_len=len(records), limit=limit))

        if limit and len(records) > limit:
            break

        if list_resp.get("IsTruncated"):
            cont_token = list_resp["NextContinuationToken"]
        else:
            break

    if DEBUG and len(records) > 0:
        print("pull complete")

    return records


def pull_manifest(since: datetime | None = None) -> list[MirrorMetadata]:
    assert MIRROR_DATA_BUCKET is not None
    s3 = create_s3_client()
    paginator = s3.get_paginator("list_objects_v2")
    return parse_manifest([
        obj
        for page in paginator.paginate(Bucket=MIRROR_DATA_BUCKET)
        for obj in page.get("Contents", [])
        if since is None or obj["LastModified"] > since
    ])


## Diff Sources


@dataclass(frozen=True)
class SourceDiff:
    n_listed: int
    sources: dict[str, db.Source]
    new: Manifest
    changed: Manifest
    retry: Manifest

    @property
    def pending(self) -> Manifest:
        return [*self.new, *self.changed, *self.retry]


def diff_sources(manifest: Manifest, init_all: bool = False) -> SourceDiff:
    sources = db.select_sources([meta.key for meta in manifest])
    new: Manifest = []
    changed: Manifest = []
    retry: Manifest = []
    for meta in manifest:
        src = sources.get(meta.key)
        if src is None:
            new.append(meta)
        elif src.etag != meta.etag:
            changed.append(meta)
        elif src.unresolved or init_all:
            retry.append(meta)
    return SourceDiff(len(manifest), sources, new, changed, retry)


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


def frame_records(records: list[MirrorRecord]):
    input = [rec.model_dump() for rec in records]
    research = pl.col("user").struct.field("user_research").fill_null([])

    df = (
        pl
        .DataFrame(
            input, schema=util.polars_schema(MirrorRecord), infer_schema_length=None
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
