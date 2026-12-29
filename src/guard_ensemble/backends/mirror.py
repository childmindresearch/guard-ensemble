# ruff: noqa: UP045
import json
import re
from datetime import datetime, timedelta
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal, Optional, Self

import boto3
import structlog
from botocore.config import Config
from guard_ensemble_core import runtime
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = structlog.stdlib.get_logger()

if TYPE_CHECKING:
    from types_boto3_s3 import S3Client
    from types_boto3_s3.type_defs import ObjectTypeDef


class Env(BaseSettings):
    model_config = SettingsConfigDict(case_sensitive=True, env_prefix="MIRROR_")

    DATA_BUCKET: str
    RESEARCH_ID: int

    DATA_PROFILE: Optional[str] = None
    DATA_ACCESS_SECRET_ARN: Optional[str] = None

    @model_validator(mode="after")
    def check_auth(self) -> Self:
        if not (self.DATA_PROFILE or self.DATA_ACCESS_SECRET_ARN):
            raise runtime.ConfigError(
                "Missing required environment variable: expected one of "
                "'MIRROR_DATA_PROFILE' or 'MIRROR_DATA_ACCESS_SECRET_ARN'"
            )
        return self


@lru_cache(maxsize=1)
def with_env() -> Env:
    return Env()


FETCH_WORKERS = 32


TEXT_ENTRY_TYPES = frozenset({"Written", "Guided"})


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
    source: Literal["mirror"] = "mirror"
    key: str
    etag: str
    last_modified: datetime
    user_id: int
    entry_id: int
    remix: str
    pulled_at: datetime
    entry_type: str
    extension: str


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


def is_text_entry(d: MirrorMetadata | MirrorEntry) -> bool:
    return d.entry_type in TEXT_ENTRY_TYPES


def participant_code(entry: MirrorEntry, research_id: int) -> str | None:
    for r in entry.user.user_research or []:
        if r.research_id == research_id:
            return r.platform_external_id
    return None


def flags(entry: MirrorEntry) -> dict[str, bool]:
    extra = entry.model_extra or {}
    return {
        "concerning": bool(extra.get("concerning")),
        "high_risk": bool(extra.get("high_risk")),
    }


## S3


def get_ro_access_secret():
    secret_arn = with_env().DATA_ACCESS_SECRET_ARN
    if not secret_arn:
        raise RuntimeError(
            "Failed to access Mirror data: MIRROR_DATA_ACCESS_SECRET_ARN "
            "environment variable is unset"
        )

    secrets_client = boto3.client("secretsmanager")
    secret_resp = secrets_client.get_secret_value(SecretId=secret_arn)
    creds = json.loads(secret_resp["SecretString"])
    access_key_id = creds["msm-mirror-data-access-key"]
    secret_access_key = creds["msm-mirror-data-secret-access-key"]
    return (access_key_id, secret_access_key)


def create_s3_client() -> S3Client:
    profile = with_env().DATA_PROFILE
    if profile:
        return boto3.Session(profile_name=profile).client("s3")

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


def re_dict(pattern: re.Pattern[str], string: str) -> dict[str, Any] | None:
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


def scan(since: datetime | None = None) -> list[MirrorMetadata]:
    bucket = with_env().DATA_BUCKET
    s3 = create_s3_client()
    paginator = s3.get_paginator("list_objects_v2")
    return parse_listing([
        obj
        for page in paginator.paginate(Bucket=bucket)
        for obj in page.get("Contents", [])
        if since is None or obj["LastModified"] >= since - timedelta(minutes=10)
    ])


def fetch_entry(s3_client: S3Client, meta: MirrorMetadata) -> MirrorEntry | None:
    bucket = with_env().DATA_BUCKET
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
