# ruff: noqa: UP045
import hashlib
import json
import re
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal, Optional, cast

import boto3
import structlog
from botocore.config import Config
from pydantic import BaseModel, Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from guard_ensemble.backends.bucket_drop import data as T

logger = structlog.stdlib.get_logger()

if TYPE_CHECKING:
    from types_boto3_s3 import S3Client
    from types_boto3_s3.type_defs import ObjectTypeDef


class Env(BaseSettings):
    model_config = SettingsConfigDict(case_sensitive=True, env_prefix="BUCKET_DROP_")

    DATA_BUCKET: str
    DATA_KEY_PREFIX: str = "raw/studies/study-msm-1a-2/"


@lru_cache(maxsize=1)
def with_env() -> Env:
    return Env()


FETCH_WORKERS = 32


KEY_RE = re.compile(
    r"^raw/studies/"
    r"study-(?P<study_id>[A-Za-z0-9-]+)/"
    r"sub-[A-Za-z0-9-]+/"
    r"(?:tp-week-\d{3}/)?"
    r"sub-(?P<participant_code>[A-Za-z0-9-]+)"
    r"(?:_tp-week-(?P<week>\d{3}))?"
    r"_(?P<service>chatgpt|chatgpt_v2|claude|gemini)"
    r"_(?P<validated>validated)"
    r"_(?P<truncated>truncated)"
    r"_(?P<timestamp>\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}Z)"
    r"_(?P<nonce>[A-Za-z0-9]+)"
    r"\.json$",
    re.ASCII,
)


def create_s3_client() -> S3Client:
    return boto3.client("s3", config=Config(max_pool_connections=FETCH_WORKERS))


def re_dict(pattern: re.Pattern[str], string: str) -> dict[str, Any] | None:
    result = pattern.search(string)
    return result.groupdict() if result else None


class S3ObjectMetadata(BaseModel):
    study_id: str = Field(alias="study-id")
    submission_id: str = Field(alias="submission-id")
    participant_code: str = Field(alias="study-participant-code")


class ChatLogMetadata(BaseModel):
    source: Literal["bucket-drop"] = "bucket-drop"
    key: str
    etag: str
    last_modified: datetime

    study_id: str
    participant_code: str
    week: Optional[int] = None
    service: str
    validated: bool
    truncated: bool
    timestamp: datetime
    nonce: str


class UserPrompt(BaseModel):
    service: Literal["chatgpt", "claude", "gemini"]
    text: str
    timestamp: datetime
    text_sha256: str
    n_chars: int
    loc: str

    study_id: str
    participant_code: str
    submission_id: str


def extract_user_prompts(
    obj_meta: S3ObjectMetadata, data: Any
) -> list[UserPrompt] | None:
    prompts: list[UserPrompt] = []

    base = {
        "study_id": obj_meta.study_id,
        "submission_id": obj_meta.submission_id,
        "participant_code": obj_meta.participant_code,
    }

    chat_log = T.classify(data)

    if chat_log is None:
        return None

    service, log = chat_log

    if service == "claude":
        for ci, c in enumerate(cast(list[T.ClaudeConversation], log)):
            for mi, m in enumerate(c.chat_messages):
                text = m.text.strip()

                if not text or not m.created_at or m.sender != "human":
                    continue

                try:
                    timestamp = datetime.fromisoformat(m.created_at).astimezone(UTC)
                except ValueError:
                    continue

                text_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()

                prompts.append(
                    UserPrompt(
                        **base,
                        service="claude",
                        text=text,
                        timestamp=timestamp,
                        text_sha256=text_sha256,
                        n_chars=len(text),
                        loc=f"/{ci}/chat_messages/{mi}/text",
                    )
                )

    if service == "chatgpt":
        for ci, c in enumerate(cast(list[T.ChatGPTConversation], log)):
            if c.mapping is None:
                continue

            for mk, m in c.mapping.items():
                msg = m.message
                if (
                    msg is None
                    or msg.author.role != "user"
                    or msg.create_time is None
                    or msg.content.content_type != "text"
                    or len(msg.content.parts) == 0
                    or not isinstance(msg.content.parts[0], str)
                ):
                    continue

                t = msg.create_time
                t = t / 1000.0 if t > 1e11 else t

                timestamp = datetime.fromtimestamp(t, UTC)
                text = cast(str, msg.content.parts[0]).strip()

                if not text:
                    continue

                text_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()

                prompts.append(
                    UserPrompt(
                        **base,
                        service="chatgpt",
                        text=text,
                        timestamp=timestamp,
                        text_sha256=text_sha256,
                        n_chars=len(text),
                        loc=f"/{ci}/mapping/{mk}/message/content/parts/0",
                    )
                )

    if service == "chatgpt_v2":
        for ci, c in enumerate(cast(list[T.ChatGPTConversationV2], log)):
            for mi, m in enumerate(c.messages):
                text = m.message.strip()

                if m.timestampUtc is None or not text or m.role != "user":
                    continue

                try:
                    timestamp = datetime.fromisoformat(m.timestampUtc).astimezone(UTC)
                except ValueError:
                    continue

                text_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()

                prompts.append(
                    UserPrompt(
                        **base,
                        service="chatgpt",
                        text=text,
                        timestamp=timestamp,
                        text_sha256=text_sha256,
                        n_chars=len(text),
                        loc=f"/{ci}/messages/{mi}/message",
                    )
                )

    if service == "gemini":
        for pi, p in enumerate(cast(list[T.GeminiPrompt], log)):
            if p.time is None or not p.title.startswith("Prompted "):
                continue

            try:
                timestamp = datetime.fromisoformat(p.time).astimezone(UTC)
            except ValueError:
                continue

            text = p.title.removeprefix("Prompted ").strip()

            if not text:
                continue

            text_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()

            prompts.append(
                UserPrompt(
                    **base,
                    service="gemini",
                    text=text,
                    timestamp=timestamp,
                    text_sha256=text_sha256,
                    n_chars=len(text),
                    loc=f"/{pi}/title",
                )
            )

    return prompts


def parse_listing(objs: list[ObjectTypeDef]) -> list[ChatLogMetadata]:
    return [
        ChatLogMetadata.model_validate({
            "study_id": d["study_id"],
            "participant_code": d["participant_code"],
            "week": int(d["week"]) if d["week"] else None,
            "service": d["service"],
            "validated": True,
            "truncated": True,
            "timestamp": datetime.strptime(
                d["timestamp"], "%Y-%m-%dT%H-%M-%SZ"
            ).replace(tzinfo=UTC),
            "nonce": d["nonce"],
            "key": o["Key"],
            "etag": o["ETag"],
            "last_modified": o["LastModified"],
        })
        for o in objs
        if (d := re_dict(KEY_RE, o["Key"]))
    ]


def scan(since: datetime | None = None) -> list[ChatLogMetadata]:
    s3 = create_s3_client()
    paginator = s3.get_paginator("list_objects_v2")
    return parse_listing([
        obj
        for page in paginator.paginate(
            Bucket=with_env().DATA_BUCKET, Prefix=with_env().DATA_KEY_PREFIX
        )
        for obj in page.get("Contents", [])
        if since is None or obj["LastModified"] >= since - timedelta(minutes=10)
    ])


def fetch_user_prompts(
    s3_client: S3Client,
    meta: ChatLogMetadata,
) -> list[UserPrompt] | None:
    bucket = with_env().DATA_BUCKET
    resp = s3_client.get_object(Bucket=bucket, Key=meta.key)

    try:
        obj_meta = S3ObjectMetadata.model_validate(resp["Metadata"])
    except ValidationError:
        logger.error(
            "CHAT_LOG_VALIDATION_FAILED",
            message="S3 object metadata failed validation",
            key=meta.key,
            etag=meta.etag,
        )
        return None

    try:
        data = json.loads(resp["Body"].read().decode("utf-8"))
    except json.JSONDecodeError:
        logger.error(
            "CHAT_LOG_VALIDATION_FAILED",
            message="Failed to parse S3 object body as JSON",
            key=meta.key,
            etag=meta.etag,
        )
        return None

    prompts = extract_user_prompts(obj_meta, data)

    if prompts is None:
        logger.error(
            "CHAT_LOG_VALIDATION_FAILED",
            message="Object body failed schema validation",
            key=meta.key,
            etag=meta.etag,
        )
        return None

    if len(prompts) == 0:
        logger.error(
            "USER_PROMPT_EXTRACTION_FAILED",
            message="No user prompts found in chat log",
            key=meta.key,
            etag=meta.etag,
        )
        return None

    return prompts
