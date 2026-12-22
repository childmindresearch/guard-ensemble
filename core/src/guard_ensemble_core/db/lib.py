import json
import math
from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any

import structlog
from pydantic import BaseModel, TypeAdapter, ValidationError

from guard_ensemble_core import util
from guard_ensemble_core.db import config as db_conf
from guard_ensemble_core.db import entities as S

logger = structlog.stdlib.get_logger()

## Keys


def last_modified_marker_key(source: S.SourceName = "mirror") -> dict[str, str]:
    match source:
        case "mirror":
            pk = db_conf.LAST_MODIFIED_MARKER_PK
        case "bucket-drop":
            pk = db_conf.LAST_MODIFIED_MARKER_BUCKET_DROP_PK
    return {
        "pk": pk,
        "sk": db_conf.LAST_MODIFIED_MARKER_SK,
    }


def source_pk(source: S.SourceName, key: str) -> str:
    match source:
        case "mirror":
            prefix = db_conf.SOURCE_MIRROR_PK_PREFIX
        case "bucket-drop":
            prefix = db_conf.SOURCE_BUCKET_DROP_PK_PREFIX
    return f"{prefix}{key}"


def source_key(source: S.SourceName, key: str) -> dict[str, str]:
    return {"pk": source_pk(source, key), "sk": db_conf.SOURCE_SK}


def run_key(run_id: str, started_at: datetime) -> dict[str, str]:
    return {
        "pk": f"{db_conf.RUN_PK_PREFIX}{run_id}",
        "sk": f"{db_conf.RUN_SK_PREFIX}{util.iso_utc(started_at)}",
    }


## Serialisation


def _resolve_deep(value: Any) -> Any:
    match value:
        case bool():
            return value
        case Enum():
            return value.name
        case datetime():
            return util.iso_utc(value)
        case float():
            if math.isnan(value) or math.isinf(value):
                return None
            return Decimal(str(round(value, db_conf.DECIMAL_PLACES)))
        case dict():
            return {
                k: v
                for k, v in ((k, _resolve_deep(v)) for k, v in value.items())
                if v is not None
            }
        case list() | tuple():
            return [_resolve_deep(v) for v in value]
        case _:
            return value


def unpack_entity(
    entity: BaseModel, key: Mapping[str, str], **extra: Any
) -> dict[str, Any]:
    body = entity.model_dump(mode="python", by_alias=True, exclude_none=True)
    return {**key, **_resolve_deep(body), **extra}


## Safety


def validate_with[T](
    adapter: TypeAdapter[T], items: Iterable[object], *, type_name: str
) -> Iterator[T]:
    def _log(e: ValidationError, _: object) -> None:
        logger.error(
            "DB_VALIDATION_FAILED",
            message="Invalid entity returned from database",
            type=type_name,
            errors=json.loads(e.json(include_url=False, include_input=False)),
        )

    return util.safe_map(
        adapter.validate_python,
        items,
        catch=ValidationError,
        on_error=_log,
    )


def validate_all[M: BaseModel](model: type[M], items: Iterable[object]) -> Iterator[M]:
    def _log(e: ValidationError, _: object) -> None:
        logger.error(
            "DB_VALIDATION_FAILED",
            message="Invalid entity returned from database",
            type=model.__name__,
            errors=json.loads(e.json(include_url=False, include_input=False)),
        )

    return util.safe_map(
        model.model_validate,
        items,
        catch=ValidationError,
        on_error=_log,
    )
