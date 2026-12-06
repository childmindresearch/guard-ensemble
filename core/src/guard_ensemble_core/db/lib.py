import math
from collections.abc import Mapping
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any

from pydantic import BaseModel

from guard_ensemble_core import util
from guard_ensemble_core.db import config as db_config

## Keys


def source_pk(key: str) -> str:
    return f"{db_config.SOURCE_MIRROR_PK_PREFIX}{key}"


def source_key(key: str) -> dict[str, str]:
    return {"pk": source_pk(key), "sk": db_config.SOURCE_SK}


def run_key(run_id: str, started_at: datetime) -> dict[str, str]:
    return {
        "pk": f"{db_config.RUN_PK_PREFIX}{run_id}",
        "sk": f"{db_config.RUN_SK_PREFIX}{util.iso_utc(started_at)}",
    }


def _chunks[T](xs: list[T], n: int):
    for i in range(0, len(xs), n):
        yield xs[i : i + n]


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
            return Decimal(str(round(value, db_config.DECIMAL_PLACES)))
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


## Processing


def chunk[T](xs: list[T], n: int):
    for i in range(0, len(xs), n):
        yield xs[i : i + n]
