import logging
from datetime import datetime

from guard_ensemble_core import util
from guard_ensemble_core.db import config

logger = logging.getLogger(__name__)


## Keys


def source_pk(key: str) -> str:
    return f"{config.SOURCE_PK_PREFIX}{key}"


def source_key(key: str) -> dict[str, str]:
    return {"pk": source_pk(key), "sk": config.SOURCE_SK}


def run_key(run_id: str, started_at: datetime) -> dict[str, str]:
    return {
        "pk": f"{config.RUN_PK_PREFIX}{run_id}",
        "sk": f"{config.RUN_SK_PREFIX}{util.iso_utc(started_at)}",
    }


def _chunks[T](xs: list[T], n: int):
    for i in range(0, len(xs), n):
        yield xs[i : i + n]
